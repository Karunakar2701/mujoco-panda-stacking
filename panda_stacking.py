#!/usr/bin/env python3
"""
Autonomous block stacking with a Franka Panda 7-DOF arm in MuJoCo.

Sensors : RGB-D cameras (MuJoCo renderer) + scanning lidar (mj_ray from a mast).
Planning: damped-least-squares IK, Cartesian line paths, RRT-Connect with collision checking,
          quintic time-scaling, PD joint control (MuJoCo position actuators + gravity compensation).
Task    : perceive -> choose block -> grasp -> place -> look again -> adapt -> repeat.

No block is ever teleported once the run starts. Block poses used for planning come from the cameras;
simulator ground truth is used only for scene randomisation and for the final evaluation report.

Setup: the scene XML includes the stock Menagerie Panda by absolute path (edit the <include> line
if your Menagerie lives elsewhere). Nothing in the Menagerie folder is modified.

Usage
    python panda_stacking.py                  # viewer + full task (6 blocks)
    python panda_stacking.py --max-blocks 12
    python panda_stacking.py --headless       # no window (EGL), e.g. over SSH
    python panda_stacking.py --check          # self-test: camera, lidar, perception, IK (no motion)
"""
import os
import sys
import time
import json
import math
import struct
import zlib
import argparse
from dataclasses import dataclass, field
from typing import Optional, List, Dict

# Offscreen rendering backend must be chosen before mujoco is imported.
if "--headless" in sys.argv and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML_DEFAULT = os.path.join(HERE, "panda_block_stacking.xml")

# Franka 'ready' pose: hand sits near x=0.31 m, outside the block area and the overhead camera's view
# (Menagerie's keyframe pose puts the hand at x=0.55 m, right above the blocks).
HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
LIFT_H = 0.12          # lift / retreat height (m)
PRE_GRASP_H = 0.12     # pre-grasp height above block centre
PRE_PLACE_H = 0.10     # pre-place height above target centre
FINGER_MAX = 0.04
TIP_BELOW_TCP = 0.010                        # fingertips extend this far beyond the TCP (TCP = tip - 10 mm)
TCP_OFFSET_DEFAULT = np.array([0.0, 0.0, 0.0934])   # used only if the fingertip ray measurement fails
GRIP_KP, GRIP_KD = 1000.0, 30.0             # gripper tendon servo (N/m, N s/m); grip force ~ 0.5*KP*finger_q per finger

# Reference colour palette (hue in degrees). Every block has a unique colour -> doubles as its ID.
PALETTE = {"red": 0, "orange": 30, "yellow": 54, "lime": 90, "green": 130, "teal": 170,
           "cyan": 190, "blue": 222, "indigo": 245, "purple": 268, "magenta": 315, "pink": 340}
DENSITY_PRIOR = 700.0  # kg/m^3, used to estimate a block's mass from its measured volume


# =====================================================================================
#  math / geometry helpers
# =====================================================================================
def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


R_DOWN = np.diag([1.0, -1.0, -1.0])


def hand_rot(psi):
    """Gripper pointing straight down; hand x axis at angle psi in the world xy-plane."""
    return Rz(psi) @ R_DOWN


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def quintic(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def min_area_rect(xy):
    """Minimum-area bounding rectangle of 2-D points -> (centre, (size_u, size_v), theta).
    u axis = (cos th, sin th), v axis = (-sin th, cos th)."""
    best = None
    for th in np.deg2rad(np.arange(0.0, 90.0, 1.0)):
        c, s = np.cos(th), np.sin(th)
        u = xy @ np.array([c, s])
        v = xy @ np.array([-s, c])
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best[0] - 1e-12:
            best = (area, th, u.min(), u.max(), v.min(), v.max())
    _, th, u0, u1, v0, v1 = best
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    c, s = np.cos(th), np.sin(th)
    centre = np.array([cu * c - cv * s, cu * s + cv * c])
    return centre, (u1 - u0, v1 - v0), th


def rect_corners(centre_xy, yaw, L, W):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    local = np.array([[L / 2, W / 2], [-L / 2, W / 2], [-L / 2, -W / 2], [L / 2, -W / 2]])
    return local @ R.T + np.asarray(centre_xy)


def _side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _intersect(p, q, a, b):
    r = q - p
    s = b - a
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return p
    t = ((a[0] - p[0]) * s[1] - (a[1] - p[1]) * s[0]) / den
    return p + t * r


def clip_convex(subject, clip):
    """Sutherland-Hodgman: intersection of two convex CCW polygons."""
    out = [np.asarray(p, float) for p in subject]
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = _side(a, b, p), _side(a, b, q)
            if sp >= 0:
                out.append(p)
                if sq < 0:
                    out.append(_intersect(p, q, a, b))
            elif sq >= 0:
                out.append(_intersect(p, q, a, b))
    return out


def poly_area(poly):
    if len(poly) < 3:
        return 0.0
    P = np.asarray(poly)
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def signed_margin(p, poly):
    """Smallest signed distance from p to the edges of a convex CCW polygon (>0 inside)."""
    m = np.inf
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        m = min(m, _side(a, b, p) / n)
    return m


def ray_obb(o, dirs, centre, R, half):
    """Ray / oriented-box intersection distance for many rays (inf if miss)."""
    o_l = R.T @ (np.asarray(o) - np.asarray(centre))
    d_l = dirs @ R
    d_l = np.where(np.abs(d_l) < 1e-12, 1e-12, d_l)
    t1 = (-half - o_l) / d_l
    t2 = (half - o_l) / d_l
    tmin = np.minimum(t1, t2).max(axis=1)
    tmax = np.maximum(t1, t2).min(axis=1)
    hit = tmax >= np.maximum(tmin, 0.0)
    return np.where(hit, np.where(tmin > 0, tmin, tmax), np.inf)


def write_png(path, img):
    img = np.asarray(img, np.uint8)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def load_scene(xml_path):
    """Resolve the scene's <include file="...panda.xml"/> (any absolute or relative path).
    Writes adjusted copies next to the scene file (the original Menagerie files are never modified):
      * meshdir/texturedir made absolute, so meshes are found wherever panda.xml lives;
      * the 9-value <keyframe> removed (it cannot coexist with the blocks' free joints).
    Returns the path of the generated scene."""
    import re
    xml_path = os.path.abspath(xml_path)
    d = os.path.dirname(xml_path)
    src = open(xml_path).read()
    m = re.search(r'<include\s+file="([^"]+)"\s*/>', src)
    if m is None:
        return xml_path
    inc = os.path.normpath(os.path.join(d, os.path.expanduser(m.group(1))))
    if not os.path.exists(inc):
        raise FileNotFoundError(f"robot file not found: {inc}\nEdit the <include file=...> line in {xml_path}")
    inc_dir = os.path.dirname(inc)
    inc_src = re.sub(r"<keyframe[^>]*>.*?</keyframe>", "", open(inc).read(), flags=re.S)

    def absdir(match):
        key, val = match.group(1), match.group(2)
        return f'{key}="{val if os.path.isabs(val) else os.path.join(inc_dir, val)}"'
    inc_src, n = re.subn(r'\b(meshdir|texturedir)="([^"]*)"', absdir, inc_src)
    if n == 0 and "<compiler" in inc_src:       # no meshdir given: meshes are relative to panda.xml
        inc_src = inc_src.replace("<compiler", f'<compiler meshdir="{inc_dir}"', 1)
    gen_inc = os.path.join(d, "_panda_generated.xml")
    with open(gen_inc, "w") as f:
        f.write(inc_src)
    gen = os.path.join(d, "_scene_generated.xml")
    with open(gen, "w") as f:
        f.write(src.replace(m.group(0), '<include file="_panda_generated.xml"/>'))
    return gen


# =====================================================================================
#  environment.py  - MuJoCo world, stepping, viewer, gripper low-level control
# =====================================================================================
class Environment:
    ZONE_X = (0.40, 0.62)
    ZONE_Y = (-0.46, 0.08)
    ZONE_RMAX = 0.72      # keep blocks inside the Panda's comfortable top-down reach

    def __init__(self, xml_path=XML_DEFAULT, speed=1.0, seed=0):
        self.xml_loaded = load_scene(xml_path)
        self.model = m = mujoco.MjModel.from_xml_path(self.xml_loaded)
        self.tcp_offset = TCP_OFFSET_DEFAULT.copy()
        self.data = d = mujoco.MjData(m)
        self.dt = m.opt.timestep
        self.rng = np.random.default_rng(seed)
        self.speed = speed

        def nm(t, n):
            i = mujoco.mj_name2id(m, t, n)
            if i < 0:
                have = [mujoco.mj_id2name(m, t, k) for k in range(
                    {mujoco.mjtObj.mjOBJ_JOINT: m.njnt, mujoco.mjtObj.mjOBJ_BODY: m.nbody,
                     mujoco.mjtObj.mjOBJ_ACTUATOR: m.nu}.get(t, 0))]
                raise KeyError(f"'{n}' not found in the model. Available: {have}")
            return i
        J, B, A = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_ACTUATOR
        self.arm_jid = [nm(J, f"joint{i}") for i in range(1, 8)]
        self.arm_qadr = np.array([m.jnt_qposadr[j] for j in self.arm_jid])
        self.arm_dadr = np.array([m.jnt_dofadr[j] for j in self.arm_jid])
        self.q_lo = m.jnt_range[self.arm_jid, 0].copy()
        self.q_hi = m.jnt_range[self.arm_jid, 1].copy()
        fj = [nm(J, "finger_joint1"), nm(J, "finger_joint2")]
        self.f_qadr = np.array([m.jnt_qposadr[j] for j in fj])
        self.f_dadr = np.array([m.jnt_dofadr[j] for j in fj])
        self.act_arm = np.array([nm(A, f"actuator{i}") for i in range(1, 8)])   # joint position servos
        self.act_grip = nm(A, "actuator8")                                      # tendon gripper, ctrl 0..255
        self.hand_body = nm(B, "hand")
        self.finger_bodies = {nm(B, "left_finger"): "L", nm(B, "right_finger"): "R"}
        names = [f"link{i}" for i in range(8)] + ["hand", "left_finger", "right_finger"]
        self.robot_bodies = {nm(B, n) for n in names}

        # ---- runtime tuning of the (unmodified) Menagerie Panda ------------------------------
        # lighting: keep ONLY our light + a dim headlight so colours/brightness are not saturated
        for i in range(m.nlight):
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_LIGHT, i) != "stack_top_light":
                m.light_diffuse[i] = 0.0
                m.light_specular[i] = 0.0
                m.light_ambient[i] = 0.0
        m.vis.headlight.ambient[:] = 0.30
        m.vis.headlight.diffuse[:] = 0.20
        m.vis.headlight.specular[:] = 0.0
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 10.0
        for b in self.robot_bodies:
            m.body_gravcomp[b] = 1.0                      # PD servos then only track the trajectory
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in self.robot_bodies and (m.geom_contype[g] or m.geom_conaffinity[g]):
                m.geom_margin[g] = 0.0                    # no invisible padding in the real physics
                m.geom_gap[g] = 0.0
                if b in self.finger_bodies:
                    m.geom_friction[g] = [1.6, 0.02, 0.001]
                    m.geom_condim[g] = 4
        # stronger gripper servo: ctrl 0..255 <-> target finger position 0..0.04 m
        m.actuator_gainprm[self.act_grip, 0] = GRIP_KP * FINGER_MAX / 255.0
        m.actuator_biasprm[self.act_grip, 1] = -GRIP_KP
        m.actuator_biasprm[self.act_grip, 2] = -GRIP_KD
        self.block_body, self.block_qadr, self.block_half = {}, {}, {}
        for bid in range(m.nbody):
            n = mujoco.mj_id2name(m, B, bid)
            if n and n.startswith("block_"):
                color = n[len("block_"):]
                self.block_body[color] = bid
                self.block_qadr[color] = m.jnt_qposadr[m.body_jntadr[bid]]
                self.block_half[color] = m.geom_size[m.body_geomadr[bid]].copy()
        self.colors = sorted(self.block_body)

        # gripper low-level state: ramped finger-position target
        self.g_goal, self.g_cmd, self.g_rate = FINGER_MAX, FINGER_MAX, 0.1

        self.viewer = None
        self.sync_every = 8
        self.n_steps = 0
        self.t_wall0 = None
        self.trail, self.show_trail = [], True
        d.qpos[self.arm_qadr] = HOME_Q
        d.ctrl[self.act_arm] = HOME_Q
        d.ctrl[self.act_grip] = 255.0
        d.qpos[self.f_qadr] = FINGER_MAX
        mujoco.mj_forward(m, d)
        self._measure_tcp()

    # ---- small accessors -------------------------------------------------------------
    @property
    def sim_time(self):
        return self.data.time

    def arm_q(self):
        return self.data.qpos[self.arm_qadr].copy()

    def arm_qd(self):
        return self.data.qvel[self.arm_dadr].copy()

    def finger_q(self):
        return float(self.data.qpos[self.f_qadr[0]])

    def _measure_tcp(self):
        """Ray-cast from below onto the open fingers to find where the fingertips really are, then put the
        TCP TIP_BELOW_TCP above them (so it does not depend on assumptions about the Menagerie hand)."""
        m, d = self.model, self.data
        R = d.xmat[self.hand_body].reshape(3, 3)
        o = d.xpos[self.hand_body]
        gid = np.zeros(1, dtype=np.int32)
        tips = []
        for y in (0.044, 0.048):
            for x in (-0.003, 0.0, 0.003):
                dist = mujoco.mj_ray(m, d, o + R @ np.array([x, y, 0.25]), -R[:, 2], None, 1, -1, gid)
                if dist > 0 and int(m.geom_bodyid[gid[0]]) in self.finger_bodies:
                    tips.append(0.25 - dist)
        self.tip_z = float(np.median(tips)) if tips else float(TCP_OFFSET_DEFAULT[2] + TIP_BELOW_TCP)
        self.tip_measured = bool(tips)
        self.tcp_offset = np.array([0.0, 0.0, self.tip_z - TIP_BELOW_TCP])

    def finger_obstacle_force(self, ignore_body):
        """Normal force between the fingers and anything that is neither robot nor ignore_body."""
        d, m = self.data, self.model
        f6, tot = np.zeros(6), 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for fb, ob in ((b1, b2), (b2, b1)):
                if fb in self.finger_bodies and ob not in self.robot_bodies and ob != ignore_body:
                    mujoco.mj_contactForce(m, d, i, f6)
                    tot += abs(f6[0])
        return tot

    def finger_contact_report(self):
        """{body name: normal force} for everything touching the fingers (debug aid)."""
        d, m = self.data, self.model
        f6, out = np.zeros(6), {}
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for fb, ob in ((b1, b2), (b2, b1)):
                if fb in self.finger_bodies:
                    mujoco.mj_contactForce(m, d, i, f6)
                    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob) or "world"
                    out[n] = out.get(n, 0.0) + abs(float(f6[0]))
        return {k: round(v, 2) for k, v in out.items()}

    def tcp_of(self, d):
        """TCP pose (position, rotation) from the hand body of a given MjData."""
        R = d.xmat[self.hand_body].reshape(3, 3)
        return d.xpos[self.hand_body] + R @ self.tcp_offset, R.copy()

    def tcp_pose(self):
        return self.tcp_of(self.data)

    def block_truth(self, color):
        """Ground truth - used ONLY for evaluation/self-test, never by the planners."""
        b = self.block_body[color]
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    # ---- viewer ----------------------------------------------------------------------
    def start_viewer(self):
        import mujoco.viewer
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        with self.viewer.lock():
            self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
            self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
        self.t_wall0 = time.perf_counter()

    def close(self):
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass

    def _draw_trail(self):
        try:
            scn = self.viewer.user_scn
            n = 0
            for p in self.trail[-600::2]:
                if n >= scn.maxgeom - 1:
                    break
                mujoco.mjv_initGeom(scn.geoms[n], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([0.003, 0, 0]), np.asarray(p, float),
                                    np.eye(3).reshape(9), np.array([1.0, 0.2, 0.2, 0.8], np.float32))
                n += 1
            scn.ngeom = n
        except Exception:
            self.show_trail = False

    def _viewer_sync(self):
        if not self.viewer.is_running():
            raise SystemExit("viewer closed")
        if self.show_trail:
            self.trail.append(self.tcp_pose()[0])
            if len(self.trail) > 4000:
                self.trail = self.trail[-3000:]
            with self.viewer.lock():
                self._draw_trail()
        self.viewer.sync()
        if self.speed > 0:
            ahead = self.n_steps * self.dt / self.speed - (time.perf_counter() - self.t_wall0)
            if ahead > 0:
                time.sleep(ahead)

    # ---- stepping --------------------------------------------------------------------
    def set_gripper(self, goal, rate):
        self.g_goal, self.g_rate = float(np.clip(goal, 0.0, FINGER_MAX)), rate
        self.g_cmd = float(np.clip(self.finger_q(), 0.0, FINGER_MAX))

    def _gripper_ctrl(self):
        step = self.g_rate * self.dt
        self.g_cmd += float(np.clip(self.g_goal - self.g_cmd, -step, step))
        self.data.ctrl[self.act_grip] = 255.0 * self.g_cmd / FINGER_MAX

    def step(self):
        self._gripper_ctrl()
        mujoco.mj_step(self.model, self.data)
        self.n_steps += 1
        if self.viewer is not None and self.n_steps % self.sync_every == 0:
            self._viewer_sync()

    def run_for(self, seconds):
        for _ in range(int(round(seconds / self.dt))):
            self.step()

    # ---- contacts (physics feedback) -------------------------------------------------
    def contact_forces(self, body):
        """-> (force from fingers L, R, force from everything that is not robot)."""
        d, m = self.data, self.model
        fl = fr = fo = 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if body not in (b1, b2):
                continue
            other = b2 if b1 == body else b1
            mujoco.mj_contactForce(m, d, i, f6)
            fn = abs(f6[0])
            if other in self.finger_bodies:
                if self.finger_bodies[other] == "L":
                    fl += fn
                else:
                    fr += fn
            elif other not in self.robot_bodies:
                fo += fn
        return fl, fr, fo

    # ---- scene randomisation (before the task starts) -------------------------------
    def randomize_blocks(self):
        m, d = self.model, self.data
        radius = {c: float(np.hypot(*self.block_half[c][:2])) for c in self.colors}
        order = sorted(self.colors, key=lambda c: -radius[c])
        for restart in range(60):
            gap = max(0.006, 0.026 - 0.0004 * restart)
            placed = {}
            ok = True
            for c in order:
                for _ in range(500):
                    x = self.rng.uniform(*self.ZONE_X)
                    y = self.rng.uniform(*self.ZONE_Y)
                    if np.hypot(x, y) > self.ZONE_RMAX:
                        continue
                    if all(np.hypot(x - px, y - py) > radius[c] + radius[o] + gap
                           for o, (px, py) in placed.items()):
                        placed[c] = (x, y)
                        break
                else:
                    ok = False
                    break
            if ok:
                break
        if not ok:
            raise RuntimeError("could not randomise block layout; enlarge ZONE_* in Environment")
        for c, (x, y) in placed.items():
            yaw = self.rng.uniform(-np.pi, np.pi)
            a = self.block_qadr[c]
            d.qpos[a:a + 3] = [x, y, self.block_half[c][2] + 0.0005]
            d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            d.qvel[m.jnt_dofadr[m.body_jntadr[self.block_body[c]]]:][:6] = 0
        mujoco.mj_forward(m, d)
        self.run_for(1.0)


# =====================================================================================
#  inverse_kinematics.py
# =====================================================================================
class PandaIK:
    def __init__(self, env: Environment):
        self.env = env
        self.m = env.model
        self.d = mujoco.MjData(self.m)
        self.jacp = np.zeros((3, self.m.nv))
        self.jacr = np.zeros((3, self.m.nv))

    def fk(self, q):
        self.d.qpos[self.env.arm_qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.env.tcp_of(self.d)

    def solve(self, pos, R, q_init, q_ref=HOME_Q, iters=160, tol_p=1.5e-3, tol_r=0.012):
        """Damped-least-squares IK for the tcp frame with null-space pull towards q_ref."""
        env, m, d = self.env, self.m, self.d
        q = np.array(q_init, float)
        pos = np.asarray(pos, float)
        for _ in range(iters):
            d.qpos[env.arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p, Rc = env.tcp_of(d)
            ep = pos - p
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return q
            mujoco.mj_jac(m, d, self.jacp, self.jacr, p, env.hand_body)
            J = np.vstack([self.jacp[:, env.arm_dadr], self.jacr[:, env.arm_dadr]])
            e = np.concatenate([ep, er])
            JJt = J @ J.T + (0.02 ** 2) * np.eye(6)
            Jp = J.T @ np.linalg.inv(JJt)
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.2 * (q_ref - q))
            n = np.linalg.norm(dq)
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, env.q_lo, env.q_hi)
        return None

    def cartesian_path(self, q_start, p0, p1, R, step=0.01):
        """Straight tcp line at constant orientation -> list of joint configs (or None)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
        path, q = [np.array(q_start, float)], np.array(q_start, float)
        for i in range(1, n + 1):
            qn = self.solve(p0 + (p1 - p0) * i / n, R, q)
            if qn is None or np.max(np.abs(qn - q)) > 0.35:
                return None
            path.append(qn)
            q = qn
        return path


# =====================================================================================
#  panda_controller.py  - trajectory execution (quintic time scaling) + gripper commands
# =====================================================================================
class PandaController:
    VMAX = np.array([1.0, 1.0, 1.0, 1.0, 1.4, 1.4, 1.6])   # peak joint speeds (rad/s)

    def __init__(self, env: Environment):
        self.env = env
        self.q_cmd = env.arm_q()
        env.data.ctrl[env.act_arm] = self.q_cmd

    def q(self):
        return self.env.arm_q()

    def _set(self, q):
        self.q_cmd = np.asarray(q, float).copy()
        self.env.data.ctrl[self.env.act_arm] = self.q_cmd

    def hold(self, seconds, stop_fn=None):
        for i in range(int(round(seconds / self.env.dt))):
            self.env.step()
            if stop_fn is not None and i % 5 == 0 and stop_fn():
                return False
        return True

    def settle(self, tol=2e-3, timeout=1.5):
        for i in range(int(timeout / self.env.dt)):
            self.env.step()
            if i % 10 == 0 and np.max(np.abs(self.q() - self.q_cmd)) < tol \
                    and np.max(np.abs(self.env.arm_qd())) < 0.01:
                break

    def follow(self, path, duration=None, vscale=1.0, stop_fn=None, tmin=0.6):
        """Execute a joint-space polyline with smooth (quintic) acceleration/deceleration.
        Returns False if stop_fn() interrupted the motion."""
        path = np.vstack([self.q_cmd] + [np.asarray(p, float) for p in path])
        seg = np.linalg.norm(np.diff(path, axis=0) / self.VMAX, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        if total < 1e-4:
            return True
        T = max(1.875 * total / vscale, tmin, duration or 0.0)
        n = int(np.ceil(T / self.env.dt))
        for k in range(1, n + 1):
            s = quintic(k / n) * total
            self._set([np.interp(s, cum, path[:, j]) for j in range(7)])
            self.env.step()
            if stop_fn is not None and k % 4 == 0 and stop_fn():
                self._set(self.q())
                self.hold(0.25)
                return False
        self._set(path[-1])
        self.settle()
        return True

    def open_gripper(self, q_open=FINGER_MAX, timeout=1.5):
        q_open = float(min(q_open, FINGER_MAX))
        self.env.set_gripper(q_open, rate=0.10)
        for i in range(int(timeout / self.env.dt)):
            self.env.step()
            if i % 10 == 0 and abs(self.env.finger_q() - q_open) < 7e-4:
                break

    def close_gripper(self):
        self.env.set_gripper(0.0, rate=0.05)   # servo pushes towards 0: grip force ~ 0.5*KP*q per finger
        self.hold(0.9)
        for i in range(int(1.0 / self.env.dt)):
            self.env.step()
            if i % 10 == 0 and abs(self.env.data.qvel[self.env.f_dadr[0]]) < 5e-4:
                break
        self.hold(0.2)


# =====================================================================================
#  lidar (part of perception.py)  - 3-D scanning lidar built on mj_ray
# =====================================================================================
class Lidar:
    def __init__(self, env: Environment, h_fov=110.0, n_h=111, v_min=-70.0, v_max=5.0, n_v=38,
                 max_range=2.0, noise=0.002):
        self.env, self.max_range, self.noise = env, max_range, noise
        m = env.model
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "lidar_site")
        self.mast = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "lidar_mast")
        az = np.deg2rad(np.linspace(-h_fov / 2, h_fov / 2, n_h))
        el = np.deg2rad(np.linspace(v_min, v_max, n_v))
        AZ, EL = np.meshgrid(az, el)
        self.local = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)],
                              axis=-1).reshape(-1, 3)
        self.shape = (n_v, n_h)

    def scan(self):
        env = self.env
        R = env.data.site_xmat[self.site].reshape(3, 3)
        o = env.data.site_xpos[self.site].copy()
        dirs = self.local @ R.T
        ranges = np.full(len(dirs), np.inf)
        gid = np.zeros(1, dtype=np.int32)
        for i in range(len(dirs)):
            dist = mujoco.mj_ray(env.model, env.data, o, dirs[i], None, 1, self.mast, gid)
            if 0.0 < dist <= self.max_range:
                ranges[i] = dist
        fin = np.isfinite(ranges)
        ranges[fin] += env.rng.normal(0.0, self.noise, fin.sum())
        pts = o + dirs[fin] * ranges[fin, None]
        return dict(origin=o, dirs=dirs, ranges=ranges, points=pts, shape=self.shape)

    @staticmethod
    def tower_height(scan, tower_xy, base_z, radius=0.10):
        P = scan["points"]
        if len(P) == 0:
            return None
        sel = (np.hypot(P[:, 0] - tower_xy[0], P[:, 1] - tower_xy[1]) < radius) & (P[:, 2] > base_z + 0.006)
        if sel.sum() < 5:
            return 0.0
        return float(np.percentile(P[sel, 2], 99) - base_z)

    @staticmethod
    def tower_check(scan, blocks):
        """Compare measured ranges with ranges predicted from the believed tower geometry.
        Per block: median range residual (m) and fraction of rays that agree within 2 cm."""
        if not blocks:
            return []
        o, dirs, r = scan["origin"], scan["dirs"], scan["ranges"]
        t = np.full((len(blocks), len(dirs)), np.inf)
        for i, b in enumerate(blocks):
            t[i] = ray_obb(o, dirs, b.center, Rz(b.yaw), 0.5 * np.asarray(b.size))
        first, tmin = np.argmin(t, axis=0), t.min(axis=0)
        out = []
        for i in range(len(blocks)):
            sel = (first == i) & np.isfinite(tmin)
            if sel.sum() < 5:
                out.append(dict(n=int(sel.sum()), res=None, agree=None))
                continue
            res = np.where(np.isfinite(r[sel]), r[sel] - tmin[sel], 1.0)
            out.append(dict(n=int(sel.sum()), res=float(np.median(res)),
                            agree=float(np.mean(np.abs(res) < 0.02))))
        return out


# =====================================================================================
#  perception.py  - RGB-D block detection, colour classification, 3-D pose / size estimation
# =====================================================================================
@dataclass
class Detection:
    color: str
    center: np.ndarray       # world; xy = top-face centre, z = top_z - H/2
    yaw: float               # angle of the long axis (rad)
    size: np.ndarray         # (L, W, H), L >= W
    top_z: float
    tilt_deg: float
    n_pix: int
    bbox: tuple              # pixel bounding box (u0, v0, u1, v1)
    mass_est: float
    symmetric: bool          # square footprint -> yaw only defined modulo 90 deg
    partial: bool            # top face only partly visible (occluded)


def rgb_to_hsv(rgb):
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    nz = d > 1e-6
    h = np.zeros_like(mx)
    mr = nz & (mx == r)
    mg = nz & (mx == g) & ~mr
    mb = nz & ~mr & ~mg
    h[mr] = ((g - b)[mr] / d[mr]) % 6
    h[mg] = (b - r)[mg] / d[mg] + 2
    h[mb] = (r - g)[mb] / d[mb] + 4
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return h * 60.0, s, mx


def largest_component(mask):
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        if n == 0:
            return mask
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        return lab == sizes.argmax()
    except ImportError:
        pass
    from collections import deque
    H, W = mask.shape
    seen = np.zeros_like(mask, bool)
    best = []
    for y0, x0 in np.argwhere(mask):
        if seen[y0, x0]:
            continue
        comp, dq = [], deque([(y0, x0)])
        seen[y0, x0] = True
        while dq:
            y, x = dq.popleft()
            comp.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    dq.append((yy, xx))
        if len(comp) > len(best):
            best = comp
    out = np.zeros_like(mask)
    for y, x in best:
        out[y, x] = True
    return out


class Perception:
    def __init__(self, env: Environment, width=640, height=480, depth_noise=0.0005, min_pix=40):
        self.env, self.W, self.H = env, width, height
        self.depth_noise, self.min_pix = depth_noise, min_pix
        self.renderer = mujoco.Renderer(env.model, height, width)
        self.hues = np.array([PALETTE[c] for c in PALETTE], float)
        self.names = list(PALETTE)
        self.table_z = 0.0
        self._last = {}

    # ---- RGB-D capture + deprojection ---------------------------------------------------
    def capture(self, cam):
        r = self.renderer
        r.update_scene(self.env.data, camera=cam)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self.env.data, camera=cam)
        depth = r.render().copy()
        r.disable_depth_rendering()
        if self.depth_noise > 0:
            depth = depth + self.env.rng.normal(0.0, self.depth_noise, depth.shape).astype(np.float32)
        self._last[cam] = (rgb, depth)
        return rgb, depth

    def deproject(self, cam, depth):
        m, d = self.env.model, self.env.data
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        f = 0.5 * self.H / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2.0)
        uu, vv = np.meshgrid(np.arange(self.W), np.arange(self.H))
        z = depth.astype(np.float64)
        x = (uu - (self.W - 1) / 2.0) / f * z
        y = -(vv - (self.H - 1) / 2.0) / f * z
        cam_pts = np.stack([x, y, -z], axis=-1)            # camera looks along -z
        R = d.cam_xmat[cid].reshape(3, 3)
        world = cam_pts @ R.T + d.cam_xpos[cid]
        self._cam_p = d.cam_xpos[cid].copy()
        zfar = m.vis.map.zfar * m.stat.extent
        valid = (z > 0.05) & (z < 0.98 * zfar)
        return world, valid, f

    # ---- calibration: table height and target pad --------------------------------------
    def survey(self):
        rgb, depth = self.capture("overhead")
        P, valid, _ = self.deproject("overhead", depth)
        h, s, v = rgb_to_hsv(rgb)
        roi = valid & (P[..., 0] > 0.40) & (P[..., 0] < 0.90) & (P[..., 2] < 0.03)
        grey = roi & (s < 0.15)
        if grey.sum() < 500:
            return None
        v_table = float(np.median(v[grey]))             # the table dominates the grey pixels
        table = grey & (v < v_table + 0.15)
        self.table_z = float(np.median(P[table][:, 2]))
        pad = grey & (v > v_table + 0.25)               # the white pad is clearly brighter than the table
        if pad.sum() < 200:
            return None
        pp = P[pad]
        return dict(center=np.array([np.median(pp[:, 0]), np.median(pp[:, 1])]),
                    z=float(np.median(pp[:, 2])), table_z=self.table_z, n=int(pad.sum()))

    # ---- block detection -----------------------------------------------------------------
    def detect_blocks(self, cam="overhead", known_heights=None):
        known_heights = known_heights or {}
        rgb, depth = self.capture(cam)
        P, valid, f = self.deproject(cam, depth)
        hue, sat, val = rgb_to_hsv(rgb)
        fg = valid & (sat > 0.45) & (val > 0.15)
        idx = np.argwhere(fg)
        out = {}
        if len(idx) == 0:
            return out
        hh = hue[fg]
        dist = np.abs(wrap_pi(np.deg2rad(hh[:, None] - self.hues[None, :]))) * 180 / np.pi
        k, kd = dist.argmin(1), dist.min(1)
        k[kd > 12.0] = -1
        for ci, name in enumerate(self.names):
            sel = idx[k == ci]
            if len(sel) < self.min_pix:
                continue
            mask = np.zeros(fg.shape, bool)
            mask[sel[:, 0], sel[:, 1]] = True
            mask = largest_component(mask)
            if mask.sum() < self.min_pix:
                continue
            det = self._estimate(name, mask, P, f, rgb, known_heights.get(name))
            if det is not None:
                out[name] = det
        return out

    def _estimate(self, name, mask, P, f, rgb, known_h):
        pts = P[mask]
        vs, us = np.nonzero(mask)
        zt = float(np.percentile(pts[:, 2], 97))
        top = pts[pts[:, 2] > zt - 0.006]
        if len(top) < 12:
            return None
        c_xy, (su, sv), th = min_area_rect(top[:, :2])
        px = float(np.linalg.norm(top.mean(0) - self._cam_p)) / f   # pixel footprint on the top face
        if su >= sv:
            L, W, yaw = su, sv, th
        else:
            L, W, yaw = sv, su, th + np.pi / 2
        sym = abs(L - W) < 0.006
        yaw = wrap_pi(2 * yaw) / 2 if not sym else wrap_pi(4 * yaw) / 4
        H = known_h if known_h is not None else max(zt - self.table_z, 0.005)
        # tilt: plane fit to all visible surface points inside the (shrunk) footprint
        ct, st = np.cos(th), np.sin(th)
        rel = pts[:, :2] - c_xy
        u = rel @ np.array([ct, st])
        w = rel @ np.array([-st, ct])
        inside = (np.abs(u) < 0.4 * su) & (np.abs(w) < 0.4 * sv) & (pts[:, 2] > zt - 0.025)
        tilt = 0.0
        if inside.sum() >= 15:
            Q = pts[inside] - pts[inside].mean(0)
            nrm = np.linalg.svd(Q, full_matrices=False)[2][-1]
            tilt = float(np.degrees(np.arccos(min(1.0, abs(nrm[2])))))
        partial = len(top) < 0.5 * (L * W) / (px * px + 1e-12)
        return Detection(color=name, center=np.array([c_xy[0], c_xy[1], zt - H / 2]), yaw=float(yaw),
                         size=np.array([L, W, H]), top_z=zt, tilt_deg=tilt, n_pix=int(mask.sum()),
                         bbox=(int(us.min()), int(vs.min()), int(us.max()), int(vs.max())),
                         mass_est=DENSITY_PRIOR * L * W * H, symmetric=bool(sym), partial=bool(partial))

    def detect(self, cam="overhead", known_heights=None):
        return self.detect_blocks(cam, known_heights)

    def save_images(self, folder, tag):
        os.makedirs(folder, exist_ok=True)
        for cam, (rgb, depth) in self._last.items():
            write_png(os.path.join(folder, f"{tag}_{cam}_rgb.png"), rgb)
            dd = np.clip((depth - 0.3) / 1.2, 0, 1)
            write_png(os.path.join(folder, f"{tag}_{cam}_depth.png"), (255 * (1 - dd)).astype(np.uint8))


# =====================================================================================
#  stability_checker.py + stacking_planner.py
# =====================================================================================
@dataclass
class TowerBlock:
    color: str
    center: np.ndarray
    yaw: float
    size: np.ndarray
    mass: float
    target_xy: Optional[np.ndarray] = None
    target_yaw: float = 0.0

    def footprint(self):
        return rect_corners(self.center[:2], self.yaw, self.size[0], self.size[1])

    @property
    def top_z(self):
        return float(self.center[2] + self.size[2] / 2)


class StabilityChecker:
    """Static tower stability: for every interface the centre of mass of everything above it must
    project inside the contact polygon (intersection of the two footprints), with a safety margin."""

    def __init__(self, min_margin=0.004, warn_margin=0.008):
        self.min_margin, self.warn_margin = min_margin, warn_margin

    def margins(self, blocks):
        out = []
        for i in range(len(blocks) - 1):
            lower, upper = blocks[i], blocks[i + 1]
            poly = clip_convex(upper.footprint(), lower.footprint())
            if len(poly) < 3 or poly_area(poly) < 1e-6:
                out.append(-1.0)
                continue
            mass = np.array([b.mass for b in blocks[i + 1:]])
            com = (mass[:, None] * np.array([b.center[:2] for b in blocks[i + 1:]])).sum(0) / mass.sum()
            out.append(float(signed_margin(com, np.array(poly))))
        return out

    def evaluate(self, blocks):
        ms = self.margins(blocks)
        mm = min(ms) if ms else 1.0
        return mm >= self.min_margin, mm


class StackingPlanner:
    """Which block next, where, with which orientation - larger footprint/heavier blocks first."""

    def __init__(self, checker: StabilityChecker):
        self.checker = checker

    def rank(self, dets):
        return sorted(dets, key=lambda d: (-(d.size[0] * d.size[1]), -d.mass_est))

    def plan_placement(self, det, tower, tower_xy, base_z):
        L, W, H = det.size
        top_z = tower[-1].top_z if tower else base_z
        yaws = [0.0] if det.symmetric else [0.0, np.pi / 2]
        if tower:
            ty = tower[-1].yaw
            yaws += [ty, ty + np.pi / 2] if not det.symmetric else [ty]
        offs = np.arange(-0.02, 0.0201, 0.005)
        best = None
        for yaw in yaws:
            for dx in offs:
                for dy in offs:
                    c = np.array([tower_xy[0] + dx, tower_xy[1] + dy, top_z + H / 2])
                    cand = TowerBlock(det.color, c, float(yaw), det.size.copy(), det.mass_est)
                    ok, margin = self.checker.evaluate(tower + [cand])
                    if not ok:
                        continue
                    score = min(margin, 0.02) - 0.25 * np.hypot(dx, dy)
                    if best is None or score > best[0]:
                        best = (score, cand, margin, np.array([dx, dy]))
        if best is None:
            return None
        _, cand, margin, off = best
        return dict(center=cand.center, yaw=cand.yaw, margin=margin, offset=off)

    def choose_next(self, dets, tower, tower_xy, base_z, feasible=None, skip=()):
        for det in self.rank(dets):
            if det.color in skip or det.partial or det.tilt_deg > 8.0 or det.size[1] > 0.07:
                continue
            plan = self.plan_placement(det, tower, tower_xy, base_z)
            if plan is None:
                continue
            if feasible is not None and not feasible(det, plan):
                continue
            return det, plan
        return None


# =====================================================================================
#  motion_planner.py  - collision checker (on a scratch MjData) + RRT-Connect
# =====================================================================================
class CollisionChecker:
    """Scene = block poses from VISION (not ground truth) + the robot state. The block that is being
    carried is attached to the tcp. Uses MuJoCo's own collision detection on a scratch MjData."""

    def __init__(self, env: Environment):
        self.env, self.m = env, env.model
        # separate model copy: clearance margins here only make near-misses show up as contacts for the
        # planner; the real physics model has none
        self.m = mujoco.MjModel.from_xml_path(env.xml_loaded)
        blocks = set(env.block_body.values())
        for g in range(self.m.ngeom):
            if self.m.geom_contype[g] or self.m.geom_conaffinity[g]:
                b = int(self.m.geom_bodyid[g])
                if b in env.robot_bodies:
                    self.m.geom_margin[g] = 0.01
                elif b in blocks:
                    self.m.geom_margin[g] = 0.004
        self.d = mujoco.MjData(self.m)
        self.held, self.held_dz = None, 0.0
        self.park_all()

    def park_all(self):
        for i, c in enumerate(self.env.colors):
            self.set_block(c, np.array([3.0 + i, 3.0, -1.0]), 0.0)

    def set_block(self, color, pos, yaw):
        a = self.env.block_qadr[color]
        self.d.qpos[a:a + 3] = pos
        self.d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def set_held(self, color, dz=0.0):
        self.held, self.held_dz = color, dz

    def sync_fingers(self):
        self.d.qpos[self.env.f_qadr] = self.env.data.qpos[self.env.f_qadr]

    def valid(self, q, allow=(), clearance=0.004):
        env, m, d = self.env, self.m, self.d
        d.qpos[env.arm_qadr] = q
        held_body = None
        if self.held is not None:
            mujoco.mj_kinematics(m, d)
            p_tcp, R = env.tcp_of(d)
            a = env.block_qadr[self.held]
            d.qpos[a:a + 3] = p_tcp + R @ np.array([0.0, 0.0, self.held_dz])   # block centre is dz below the TCP
            d.qpos[a + 3:a + 7] = mat_to_quat(R @ R_DOWN)
            held_body = env.block_body[self.held]
        mujoco.mj_forward(m, d)
        n = d.ncon
        if n == 0:
            return True
        g1, g2, dist = d.contact.geom1[:n], d.contact.geom2[:n], d.contact.dist[:n]
        for i in np.nonzero(dist < clearance)[0]:
            b1, b2 = int(m.geom_bodyid[g1[i]]), int(m.geom_bodyid[g2[i]])
            r1 = b1 in env.robot_bodies or b1 == held_body
            r2 = b2 in env.robot_bodies or b2 == held_body
            if r1 == r2:
                continue
            other = b2 if r1 else b1
            if other in allow:
                continue
            return False
        return True

    def segment_valid(self, a, b, allow=(), res=0.08):
        n = max(2, int(np.ceil(np.max(np.abs(b - a)) / res)) + 1)
        return all(self.valid(a + (b - a) * t, allow) for t in np.linspace(0, 1, n)[1:])

    def path_valid(self, path, allow=()):
        return all(self.segment_valid(path[i], path[i + 1], allow, res=0.05) for i in range(len(path) - 1))


class MotionPlanner:
    def __init__(self, checker: CollisionChecker, lo, hi, rng, step=0.35):
        self.chk, self.lo, self.hi, self.rng, self.step = checker, lo, hi, rng, step

    def _extend(self, tree, qt, allow):
        nodes = np.array(tree["q"])
        i = int(np.argmin(np.linalg.norm(nodes - qt, axis=1)))
        qn, dv = nodes[i], qt - nodes[i]
        dist = np.linalg.norm(dv)
        if dist < 1e-9:
            return "reached", i
        q_new = qt if dist <= self.step else qn + dv / dist * self.step
        if not self.chk.segment_valid(qn, q_new, allow):
            return "trapped", None
        tree["q"].append(q_new)
        tree["p"].append(i)
        return ("reached" if dist <= self.step else "advanced"), len(tree["q"]) - 1

    @staticmethod
    def _branch(tree, i):
        out = []
        while i != -1:
            out.append(tree["q"][i])
            i = tree["p"][i]
        return out[::-1]

    def plan(self, q0, q1, allow=(), max_iter=2500, timeout=10.0):
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        if not self.chk.valid(q1, allow):
            return None
        if self.chk.segment_valid(q0, q1, allow):
            return [q0, q1]
        t0 = time.time()
        ta, tb = {"q": [q0], "p": [-1]}, {"q": [q1], "p": [-1]}
        a_is_start = True
        for _ in range(max_iter):
            if time.time() - t0 > timeout:
                break
            qr = self.rng.uniform(self.lo, self.hi)
            st, ia = self._extend(ta, qr, allow)
            if st != "trapped":
                q_new = ta["q"][ia]
                while True:
                    st2, ib = self._extend(tb, q_new, allow)
                    if st2 != "advanced":
                        break
                if st2 == "reached":
                    A, B = self._branch(ta, ia), self._branch(tb, ib)
                    path = A + B[::-1] if a_is_start else B + A[::-1]
                    return self._smooth(path, allow)
            ta, tb, a_is_start = tb, ta, not a_is_start
        return None

    def _smooth(self, path, allow):
        path = [np.asarray(p) for p in path]
        for _ in range(60):                      # shortcutting
            if len(path) < 3:
                break
            i, j = sorted(self.rng.choice(len(path), 2, replace=False))
            if j - i > 1 and self.chk.segment_valid(path[i], path[j], allow):
                path = path[:i + 1] + path[j:]
        sm = path
        for _ in range(2):                       # Chaikin corner cutting
            if len(sm) < 3:
                break
            new = [sm[0]]
            for a, b in zip(sm[:-1], sm[1:]):
                new += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
            new.append(sm[-1])
            sm = new
        return sm if self.chk.path_valid(sm, allow) else path


# =====================================================================================
#  grasp_planner.py
# =====================================================================================
@dataclass
class Grasp:
    pos: np.ndarray
    R: np.ndarray
    psi: float
    pre_pos: np.ndarray
    open_q: float
    dz: float = 0.0           # TCP height above the block centre


class GraspPlanner:
    """Top-down grasp: hand x axis along the block's long axis, fingers squeeze across the short
    axis. Yaw alternatives (180 deg for rectangles, 90 deg steps for cubes) are returned in order
    of preference."""

    def candidates(self, det):
        L, W, H = det.size
        if W > 0.07:
            return []
        step = np.pi / 2 if det.symmetric else np.pi
        ks = range(-1, 3) if det.symmetric else range(0, 2)
        psis = sorted({round(float(wrap_pi(det.yaw + k * step)), 6) for k in ks}, key=lambda p: abs(p))
        z_g = max(det.center[2], TIP_BELOW_TCP + 0.006)       # fingertips stay >= 6 mm above the table
        pos = np.array([det.center[0], det.center[1], z_g])
        return [Grasp(pos.copy(), hand_rot(p), p, pos + [0, 0, PRE_GRASP_H],
                      min(FINGER_MAX, W / 2 + 0.018), float(z_g - det.center[2])) for p in psis]

    @staticmethod
    def place_yaws(det, target_yaw):
        step = np.pi / 2 if det.symmetric else np.pi
        return [float(wrap_pi(target_yaw + k * step)) for k in (0, 1, -1, 2)] if det.symmetric \
            else [float(wrap_pi(target_yaw)), float(wrap_pi(target_yaw + np.pi))]


# =====================================================================================
#  metrics.py
# =====================================================================================
@dataclass
class Metrics:
    t_wall0: float = field(default_factory=time.time)
    grasp_attempts: int = 0
    grasp_success: int = 0
    failed_grasps: int = 0
    place_attempts: int = 0
    failed_placements: int = 0
    corrections: int = 0
    pos_err: list = field(default_factory=list)
    yaw_err: list = field(default_factory=list)
    tilt: list = field(default_factory=list)
    margins: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def report(self, stacked, tower_height_obs, sim_time, truth=None, stable=None):
        sr = self.grasp_success / self.grasp_attempts if self.grasp_attempts else 0.0
        mean = lambda a: float(np.mean(a)) if len(a) else None
        mx = lambda a: float(np.max(a)) if len(a) else None
        r = {"blocks_stacked": stacked, "grasp_attempts": self.grasp_attempts,
             "grasp_success_rate": round(sr, 3), "failed_grasps": self.failed_grasps,
             "failed_placements": self.failed_placements, "corrective_actions": self.corrections,
             "placement_pos_error_mm_mean": None if not self.pos_err else round(1e3 * mean(self.pos_err), 2),
             "placement_pos_error_mm_max": None if not self.pos_err else round(1e3 * mx(self.pos_err), 2),
             "orientation_error_deg_mean": None if not self.yaw_err else round(mean(self.yaw_err), 2),
             "orientation_error_deg_max": None if not self.yaw_err else round(mx(self.yaw_err), 2),
             "tower_height_m_observed": None if tower_height_obs is None else round(tower_height_obs, 4),
             "min_stability_margin_mm": None if not self.margins else round(1e3 * min(self.margins), 2),
             "tower_stable_by_vision": stable, "sim_time_s": round(sim_time, 1),
             "wall_time_s": round(time.time() - self.t_wall0, 1)}
        if truth:
            r["ground_truth_eval"] = truth
        return r


# =====================================================================================
#  task_manager.py  - the autonomous loop
# =====================================================================================
class TaskManager:
    POS_OK, POS_CORRECT, TILT_OK, TILT_BAD = 0.008, 0.015, 2.5, 6.0

    def __init__(self, env, ctrl, ik, perc, lidar, chk, planner, grasp, stack, stab, metrics, args):
        self.env, self.ctrl, self.ik, self.perc, self.lidar = env, ctrl, ik, perc, lidar
        self.chk, self.planner, self.grasp, self.stack, self.stab = chk, planner, grasp, stack, stab
        self.metrics, self.args = metrics, args
        self.tower: List[TowerBlock] = []
        self.known_h: Dict[str, float] = {}
        self.latest: Dict[str, Detection] = {}
        self.held = None
        self.tower_xy = None
        self.base_z = 0.0
        self.fail_count: Dict[str, int] = {}
        self.last_height = None
        self.last_stable = None

    def log(self, msg):
        print(f"[{self.env.sim_time:7.1f}s] {msg}", flush=True)

    # ---------------------------------------------------------------- scene knowledge
    def look(self):
        """Observe from the home pose (arm out of the way) and refresh the collision scene."""
        self.latest = self.perc.detect("overhead", self.known_h)
        if self.args.save_dir:
            self.perc.save_images(self.args.save_dir, f"t{int(self.env.sim_time):04d}")
        self._update_checker()
        return self.latest

    def _update_checker(self):
        self.chk.park_all()
        tower_colors = {b.color for b in self.tower}
        for c, d in self.latest.items():
            if c not in tower_colors and (self.held is None or c != self.held["color"]):
                self.chk.set_block(c, d.center, d.yaw)
        for b in self.tower:
            self.chk.set_block(b.color, b.center, b.yaw)
        self.chk.sync_fingers()
        self.chk.set_held(self.held["color"] if self.held else None, self.held["dz"] if self.held else 0.0)

    def go_home(self):
        self._update_checker()
        path = self.planner.plan(self.ctrl.q(), HOME_Q)
        self.ctrl.follow(path if path is not None else [HOME_Q])

    # ---------------------------------------------------------------- feasibility test
    def feasible(self, det, plan):
        q0 = self.ctrl.q()
        okp = False
        for g in self.grasp.candidates(det):
            if self.ik.solve(g.pre_pos, g.R, q0) is not None and self.ik.solve(g.pos, g.R, q0) is not None:
                okp = True
                break
        if not okp:
            return False
        for psi in self.grasp.place_yaws(det, plan["yaw"]):
            R = hand_rot(psi)
            if self.ik.solve(plan["center"] + [0, 0, PRE_PLACE_H], R, q0) is not None:
                return True
        return False

    def explain(self, det):
        """Human-readable reason why a block was not selected (debug aid)."""
        if det.partial:
            return "top face only partly visible"
        if det.tilt_deg > 8.0:
            return f"tilted {det.tilt_deg:.1f} deg"
        if det.size[1] > 0.07:
            return f"too wide for the gripper ({det.size[1]*1e3:.0f} mm)"
        plan = self.stack.plan_placement(det, self.tower, self.tower_xy, self.base_z)
        if plan is None:
            return "no stable placement on the tower"
        q0 = self.ctrl.q()
        gs = self.grasp.candidates(det)
        if not any(self.ik.solve(g.pre_pos, g.R, q0) is not None and self.ik.solve(g.pos, g.R, q0) is not None
                   for g in gs):
            return f"no IK solution for grasp at {np.round(det.center, 3)}"
        return f"no IK solution for placing at {np.round(plan['center'], 3)}"

    # ---------------------------------------------------------------- grasp verification
    def grasp_ok(self, body, width):
        q = self.env.finger_q()
        fl, fr, _ = self.env.contact_forces(body)
        return abs(2 * q - width) < 0.012 and q > 0.004 and fl > 1.0 and fr > 1.0

    # ---------------------------------------------------------------- PICK
    def pick(self, det):
        env, ctrl, ik = self.env, self.ctrl, self.ik
        body, W = env.block_body[det.color], det.size[1]
        self.metrics.grasp_attempts += 1
        self.known_h[det.color] = float(det.size[2])
        self.log(f"PICK {det.color}: {det.size[0]*1e3:.0f}x{det.size[1]*1e3:.0f}x{det.size[2]*1e3:.0f} mm "
                 f"at ({det.center[0]:.3f},{det.center[1]:.3f}) yaw {np.degrees(det.yaw):.0f} deg")
        ctrl.open_gripper(min(FINGER_MAX, W / 2 + 0.018))
        self._update_checker()
        q0, best = ctrl.q(), None
        for g in self.grasp.candidates(det):
            q_pre = ik.solve(g.pre_pos, g.R, q0)
            if q_pre is None:
                continue
            descent = ik.cartesian_path(q_pre, g.pre_pos, g.pos, g.R, 0.01)
            if descent is None or not self.chk.path_valid(descent, allow={body}):
                continue
            cost = np.linalg.norm(q_pre - q0)
            if best is None or cost < best[0]:
                best = (cost, g, q_pre, descent)
        if best is None:
            self.log("  no collision-free grasp found")
            return False
        _, g, q_pre, descent = best
        route = self.planner.plan(q0, q_pre)
        if route is None:
            self.log("  motion planner found no path to pre-grasp")
            return False
        ctrl.follow(route)
        arrived = ctrl.follow(descent, duration=PRE_GRASP_H / 0.05,
                              stop_fn=lambda: env.finger_obstacle_force(body) > 1.5)
        if not arrived:
            self.log(f"  fingers touched an obstacle while descending: {env.finger_contact_report()}")
        ctrl.close_gripper()
        if not self.grasp_ok(body, W):
            self.log(f"  grasp check FAILED: finger q={env.finger_q()*1e3:.1f} mm (block half-width "
                     f"{W/2*1e3:.1f} mm), touching {env.finger_contact_report()}")
            ctrl.open_gripper(g.open_q)
            ctrl.follow(descent[::-1], duration=2.0)
            return False
        up = ik.cartesian_path(descent[-1], g.pos, g.pos + [0, 0, LIFT_H], g.R, 0.01)
        if up is None:
            ctrl.open_gripper(g.open_q)
            return False
        ctrl.follow(up, duration=LIFT_H / 0.06)
        ctrl.hold(0.3)
        if not self.grasp_ok(body, W):
            self.log("  block slipped during lift")
            ctrl.open_gripper(g.open_q)
            return False
        self.held = dict(color=det.color, body=body, open_q=g.open_q, psi=g.psi, width=W, dz=g.dz)
        self.metrics.grasp_success += 1
        self.log("  grasp verified, block lifted")
        return True

    # ---------------------------------------------------------------- PLACE
    def place(self, det, plan):
        env, ctrl, ik, h = self.env, self.ctrl, self.ik, self.held
        target, body = np.asarray(plan["center"], float) + [0, 0, h["dz"]], h["body"]   # TCP target
        self.metrics.place_attempts += 1
        self.log(f"PLACE {det.color} at ({target[0]:.3f},{target[1]:.3f},{target[2]-h['dz']:.3f}) "
                 f"yaw {np.degrees(plan['yaw']):.0f} deg  predicted margin {plan['margin']*1e3:.1f} mm")
        self._update_checker()
        q0, best = ctrl.q(), None
        for psi in self.grasp.place_yaws(det, plan["yaw"]):
            R = hand_rot(psi)
            above = target + [0, 0, PRE_PLACE_H]
            q_above = ik.solve(above, R, q0)
            if q_above is None:
                continue
            slow0 = target + [0, 0, 0.02]
            p1 = ik.cartesian_path(q_above, above, slow0, R, 0.01)
            if p1 is None:
                continue
            p2 = ik.cartesian_path(p1[-1], slow0, target + [0, 0, -0.004], R, 0.003)
            if p2 is None:
                continue
            cost = np.linalg.norm(q_above - q0)
            if best is None or cost < best[0]:
                best = (cost, R, q_above, p1, p2)
        if best is None:
            self.log("  no IK solution for placement")
            return False
        _, R, q_above, p1, p2 = best
        route = self.planner.plan(q0, q_above)
        if route is None:
            self.log("  no collision-free transit path with the carried block")
            return False
        ctrl.follow(route)
        ctrl.follow(p1, duration=1.5)
        stop = lambda: env.contact_forces(body)[2] > 1.2
        touched = not ctrl.follow(p2, duration=0.024 / 0.008, stop_fn=stop)
        self.log("  contact detected, releasing" if touched else "  reached target height, releasing")
        ctrl.hold(0.3)
        self.held = None
        ctrl.open_gripper(h["open_q"])
        ctrl.hold(0.4)
        p_now, _ = env.tcp_pose()
        up = ik.cartesian_path(ctrl.q(), p_now, p_now + [0, 0, LIFT_H], R, 0.01)
        ctrl.follow(up if up is not None else [q_above], duration=LIFT_H / 0.06)
        return True

    # ---------------------------------------------------------------- closed-loop verification
    def verify(self, new: TowerBlock):
        """Look at the tower with RGB-D + lidar, compare with the plan, update the tower model."""
        self.env.run_for(1.0)                       # let the structure settle
        dets = self.look()
        rep = dict(status="ok", notes=[])
        d = dets.get(new.color)
        if d is None or np.hypot(*(d.center[:2] - self.tower_xy)) > 0.10:
            rep["status"] = "missing"
            return rep
        pos_err = float(np.linalg.norm(d.center[:2] - new.target_xy))
        sym = np.pi / 2 if d.symmetric else np.pi
        yaw_err = abs(wrap_pi((d.yaw - new.target_yaw) * (np.pi / sym))) * (sym / np.pi)
        rep.update(pos_err=pos_err, yaw_err=float(np.degrees(yaw_err)), tilt=d.tilt_deg, top_z=d.top_z)
        # other blocks: height of their visible top face + tilt
        for b in self.tower[:-1]:
            o = dets.get(b.color)
            if o is None:
                rep["notes"].append(f"{b.color} not visible")
                continue
            if abs(o.top_z - b.top_z) > 0.006 and not o.partial:
                rep["notes"].append(f"{b.color} top z off by {1e3*(o.top_z-b.top_z):.1f} mm")
                rep["status"] = "unstable"
            if o.tilt_deg > self.TILT_BAD and not o.partial:
                rep["notes"].append(f"{b.color} tilted {o.tilt_deg:.1f} deg")
                rep["status"] = "unstable"
        # lidar cross-check of the believed tower geometry
        scan = self.lidar.scan()
        lh = Lidar.tower_height(scan, self.tower_xy, self.base_z)
        for b, lc in zip(self.tower, Lidar.tower_check(scan, self.tower)):
            if lc["res"] is not None and (abs(lc["res"]) > 0.02 or lc["agree"] < 0.3):
                rep["notes"].append(f"lidar: {b.color} range residual {1e3*lc['res']:.0f} mm")
                if rep["status"] == "ok":
                    rep["status"] = "warn"
        rep["lidar_height"] = lh
        if pos_err > self.POS_CORRECT or d.tilt_deg > self.TILT_BAD:
            rep["status"] = "unstable"
        elif (pos_err > self.POS_OK or d.tilt_deg > self.TILT_OK) and rep["status"] == "ok":
            rep["status"] = "warn"
        # adopt the observed pose of the new top block
        new.center = np.array([d.center[0], d.center[1], d.top_z - new.size[2] / 2])
        new.yaw = float(d.yaw)
        ok, margin = self.stab.evaluate(self.tower)
        rep["margin"] = margin
        if not ok:
            rep["status"] = "unstable"
        return rep

    # ---------------------------------------------------------------- main loop
    def run(self):
        env, ctrl, args = self.env, self.ctrl, self.args
        ctrl.open_gripper()
        ctrl.follow([HOME_Q])
        env.run_for(0.5)
        pad = self.perc.survey()
        if pad is None:
            raise RuntimeError("target pad not detected - check the overhead camera view")
        self.tower_xy, self.base_z = pad["center"], pad["z"]
        self.log(f"target surface detected at ({self.tower_xy[0]:.3f},{self.tower_xy[1]:.3f}), "
                 f"z={self.base_z:.4f}; table z={pad['table_z']:.4f}")
        stop_reason, rounds = "block limit reached", 0
        while len(self.tower) < args.max_blocks and rounds < args.max_rounds:
            rounds += 1
            dets = self.look()
            tower_colors = {b.color for b in self.tower}
            table = [d for d in dets.values() if d.color not in tower_colors
                     or np.hypot(*(d.center[:2] - self.tower_xy)) > 0.12]
            unseen = [c for c in env.colors if c not in dets]
            self.log(f"vision: {len(table)} loose blocks: " + ", ".join(d.color for d in table)
                     + (f"  | not seen: {', '.join(unseen)}" if unseen else ""))
            if not table:
                stop_reason = "no blocks left"
                break
            skip = {c for c, n in self.fail_count.items() if n >= 2}
            sel = self.stack.choose_next(table, self.tower, self.tower_xy, self.base_z,
                                         self.feasible, skip)
            if sel is None:
                for d in table:
                    self.log(f"  {d.color}: {self.explain(d)}")
                stop_reason = "no remaining block can be added safely/reachably"
                break
            det, plan = sel
            if not self.pick(det):
                self.metrics.failed_grasps += 1
                self.fail_count[det.color] = self.fail_count.get(det.color, 0) + 1
                self.held = None
                self.go_home()
                continue
            if not self.place(det, plan):
                self.metrics.failed_placements += 1
                self.fail_count[det.color] = self.fail_count.get(det.color, 0) + 1
                ctrl.open_gripper()
                self.held = None
                self.go_home()
                continue
            new = TowerBlock(det.color, np.asarray(plan["center"], float), plan["yaw"],
                             det.size.copy(), det.mass_est, target_xy=np.asarray(plan["center"][:2]),
                             target_yaw=plan["yaw"])
            self.tower.append(new)
            self.go_home()
            rep = self.verify(new)
            self.log(f"VERIFY {new.color}: {rep['status']}  "
                     + ("" if rep['status'] == 'missing' else
                        f"pos err {1e3*rep['pos_err']:.1f} mm, yaw err {rep['yaw_err']:.1f} deg, "
                        f"tilt {rep['tilt']:.1f} deg, margin {1e3*rep['margin']:.1f} mm")
                     + (" | " + "; ".join(rep["notes"]) if rep["notes"] else ""))
            if rep["status"] == "missing":
                self.metrics.failed_placements += 1
                self.tower.pop()
                self.fail_count[new.color] = self.fail_count.get(new.color, 0) + 1
                if any(self.latest.get(b.color) is None or
                       np.hypot(*(self.latest[b.color].center[:2] - self.tower_xy)) > 0.12
                       for b in self.tower):
                    stop_reason = "tower collapse detected"
                    break
                continue
            self.metrics.pos_err.append(rep["pos_err"])
            self.metrics.yaw_err.append(rep["yaw_err"])
            self.metrics.tilt.append(rep["tilt"])
            self.metrics.margins.append(rep["margin"])
            if rep["status"] in ("warn", "unstable") and self.metrics.corrections < args.max_corrections \
                    and rep["status"] != "missing":
                self.log("  placement error -> corrective re-grasp and re-place")
                self.metrics.corrections += 1
                top = self.tower.pop()
                det2 = self.latest.get(top.color)
                if det2 is not None:
                    plan2 = self.stack.plan_placement(det2, self.tower, self.tower_xy, self.base_z)
                    if plan2 is not None and self.pick(det2) and self.place(det2, plan2):
                        redo = TowerBlock(top.color, np.asarray(plan2["center"], float), plan2["yaw"],
                                          top.size.copy(), top.mass, np.asarray(plan2["center"][:2]),
                                          plan2["yaw"])
                        self.tower.append(redo)
                        self.go_home()
                        rep = self.verify(redo)
                        self.log(f"VERIFY (after correction) {redo.color}: {rep['status']}")
                    else:
                        self.held = None
                        ctrl.open_gripper()
                        self.go_home()
                        stop_reason = "corrective action failed"
                        break
                else:
                    stop_reason = "block lost during correction"
                    break
            if rep["status"] == "unstable":
                stop_reason = "tower unstable - stacking stopped"
                break
            if rep["margin"] < self.stab.warn_margin:
                stop_reason = "stability margin too small to continue safely"
                break
        self.go_home()
        env.run_for(1.0)
        dets = self.look()
        scan = self.lidar.scan()
        self.last_height = Lidar.tower_height(scan, self.tower_xy, self.base_z)
        self.last_stable = all(dets.get(b.color) is not None and
                               np.hypot(*(dets[b.color].center[:2] - self.tower_xy)) < 0.10
                               for b in self.tower)
        self.log(f"STOP: {stop_reason}")
        return stop_reason

    # ---------------------------------------------------------------- evaluation (privileged)
    def ground_truth_eval(self):
        info = []
        for b in self.tower:
            p, R = self.env.block_truth(b.color)
            tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
            info.append(dict(color=b.color, xy_err_mm=round(1e3 * float(np.linalg.norm(p[:2] - self.tower_xy)), 1),
                             z=round(float(p[2]), 4), tilt_deg=round(tilt, 1)))
        height = max((i["z"] + 0.5 * self.known_h.get(i["color"], 0.0) for i in info), default=0.0) - self.base_z
        return dict(tower_height_m=round(height, 4), blocks=info)


# =====================================================================================
#  --check : self-test without robot motion
# =====================================================================================
def self_check(env, perc, lidar, ik, args):
    print("== MuJoCo", mujoco.__version__, "| bodies", env.model.nbody, "| joints", env.model.njnt,
          "| actuators", env.model.nu)
    pos, R = ik.fk(HOME_Q)
    print("home tcp position:", np.round(pos, 3), "  z-axis (should point down):", np.round(R[:, 2], 2))
    # verify TCP_OFFSET: lowest point of the finger collision geoms along the hand z axis
    m, d = env.model, env.data
    ext = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in env.finger_bodies and (m.geom_contype[g] or m.geom_conaffinity[g]):
            Rh = d.xmat[env.hand_body].reshape(3, 3)
            z = Rh[:, 2] @ (d.geom_xpos[g] - d.xpos[env.hand_body])
            ext.append(z + m.geom_rbound[g])
    if ext:
        print(f"fingertip (bounding-sphere estimate) ~{max(ext):.3f} m along hand z")
    print(f"fingertip measured by ray cast: {env.tip_z:.4f} m (ok={env.tip_measured}) -> TCP offset "
          f"{env.tcp_offset[2]:.4f} m along hand z")
    env.randomize_blocks()
    pad = perc.survey()
    print("pad:", pad)
    dets = perc.detect("overhead")
    print(f"detected {len(dets)}/{len(env.colors)} blocks")
    for c, d in sorted(dets.items()):
        p, Rt = env.block_truth(c)
        yaw_t = np.arctan2(Rt[1, 0], Rt[0, 0])
        per = np.pi / 2 if d.symmetric else np.pi
        dy = abs(wrap_pi((d.yaw - yaw_t) * (np.pi / per))) * (per / np.pi)
        print(f"  {c:8s} xy err {1e3*np.linalg.norm(d.center[:2]-p[:2]):5.1f} mm | z err "
              f"{1e3*(d.center[2]-p[2]):5.1f} mm | yaw err {np.degrees(dy):4.1f} deg | size "
              f"{np.round(d.size*1e3,0)} mm | partial={d.partial}")
    n_ok = n_feas = 0
    for d in dets.values():
        gs = GraspPlanner().candidates(d)
        if any(ik.solve(g.pos, g.R, HOME_Q) is not None for g in gs):
            n_feas += 1
        n_ok += 1
    print(f"IK-feasible top-down grasps: {n_feas}/{n_ok}")
    scan = lidar.scan()
    print(f"lidar: {np.isfinite(scan['ranges']).sum()}/{len(scan['ranges'])} rays hit, "
          f"{len(scan['points'])} points")
    out = args.save_dir or os.path.join(HERE, "check_output")
    perc.capture("overhead")
    perc.capture("tower_cam")
    perc.save_images(out, "check")
    print("images written to", out)


# =====================================================================================
#  main.py
# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default=XML_DEFAULT)
    ap.add_argument("--headless", action="store_true", help="no viewer window (uses EGL)")
    ap.add_argument("--check", action="store_true", help="self-test: perception / lidar / IK, no motion")
    ap.add_argument("--max-blocks", type=int, default=6)
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--max-corrections", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0, help="real-time factor for the viewer (0 = as fast as possible)")
    ap.add_argument("--no-trail", action="store_true")
    ap.add_argument("--save-dir", default=None, help="write RGB/depth snapshots + metrics.json here")
    ap.add_argument("--depth-noise", type=float, default=0.0005)
    ap.add_argument("--lidar-noise", type=float, default=0.002)
    args = ap.parse_args()

    env = Environment(args.xml, speed=args.speed, seed=args.seed)
    env.show_trail = not args.no_trail
    print(f"fingertip at {env.tip_z:.4f} m along the hand z axis (measured={env.tip_measured}); "
          f"TCP offset {env.tcp_offset[2]:.4f} m", flush=True)
    perc = Perception(env, depth_noise=args.depth_noise)       # create GL context BEFORE the viewer
    lidar = Lidar(env, noise=args.lidar_noise)
    ik = PandaIK(env)
    if args.check:
        self_check(env, perc, lidar, ik, args)
        return
    if not args.headless:
        env.start_viewer()
    ctrl = PandaController(env)
    chk = CollisionChecker(env)
    planner = MotionPlanner(chk, env.q_lo, env.q_hi, env.rng)
    metrics = Metrics()
    tm = TaskManager(env, ctrl, ik, perc, lidar, chk, planner, GraspPlanner(),
                     StackingPlanner(StabilityChecker()), StabilityChecker(), metrics, args)
    try:
        env.randomize_blocks()
        reason = tm.run()
        stacked = len(tm.tower)
        report = metrics.report(stacked, tm.last_height, env.sim_time, tm.ground_truth_eval(), tm.last_stable)
        report["stop_reason"] = reason
        print("\n================ RESULTS ================")
        for k, v in report.items():
            if k != "ground_truth_eval":
                print(f"{k:34s}: {v}")
        print("ground truth (evaluation only):", json.dumps(report["ground_truth_eval"]))
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            with open(os.path.join(args.save_dir, "metrics.json"), "w") as f:
                json.dump(report, f, indent=2)
        if env.viewer is not None:
            print("Close the viewer window to exit.")
            while env.viewer.is_running():
                env.step()
    except SystemExit:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
