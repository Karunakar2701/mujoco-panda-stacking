"""
Franka Panda stacks 4 cubes into a tower (MuJoCo).

Design
------
* A *task generator* (`task`) describes the job as a sequence of actions:
      move(...)  -> Cartesian line for the fingertip point (TCP), with a gripper yaw
      grip(...)  -> open / close the gripper and wait
* An *Executor* turns each action into a joint trajectory just-in-time
  (damped-least-squares IK on a scratch MjData) and plays it back through the
  position actuators.
* Because actions are planned when they start, the task can look at the live
  simulation state (where the cube really is, how it sits in the gripper,
  where the tower really is) = closed loop at the task level.

Run:   python stack_cubes.py            (viewer)
       HEADLESS=1 python stack_cubes.py (no window, prints a report)
"""
import os
import time
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML_PATH = os.environ.get("STACK_XML", os.path.join(HERE, "stack_scene.xml"))
HEADLESS = bool(os.environ.get("HEADLESS"))

model = mujoco.MjModel.from_xml_path(XML_PATH)
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

# ------------------------------------------------------------------ constants
HAND = model.body("hand").id
N_ARM = 7
GRIP_OPEN, GRIP_CLOSED = 255.0, 0.0
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])      # hand origin -> fingertip midpoint
JNT_LO, JNT_HI = model.jnt_range[:N_ARM, 0], model.jnt_range[:N_ARM, 1]

CUBE_NAMES = ["cube_red", "cube_green", "cube_blue", "cube_yellow"]
CUBE_IDS = [model.body(n).id for n in CUBE_NAMES]
HALF = 0.025                                    # cube half-size
TABLE_TOP = 0.30
TOWER_XY = np.array([0.48, 0.20])               # where the tower is built

FAST, MID, SLOW = 0.35, 0.25, 0.10              # average Cartesian speeds [m/s]

FINGER_ADR = [model.joint("finger_joint1").qposadr[0],
              model.joint("finger_joint2").qposadr[0]]

# Orientation of the hand at the home pose (pointing straight down), yaw = 0
R_HOME = data.xmat[HAND].reshape(3, 3).copy()
Q_HOME = np.zeros(4)
mujoco.mju_mat2Quat(Q_HOME, data.xmat[HAND])


# ------------------------------------------------------------------ helpers
def yaw_of(R):
    """Rotation about world Z of a rotation matrix's x-axis."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


YAW_HOME = yaw_of(R_HOME)


def fold(a):
    """Wrap an angle into (-pi/4, pi/4]: a cube looks identical every 90 deg."""
    return float(a - (np.pi / 2) * np.round(a / (np.pi / 2)))


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat_for_yaw(yaw):
    """Home orientation rotated by `yaw` about the world Z axis."""
    qz, q = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(qz, np.array([0.0, 0.0, 1.0]), yaw)
    mujoco.mju_mulQuat(q, qz, Q_HOME)
    return q


def tcp_position(d):
    return d.xpos[HAND] + d.xmat[HAND].reshape(3, 3) @ TCP_OFFSET


def finger_width():
    return float(sum(data.qpos[a] for a in FINGER_ADR))


# ------------------------------------------------------------------ IK
ik_data = mujoco.MjData(model)          # scratch copy: IK never touches the real sim
jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))


def fk_tcp(q):
    ik_data.qpos[:N_ARM] = q
    mujoco.mj_kinematics(model, ik_data)
    return tcp_position(ik_data)


def solve_ik(target_pos, target_quat, q_init, max_iter=500, tol_pos=2e-4, tol_rot=2e-3):
    """Damped least squares:  dq = J^T (J J^T + lambda^2 I)^-1 e   (returns q, |pos error|)."""
    q = q_init.copy()
    pos_err = np.zeros(3)
    for _ in range(max_iter):
        ik_data.qpos[:N_ARM] = q
        mujoco.mj_kinematics(model, ik_data)
        mujoco.mj_comPos(model, ik_data)
        tcp = tcp_position(ik_data)
        pos_err = target_pos - tcp

        cur, neg, eq, rot_err = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(cur, ik_data.xmat[HAND])
        mujoco.mju_negQuat(neg, cur)
        mujoco.mju_mulQuat(eq, target_quat, neg)        # world-frame error quaternion
        mujoco.mju_quat2Vel(rot_err, eq, 1.0)           # -> rotation vector

        if np.linalg.norm(pos_err) < tol_pos and np.linalg.norm(rot_err) < tol_rot:
            break
        mujoco.mj_jac(model, ik_data, jacp, jacr, tcp, HAND)
        J = np.vstack([jacp[:, :N_ARM], jacr[:, :N_ARM]])
        e = np.concatenate([pos_err, rot_err])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        n = np.linalg.norm(dq)
        if n > 0.2:
            dq *= 0.2 / n
        q = np.clip(q + dq, JNT_LO, JNT_HI)
    return q, float(np.linalg.norm(pos_err))


def plan_line(q0, p0, p1, yaw0, yaw1, n):
    """Straight line p0->p1 while rotating the gripper yaw0->yaw1; warm-started IK."""
    Q, q, worst = [q0.copy()], q0.copy(), 0.0
    for s in np.linspace(0.0, 1.0, n + 1)[1:]:
        q, err = solve_ik(p0 + s * (p1 - p0), quat_for_yaw(yaw0 + s * (yaw1 - yaw0)), q)
        Q.append(q.copy())
        worst = max(worst, err)
    return np.array(Q), worst


# ------------------------------------------------------------------ actions
def move(label, pos, yaw, speed):
    return dict(kind="move", label=label, pos=np.asarray(pos, float), yaw=float(yaw), speed=speed)


def grip(label, cmd, wait):
    return dict(kind="grip", label=label, cmd=cmd, wait=wait)


class Executor:
    """Plans each action when it starts and plays it back with smoothstep timing."""

    def __init__(self):
        self.q = data.qpos[:N_ARM].copy()     # last commanded joint target
        self.yaw = 0.0                        # last commanded gripper yaw
        self.grip = GRIP_OPEN
        self.seg = None
        self.finished = False
        self.gen = task(self)

    def _build(self, a, t):
        print(f"t={t:6.2f}s  {a['label']}")
        if a["kind"] == "grip":
            return dict(Q=np.array([self.q, self.q]), grip=a["cmd"], t0=t, t1=t + a["wait"], yaw=self.yaw)
        p0, p1 = fk_tcp(self.q), a["pos"]
        dist, dyaw = np.linalg.norm(p1 - p0), abs(a["yaw"] - self.yaw)
        dur = max(0.6, dist / a["speed"], dyaw / 0.8)
        n = int(np.clip(max(dist / 0.01, dyaw / 0.05), 4, 100))
        Q, worst = plan_line(self.q, p0, p1, self.yaw, a["yaw"], n)
        if worst > 0.005:
            print(f"   WARNING: IK error {worst*1000:.1f} mm on '{a['label']}' (target may be unreachable)")
        return dict(Q=Q, grip=self.grip, t0=t, t1=t + dur, yaw=a["yaw"])

    def control(self, t):
        while not self.finished and (self.seg is None or t >= self.seg["t1"]):
            if self.seg is not None:                       # commit the finished segment
                self.q, self.yaw, self.grip = self.seg["Q"][-1].copy(), self.seg["yaw"], self.seg["grip"]
                self.seg = None
            act = next(self.gen, None)
            if act is None:
                self.finished = True
                break
            self.seg = self._build(act, t)
        if self.seg is None:
            q, g = self.q, self.grip
        else:
            s = self.seg
            u = (t - s["t0"]) / (s["t1"] - s["t0"])
            sm = u * u * (3.0 - 2.0 * u)                   # smoothstep: zero speed at both ends
            x = sm * (len(s["Q"]) - 1)
            i = min(int(x), len(s["Q"]) - 2)
            f = x - i
            q, g = (1 - f) * s["Q"][i] + f * s["Q"][i + 1], s["grip"]
        data.ctrl[:N_ARM] = q
        data.ctrl[7] = g


# ------------------------------------------------------------------ the task
def travel_z(exclude_id):
    """Cube-centre height that clears every other cube (incl. the tower) with margin."""
    tops = [data.xpos[b][2] + HALF for b in CUBE_IDS if b != exclude_id]
    return max(tops + [TABLE_TOP]) + HALF + 0.05


def task(ex):
    placed = []                                            # body ids already in the tower
    for name in CUBE_NAMES:
        bid = model.body(name).id

        # ---- 1. go to the cube (position and yaw read from the live sim) ----
        cube = data.xpos[bid].copy()
        yaw = fold(yaw_of(data.xmat[bid].reshape(3, 3)))   # align fingers with the cube faces
        z_tr = travel_z(bid)
        yield move(f"{name}: move above", [cube[0], cube[1], z_tr], yaw, FAST)
        yield move(f"{name}: descend", cube, yaw, SLOW)

        # ---- 2. grasp, then verify with the finger opening ----
        yield grip(f"{name}: close gripper", GRIP_CLOSED, 0.9)
        w = finger_width()
        if not 0.035 < w < 0.075:
            print(f"   WARNING: grasp of {name} failed (finger width {w*1000:.0f} mm), skipping")
            yield grip(f"{name}: open", GRIP_OPEN, 0.5)
            yield move(f"{name}: back up", [cube[0], cube[1], z_tr], yaw, SLOW)
            continue
        tcp = tcp_position(data)
        yield move(f"{name}: lift", [tcp[0], tcp[1], z_tr], yaw, SLOW)

        # ---- 3. measure how the cube really sits in the hand ----
        hand_R = data.xmat[HAND].reshape(3, 3)
        off_local = hand_R.T @ (data.xpos[bid] - tcp_position(data))     # cube relative to TCP, hand frame
        yaw_g = yaw_of(hand_R) - YAW_HOME                                # gripper yaw
        delta = fold(yaw_of(data.xmat[bid].reshape(3, 3)) - yaw_g)       # cube yaw relative to gripper

        # ---- 4. where should it go? on top of the real previous cube ----
        if placed:
            prev = placed[-1]
            tgt = data.xpos[prev].copy()
            tgt[2] += 2 * HALF + 0.002
            want_yaw = fold(yaw_of(data.xmat[prev].reshape(3, 3)))       # match the cube below
        else:
            tgt = np.array([TOWER_XY[0], TOWER_XY[1], TABLE_TOP + HALF + 0.002])
            want_yaw = 0.0
        place_yaw = fold(want_yaw - delta)
        R_place = Rz(place_yaw) @ R_HOME
        tcp_tgt = tgt - R_place @ off_local               # TCP that puts the CUBE (not the TCP) on target
        above = tcp_tgt.copy()
        above[2] = max(travel_z(bid), tcp_tgt[2] + 0.06)

        yield move(f"{name}: transport to tower", above, place_yaw, MID)
        yield move(f"{name}: lower onto stack", tcp_tgt, place_yaw, SLOW)
        yield grip(f"{name}: release", GRIP_OPEN, 0.7)
        yield move(f"{name}: retreat", above, place_yaw, SLOW)
        placed.append(bid)

    yield grip("settle", GRIP_OPEN, 1.5)

    # ---- final report ----
    print("\n=== tower report ===")
    ok = len(placed) == len(CUBE_NAMES)
    for k, bid in enumerate(placed):
        exp = np.array([TOWER_XY[0], TOWER_XY[1], TABLE_TOP + HALF + k * 2 * HALF])
        err = data.xpos[bid] - exp
        good = np.linalg.norm(err[:2]) < 0.015 and abs(err[2]) < 0.01
        ok &= good
        print(f"layer {k+1}: {model.body(bid).name:12s} pos={np.round(data.xpos[bid], 3)} "
              f"xy err={np.linalg.norm(err[:2])*1000:4.1f} mm  z err={err[2]*1000:5.1f} mm  {'OK' if good else 'BAD'}")
    print("RESULT:", "tower built successfully" if ok else "tower incomplete / misaligned")


# ------------------------------------------------------------------ main loop
ex = Executor()

if HEADLESS:
    while not ex.finished and data.time < 300:
        ex.control(data.time)
        mujoco.mj_step(model, data)
else:
    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t_wall = time.time()
            ex.control(data.time)
            mujoco.mj_step(model, data)
            viewer.sync()
            sleep = model.opt.timestep - (time.time() - t_wall)
            if sleep > 0:
                time.sleep(sleep)
