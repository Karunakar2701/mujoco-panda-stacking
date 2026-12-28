
# MuJoCo Panda Stacking 

A Franka Emika Panda arm stacks four 5 cm cubes into a tower in the MuJoCo simulator, using its own inverse kinematics and a task-level feedback loop.

## Demo

<!-- Drag your .mp4 onto this line in GitHub's web editor. GitHub inserts the video link for you. -->


https://github.com/user-attachments/assets/2c1b8ecd-efca-4ce7-b336-86f6d50fce20



## Features

- **Task generator:** the job is written as a readable sequence of `move` and `grip` actions.
- **Just-in-time planning:** each action is planned when it starts, from the live simulation state.
- **Damped least-squares IK:** solved on a scratch `MjData`, so planning never disturbs the simulation.
- **Smooth motion:** straight Cartesian paths with smoothstep timing, played through position actuators.
- **Grasp check:** the finger opening is measured after closing, and a failed grasp is skipped.
- **In-hand correction:** the cube's offset and yaw in the gripper are compensated before placing.
- **Stacks on the real tower:** each cube is aligned to where the previous one actually landed.
- **Final report:** position error of every layer, with an OK / BAD verdict.

## How it works

For each cube (red, green, blue, yellow):

1. Move above the cube, matching the gripper yaw to its faces, and descend.
2. Close the gripper and verify the grasp.
3. Lift, then measure how the cube sits in the hand.
4. Compute the target on top of the previous cube.
5. Transport, lower, release and retreat.

The IK step is `dq = J^T (J J^T + λ²I)^-1 e`, where `e` stacks the position and rotation errors. Steps are capped in size and joint limits are enforced.

## Requirements

- Python 3 with `mujoco` and `numpy` (see `requirements.txt`)
- Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (not included in this repo)

### Set the robot model path

`stack_scene.xml` uses absolute paths from the author's computer. **Change them before running.**

1. Download the model:
   ```bash
   git clone https://github.com/google-deepmind/mujoco_menagerie.git
   ```
2. In `stack_scene.xml`, edit these two lines to point to your copy:
   ```xml
   <include file="/your/path/mujoco_menagerie/franka_emika_panda/panda.xml"/>
   <compiler angle="radian" meshdir="/your/path/mujoco_menagerie/franka_emika_panda/assets"/>
   ```

## Getting started

```bash
git clone https://github.com/Karunakar2701/mujoco-panda-stacking.git
cd mujoco-panda-stacking
pip install -r requirements.txt

python stack_cubes.py               # with viewer
HEADLESS=1 python stack_cubes.py    # no window, prints the report
```

On macOS, run the viewer version with `mjpython stack_cubes.py`.

To use a different scene file, set `STACK_XML=/path/to/scene.xml`.

## Project structure

```
mujoco-panda-stacking/
├── panda_stacking.py     # IK, executor and stacking task
├── stack_scene.xml    # MuJoCo scene: robot, table, cubes
├── requirements.txt
└── README.md
```

## Possible improvements

- Retry a failed grasp instead of skipping the cube
- Randomise the starting cube positions and measure the success rate
- Collision-aware motion planning
- Camera-based cube pose estimation instead of simulator state

## Acknowledgements

Built with [MuJoCo](https://github.com/google-deepmind/mujoco). The Franka Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

## License

The code is released under the MIT License. The robot model from MuJoCo Menagerie keeps its own license.
