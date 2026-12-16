# SO-101 Track 1

**[Stack V2 三种策略对比与配置](worklog/2026-12-16-stack-modes.md)** · [配对结果](worklog/robust/stack-modes.csv)

**[12 月 16 日三项同条件测试与实机限制](worklog/2026-12-16-camera.md)** · [腕相机安装对照](worklog/stack-rigid/wrist.html) · [三项仿真数据](worklog/stack-rigid/tasks.csv)

**[Stack 几何法对照实验 · 逐局结果和视频](worklog/stack-rigid/results.html)** · [Reproduce the recorded-view tests](worklog/stack-rigid/README.md) · [Full withdrawal and camera perturbations](worklog/2026-12-15-stack-stability.md)

**[Swap V2](worklog/2026-12-15-swap-v2.md)** | Paired simulation trials, console checks and hardware handoff

**[Sequential dual-arm Swap](worklog/2026-12-15-swap.md)** | Simulation results, MP4 replay commands and hardware assumptions

**Word arithmetic in simulation** · [Timed trials](worklog/2026-12-14-arithmetic.csv) · [Run the sequential task](track1/arithmetic/README.md)

**[Stack V2 现场速查 · 启动、双路录像、检查与标注](worklog/stack-v2/quickstart.md)** · [Recording tests](worklog/2026-12-14-stack-record.md)

[December 14 Stack V2 normalized policy](stack_v2_policy.py) · [Console setup](worklog/stack-v2/index.html) · [Offline tests](worklog/2026-12-14-stack-v2.md)

[December 13 Stack geometry results](worklog/stack-calibration/results.html) · [Reproduction and validation](worklog/stack-calibration/README.md) · [Real demonstration replay](worklog/stack-calibration/real-data.md)

Lift, Stack and Sort are implemented. See the [course guide](track1_guide.html) and the simulation results for [Lift](track1_plan.html), [Stack](stack_progress.html) and [Sort](sort_progress.html).

The [December 5 verification log](worklog/2026-12-05.md) records a rerun of all six baselines and the course data audit.

## Setup

Obtain the Track 1 reference bundle from the course and extract it so the SO-101 model is at `track1_details/track1_reference_scripts/assets/SO101/so101.urdf`. Keep the URDF, SRDF and meshes together. All three evaluators also accept `--urdf` for a model in another location. The course bundle, demonstration data and generated run outputs are local files. The hand-coded simulation controllers require no training data or checkpoint.

From the repository root in PowerShell, using CPython 3.13 and uv:

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m track1.evaluate_lift --seeds 100 --out runs/lift-smoke
```

## Run Lift

```powershell
.venv/Scripts/python.exe -m track1.evaluate_lift --seeds 100 --render-seeds 100 --out runs/lift-first
```

The evaluator writes `metrics.json`, and for each requested render seed, front and wrist RGB frames and a front-view GIF. Choose a fresh output directory for each run. For the CPU-only scripted batch, omit `--render-seeds`. The RGB baseline always needs offscreen GPU rendering.

```powershell
.venv/Scripts/python.exe -m track1.evaluate_lift --seeds (100..119) --out runs/lift-scripted-repeat
.venv/Scripts/python.exe -m track1.evaluate_lift --front-rgb --seeds (100..119) --out runs/lift-rgb-repeat
```

Use `--cube-xy 0.232 0` for the fixed centre start. Development seeds were 0–4. The initial held-out batch used 100–119.

## Run Stack

With the original reference bundle extracted, run `python -m track1.stack_mount --prepare /path/to/updated/so101.urdf` once to install the Dec 16 wrist model alongside the original. The recorded Stack profile and new Stack V2 setups use the prepared model. Explicit URDF paths and measured wrist extrinsics take priority. Use `python -m track1.stack_mount --camera camera.json` to inspect the active wrist transform before a session.

```powershell
.venv/Scripts/python.exe -m track1.evaluate_stack --seeds (100..119) --render-seeds 100 --out runs/stack-repeat
```

Stack reuses the right-arm scene and joint interface. Both 3 cm cubes start flat and axis-aligned in the right region. The reset samples both centres uniformly from the inset region, conditional on their separation being at least 6.5 cm. Pass paired `--red-xy` and `--green-xy` values in metres to set both positions. Omit `--render-seeds` for CPU-only evaluation.

The scripted collector grasps the red cube, estimates its offset relative to the gripper from simulator poses, and solves a new placement pose above the green cube. It lowers the red cube, opens the jaws and retreats. The evaluator requires red-on-green contact, green-on-table contact and no gripper contact during a stable 0.5-second window. The horizontal centre error must be at most 4 mm, vertical separation must be within 2 mm of 30 mm, and each cube must be within 8° of upright. The speed limits are 15 mm/s and 0.20 rad/s. Each trial reports both initial and final cube positions, centre and height errors, and outcome.

Stack now defaults to a 0.64 N·m gripper torque limit and 700 control steps. The midterm used 0.16 N·m and 420 steps. `track1.evaluate_stack` stops when the stable window first passes. The [geometry benchmark](worklog/stack-calibration/README.md) continues through the remaining commands and scores the final state. See the [December 14 comparison](worklog/2026-12-14-stack-audit.csv) for matched runs across three controller revisions.

By default, Stack uses simulator cube poses. Add `--front-rgb` to evaluate the camera controller with front and wrist RGB and joint readings.

To run the improved geometric controller with the rectified camera profile estimated from course footage, use

```powershell
.venv/Scripts/python.exe -m track1.evaluate_stack --front-rgb --front-profile stack --seeds (100..119) --out runs/stack-recorded-view
```

This profile enables wrist tracking, a per-episode cross-view correction and one initial survey if needed. Add `--no-rescan-home` for the passive occlusion fit. Add `--no-occlusion-tracking` as well for the previous no-survey method. The above command uses ordinary resets. The [paired stress tests](worklog/stack-rigid/README.md) add rotation, camera errors, JPEG encoding and arm joint quantization. Neither simulated survey nor passive wrist-occlusion fitting is enabled on the physical console.

Optional pickup and pre-release feedback, paired disturbance examples and hardware limitations are documented in [Stack visual feedback](worklog/stack-feedback/README.md).

## Run Sort

```powershell
.venv/Scripts/python.exe -m track1.evaluate_sort --seeds (100..119) --render-seeds 100 --out runs/sort-repeat
```

The right base stays at the tabletop-frame origin. The left base is at `(0, 0.358, 0)` m. Both arms face +x. The right, middle and left interiors share x = 0.150–0.314 m and use y = −0.083–0.083 m, 0.101–0.257 m and 0.275–0.441 m, respectively. Both cube centres are sampled from the middle interior inset by 15 mm, conditional on at least 55 mm between them. Either color can start anywhere in that inset. Use paired `--red-xy` and `--green-xy` options for a fixed start.

The environment uses 12 absolute joint targets in radians, six for the left arm followed by six for the right. Each arm uses the same joint order as Lift. Proprioception is `state.arm` in the same order. With `rgb_observations=True`, `image` includes `front`, `left_wrist` and `right_wrist`. Omit `--render-seeds` for a CPU-only evaluation. The scene advances eight physics steps at 240 Hz per 30 Hz control sample, with a 960-step cap.

The scripted controller uses exact simulator cube poses. The right arm moves red to the right, returns home, and then the left arm moves green to the left. During lowering the controller aims for 3 mm of tabletop clearance and checks that the actual lowest corner is within 8 mm before commanding the gripper to open.

Success requires the entire footprint of each cube to be inside its assigned region. Both cubes must touch the tabletop, be free of arm contact, and remain under 15 mm/s linear and 0.20 rad/s angular speed for 15 consecutive samples. The evaluator records both cube positions, target and settling status, pre-opening clearance, and sampled arm-to-arm contact. See the [Sort work log](worklog/2026-11-25.md) for results.

Add `--front-rgb` to run Sort with calibrated front RGB and joint readings. The RGB modes for Stack and Sort both require offscreen rendering. Front and wrist camera models and the robot geometry are fixed calibration inputs. Policy actions use image data and joint angles. Simulator cube poses are used to score and diagnose the rollouts.

## Course data and midterm

The local course release lives at `dataset/eai/{lift,stack,sort}` in LeRobot v3.0 format. To verify the archive, Parquet episode boundaries, and sample video frames, install the optional reader dependencies and run:

~~~powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-data.txt
.venv/Scripts/python.exe -m track1.inspect_course_data --archive dataset.zip --out runs/course-data-audit
~~~

The [camera and data work log](worklog/2026-11-25-midterm.md) records the data schema, runs and results. Confirm recording and runtime joint units before converting or replaying hardware actions. The [midterm source and build instructions](midterm/README.md) use the official NeurIPS 2026 template.

## Scene and interface

- The right arm base is the origin. Positive x points into the table, positive y points to the left from the robot-side edge, and positive z is up. The tabletop lies at z = 0. The table and markings approximate the course diagram, with the base aligned to the nominal right-arm footprint.
- The right region spans x = 0.150–0.314 m and y = −0.083–0.083 m. The 3 cm cube starts flat and axis-aligned. Its centre is sampled uniformly within that rectangle inset by 1.5 cm on each side.
- `LiftEnv.reset(seed=...)` restores the arm and cube, then settles physics. `step(action)` accepts six absolute target positions in radians, in the order shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper. The drives advance at 240 Hz with eight physics substeps per action, giving 30 control steps per second and a 200-step episode cap.
- The default observation holds right-arm joint positions. `LiftEnv(rgb_observations=True)` adds `image.front` and `image.wrist` as 480 × 640 × 3 RGB uint8 arrays. The wrist camera mounts on the URDF camera link. The front camera uses an approximate fixed pose and a pinhole model. The course runner’s final schema and real camera calibration still need verification.
- The evaluator computes the lowest cube corner from its simulated position and orientation. Success requires at least 5 cm of clearance above the table and contact with both jaws for three consecutive control samples. Reward is 1 on success and 0 otherwise. The initial and final cube positions, peak clearance and outcome are recorded for every seed.

## Controllers

The scripted collector uses the simulated cube position at reset. It solves bounded inverse kinematics for approach, descend and lift poses, and closes the jaw through the simulator drives between descent and lift.

The RGB baseline uses one front image at reset. It detects the red pixels and fits the projection of an axis-aligned 3 cm cube using the fixed simulated camera calibration. The estimated tabletop centre drives the same inverse-kinematics controller. This is a simulation baseline with a static initial view, known geometry, and no real-camera distortion or runtime interface integration. The simulator’s cube pose is used by the evaluator to score success and measure localization error.

See the [dated run log](worklog/2026-11-24.md) for trial results and evidence.
