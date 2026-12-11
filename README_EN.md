# T800 Humanoid · MuJoCo Simulation Scripts

Seventeen standalone scripts that climb a single learning curve: from a wooden block in free fall, through reading the T800 model apart, to driving the robot with a trained reinforcement-learning policy — and finally steering it with the keyboard, with a wooden crate in the scene.

Every script is a single file you can run on its own. The numbering is the recommended order.

## Script index

| # | Script | What it does | Run |
| --- | --- | --- | --- |
| 01 | `01_mujoco_helloworld.py` | MuJoCo basics: a block falling from 8 m | `python 01_mujoco_helloworld.py` |
| 02 | `02_T800_info.py` | Body / joint / actuator counts of the model | `python 02_T800_info.py` |
| 03 | `03_T800_viewer.py` | Show T800 in the viewer, hold it upright with PD | `python 03_T800_viewer.py` |
| 04 | `04_T800_joints.py` | Full joint table: limits, qpos address, torque cap | `python 04_T800_joints.py --deg` |
| 05 | `05_T800_links.py` | Link table plus the kinematic tree | `python 05_T800_links.py` |
| 06 | `06_T800_body_pos.py` | World pose / local mounting offset of every link | `python 06_T800_body_pos.py` |
| 07 | `07_T800_skeleton.py` | Plot the skeleton (3D + front view) | `python 07_T800_skeleton.py --save` |
| 08 | `08_T800_state.py` | nq / nv / nu and the initial qpos, qvel, ctrl | `python 08_T800_state.py` |
| 09 | `09_T800_monitor.py` | Viewer plus position/attitude printed every 500 ms | `python 09_T800_monitor.py` |
| 10 | `10_T800_ctrlrange.py` | Torque limits of all 25 motors | `python 10_T800_ctrlrange.py` |
| 11 | `11_T800_clamp_test.py` | Who actually clips an over-limit command | `python 11_T800_clamp_test.py` |
| 12 | `12_T800_simulate_ui.py` | Built-in Simulate UI, one torque slider per motor | `python 12_T800_simulate_ui.py` |
| 13 | `13_T800_mnn_action_test.py` | Single-step MNN inference sanity check | `python 13_T800_mnn_action_test.py` |
| 14 | `14_T800_rl_walk.py` | RL walking with heading feedback (goes straight) | `python 14_T800_rl_walk.py` |
| 15 | `15_T800_rl_walk_openloop.py` | Same, but open loop — the path curves | `python 15_T800_rl_walk_openloop.py` |
| 16 | `16_T800_keyboard_walk.py` | WASD keyboard teleoperation | `python 16_T800_keyboard_walk.py` |
| 17 | `17_T800_walk_with_box.py` | Teleoperation plus a pushable crate in the scene | `python 17_T800_walk_with_box.py` |

## Repository layout

Scripts look up the model and policies relative to their own directory. This layout runs as-is:

```
.
├── 01_mujoco_helloworld.py
├── ...
├── 17_T800_walk_with_box.py
├── engineai_robotics_native_sdk-main/          # you provide this
│   └── assets/
│       ├── resource/t800.xml                   # main model (includes robot + ground)
│       └── config/t800/rl_walking_example/policy/
│           └── t800_260618_165257_30000.mnn    # walking policy, used by 14-17
├── policy/
│   └── t800_260318_150533_60000.mnn            # policy used by 13
├── README.md
└── README_EN.md
```

`t800.xml` pulls in `serial_t800.xml` (the robot) and `ground.xml` (the floor) via `<include>`, so keep the SDK tree intact. Script 01 is pure MJCF embedded as a string and needs no external file at all.

## Requirements

| Package | Needed by | Notes |
| --- | --- | --- |
| `mujoco` | all scripts | ≥ 3.2 (`MjSpec` in 17); verified on 4.1.0 |
| `numpy` | all scripts | array math |
| `matplotlib` | 07 only | skeleton plot |
| `MNN` | 13-17 | runs the `.mnn` policies |

```bash
conda create -n t800 python=3.10 -y
conda activate t800
pip install mujoco numpy matplotlib MNN
```

Operating system: **16 and 17 are Windows-only** — they read the keyboard through a Win32 low-level hook (`ctypes.windll` + `WH_KEYBOARD_LL`) and swallow the viewer's own hotkeys. The other fifteen are cross-platform. Any script that opens a viewer needs a real display; a headless SSH session will fail to create the window.

Check your environment with the first script:

```bash
python 01_mujoco_helloworld.py
```

## Script by script

### Stage 1 — MuJoCo basics

**01 `01_mujoco_helloworld.py`** — a 0.30 × 0.30 × 0.20 m block drops from 8 m. Every 200 ms of simulated time it prints height above ground and vertical speed, and stops on landing.

- `--viewer` opens the visualiser, `--realtime` paces it to wall-clock time (the fall takes about 1.3 s).
- Prints the analytic reference too: 1.277 s to land, 12.53 m/s impact speed.
- The model is an MJCF string inside the file, which makes it the cheapest possible introduction to `mj_step`, `data.time` and `qvel`.
- Small caveat: the header comment mentions 600 kg/m³, but the geom is actually 60 kg/m³, giving a 1.08 kg block. The code is what runs.

### Stage 2 — Getting to know the model

These scripts only read the model — no control — so they are safe to run without a display.

**02 `02_T800_info.py`** — a health check of the model: 30 bodies, 25 actuated joints, 25 actuators, nq/nv, geom count, total mass, physics timestep, plus the first five joint names.

**04 `04_T800_joints.py`** — the full joint table: index, name, type, qpos address, limits, body part, driving actuator, torque cap. `--deg` switches limits to degrees. Ends with a per-part count.

**05 `05_T800_links.py`** — the link table (name, parent, mounting offset, mass, attached joints, geom count), then the whole kinematic tree drawn with indentation. Bodies like the foot sole and wrist end weigh 1e-3 kg: they are placeholders that only carry contact geoms and sensor sites, with the real mass accounted for one level up.

**06 `06_T800_body_pos.py`** — where every link sits. Default is world coordinates (`data.xpos`, valid after `mj_forward`); `--local` switches to the fixed mounting offset from the parent. Also reports the floating-base height and the lowest link.

**07 `07_T800_skeleton.py`** — draws the 30 links as a skeleton: 3D view on the left, front view on the right, six body parts in six colours, so left/right symmetry is easy to check.

```bash
python 07_T800_skeleton.py                    # show a window
python 07_T800_skeleton.py --save             # write 07_T800_skeleton.png
python 07_T800_skeleton.py --labels all --elev 20 --azim -70
```

Chinese labels pick the first available font among Microsoft YaHei, SimHei, Noto Sans CJK and WenQuanYi, and `unicode_minus` is disabled so minus signs do not turn into boxes.

**08 `08_T800_state.py`** — the three core arrays explained: `qpos` (32), `qvel` (31), `ctrl` (25), each dumped element by element with a breakdown. `qpos` is one longer than `qvel` because a quaternion spends four numbers on three rotational degrees of freedom.

**10 `10_T800_ctrlrange.py`** — per-motor `ctrlrange` (torque limits), whether it is limited, gear ratio, body part; then a per-part summary and the global max/min/mean. T800 motors are pure torque motors (gear = 1), so `ctrlrange` *is* the torque range.

### Stage 3 — Display and torque control

**03 `03_T800_viewer.py`** — shows T800 live and holds it up with a PD law: `tau = Kp·(q_target − q) − Kd·qd`, clipped to `actuator_ctrlrange`. The stand pose and gains come from the SDK's `pd_stand/default.yaml`; they are copied into constants here to avoid a PyYAML dependency. `--free` applies no control, so you can watch it collapse under gravity.

**09 `09_T800_monitor.py`** — 03 plus a status line every 500 ms: floating-base position and attitude as ZYX Euler angles converted from the quaternion. `--interval 0.2` changes the rate, `--free` shows the attitude changing as it falls.

**11 `11_T800_clamp_test.py`** — feeds 1000 N·m into every motor, far beyond any limit, in four cases:

- A: write `data.ctrl` without clipping — `data.ctrl` keeps 1000, but the force actually applied (`data.actuator_force`) is already clipped by the engine;
- B: `np.clip` against `ctrlrange` first, then write;
- C: −1000, to check the lower bound;
- D: counter-test with `ctrllimited` switched off, where 1000 passes through untouched.

The takeaway: `data.ctrl` is what you wrote, `data.actuator_force` is what happened. That is exactly why 03 clips on its own.

**12 `12_T800_simulate_ui.py`** — launches MuJoCo's built-in Simulate UI (the same UI as the official C++ program) with a torque slider per motor on the right. The sliders command **torque**, not target angle: leave them alone and the robot falls over.

### Stage 4 — Reinforcement-learning walking

The policy is a trained `.mnn` with a 1083-dim observation and a 22-dim action, evaluated every 10 ms (100 Hz).

**13 `13_T800_mnn_action_test.py`** — the smallest possible inference check: push a zero observation through the network and confirm it returns 22 numbers. Run this first to prove MNN is installed and the policy dimensions match before touching 14 and later.

**14 `14_T800_rl_walk.py`** — the standard deployment loop: build the observation → MNN inference → map the action to target joint angles → PD torque → `mj_step`.

The policy only tracks a body-frame velocity command `[vx, vy, wz]`. With `wz` pinned to zero the yaw drifts slowly — over 60 s of simulation it wanders past 160° — and since forward is body-frame, the path bends into a large arc. So two light P loops are layered on top:

```
wz = −heading_gain × yaw    # pull heading back to 0°
vy = −lateral_gain × y      # pull lateral offset back to 0 m
```

They only modify the velocity command; the policy itself is untouched.

```bash
python 14_T800_rl_walk.py                       # watch it walk
python 14_T800_rl_walk.py --headless            # 8 s, terminal output only
python 14_T800_rl_walk.py --speed 0.5           # walk slower
python 14_T800_rl_walk.py --turn 0.3            # walk and turn left
python 14_T800_rl_walk.py --heading-gain 0      # disable heading loop (= open loop)
```

**15 `15_T800_rl_walk_openloop.py`** — identical except the command is fixed at `[vx, 0, 0]` with no feedback. It is the control group that shows *why* the two loops in 14 exist: run it and watch the trajectory curve away. It has no `--turn / --heading-gain / --lateral-gain`.

**16 `16_T800_keyboard_walk.py`** — WASD teleoperation: W forward 0.4 m/s, S backward 0.25 m/s, A/D sideways 0.2 m/s, release to stop, heading held by the P loop.

The Windows low-level keyboard hook is not incidental: the MuJoCo viewer binds these very keys itself (A = connect links, D = hide static geoms, arrow keys = simulation speed/step), so merely *reading* the keyboard would also deform or flicker the scene. The hook records W/A/S/D state and swallows those eight keys while the viewer is the foreground window; when focus is elsewhere, keys pass through normally so typing is unaffected.

**17 `17_T800_walk_with_box.py`** — 16 plus a 0.8 m cube placed in memory via `MjSpec` (centre at (2.0, 0.0, 0.4), two metres ahead); `t800.xml` on disk is **not** modified. The crate has a free joint, so it can be pushed and knocked over.

Once the crate owns a `freejoint`, its `qpos`/`qvel` are appended after the robot's, so robot joints must be read with fixed slices `qpos[7:32]` / `qvel[6:31]` — never `qpos[7:]`. This is the easiest trap in the whole set.

The crate density is 20 kg/m³ (0.8³ × 20 ≈ 10 kg). The 307 kg figure in the header comment assumes 600 kg/m³; the code and the runtime print are authoritative.

## Quick reference

**The three core arrays** (MuJoCo convention, T800 dimensions):

| Array | Size | Contents |
| --- | --- | --- |
| `qpos` | 32 | 3 base position + 4 base quaternion + 25 joint angles |
| `qvel` | 31 | 3 base linear + 3 base angular + 25 joint velocities |
| `ctrl` | 25 | inputs of the 25 torque motors, in N·m |

**Joint grouping** (J00–J24, identical across all scripts): left leg 6 / right leg 6 / waist 1 (J12) / left arm 5 / right arm 5 / head 2 (J23, J24).

**Policy interface:**

- One observation frame is 72 dims: 22 joint-angle errors (relative to the default pose) + 22 joint velocities + 22 previous actions + 3 body angular velocities + 3 gravity components in the body frame; scaled, then clipped to ±100.
- The last 15 frames concatenate to 1080, followed by the 3-dim velocity command (first two scaled by 2) — **1083** total.
- The output is **22** dims, i.e. the 25 joints minus waist and head. Target angle = default angle + action × `ACTION_SCALE`.
- For the first 0.5 s the target blends linearly from the current pose into the policy target, so nothing snaps.

**Timing:** the policy runs at 100 Hz (10 ms per tick) while the physics step is 2 ms, so each tick advances five `mj_step` calls. Every PD torque is clipped against `actuator_ctrlrange` first.

## Troubleshooting

- **`FileNotFoundError: 找不到模型文件`** — `engineai_robotics_native_sdk-main` is not next to the scripts, or the tree was rearranged and an `<include>` now dangles.
- **`ModuleNotFoundError: No module named 'MNN'`** — everything from 13 onward needs MNN. `pip install MNN` into the active conda environment.
- **`策略形状不对: 输入 (...), 输出 (...)`** — wrong `.mnn`. It must be input `(1, 1083)`, output `(1, 22)`.
- **The viewer will not open / closes instantly** — no display or no OpenGL (headless SSH). Scripts 14 and 15 accept `--headless`; 13 needs no window at all.
- **Chinese labels become boxes in 07** — install a CJK font (`fonts-noto-cjk` or WenQuanYi); the script picks it up automatically.
- **16/17 fail with "`ctypes.windll` does not exist"** — the hook is Windows-only. Use 14/15 elsewhere.
- **WASD does nothing, or "键盘拦截: 未启用"** — keep the viewer window focused; if security software blocks the hook it degrades to `GetAsyncKeyState` polling, which still drives the robot but no longer swallows the viewer's hotkeys.
- **"机器人摔倒了，提前结束"** — a protective exit when the base drops below 0.55 m, usually a policy that never took over (wrong dimensions) or an interrupted startup blend.