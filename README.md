# T800 人形机器人 · MuJoCo 仿真脚本集

17 个由浅入深的脚本：从一块木块自由落体开始，到用强化学习策略让 T800 在 MuJoCo 里走起来，最后加上键盘遥控和场景里的木箱。

所有脚本都是单文件、可独立运行，编号即推荐的学习顺序。

## 脚本一览

| 编号 | 脚本 | 主题 | 运行 |
| --- | --- | --- | --- |
| 01 | `01_mujoco_helloworld.py` | MuJoCo 入门：木块自由落体 | `python 01_mujoco_helloworld.py` |
| 02 | `02_T800_info.py` | 模型有多少 body / 关节 / 电机 | `python 02_T800_info.py` |
| 03 | `03_T800_viewer.py` | 在 viewer 里显示机器人并 PD 站立 | `python 03_T800_viewer.py` |
| 04 | `04_T800_joints.py` | 关节全表：限位、qpos 地址、力矩上限 | `python 04_T800_joints.py --deg` |
| 05 | `05_T800_links.py` | 连杆表与运动学树 | `python 05_T800_links.py` |
| 06 | `06_T800_body_pos.py` | 每个连杆的世界坐标 / 安装位置 | `python 06_T800_body_pos.py` |
| 07 | `07_T800_skeleton.py` | 画骨架结构图（3D + 正视图） | `python 07_T800_skeleton.py --save` |
| 08 | `08_T800_state.py` | nq / nv / nu 与 qpos、qvel、ctrl 初值 | `python 08_T800_state.py` |
| 09 | `09_T800_monitor.py` | viewer + 每 500 ms 打印位置和姿态 | `python 09_T800_monitor.py` |
| 10 | `10_T800_ctrlrange.py` | 25 个电机的力矩上限 | `python 10_T800_ctrlrange.py` |
| 11 | `11_T800_clamp_test.py` | 超限输入到底被谁截断（钳制实验） | `python 11_T800_clamp_test.py` |
| 12 | `12_T800_simulate_ui.py` | 官方 Simulate 界面，拖滑块给力矩 | `python 12_T800_simulate_ui.py` |
| 13 | `13_T800_mnn_action_test.py` | MNN 策略单步推理自检 | `python 13_T800_mnn_action_test.py` |
| 14 | `14_T800_rl_walk.py` | RL 策略行走（带航向闭环，走直线） | `python 14_T800_rl_walk.py` |
| 15 | `15_T800_rl_walk_openloop.py` | 同上但开环，轨迹会走成弧线 | `python 15_T800_rl_walk_openloop.py` |
| 16 | `16_T800_keyboard_walk.py` | 键盘 WASD 遥控行走 | `python 16_T800_keyboard_walk.py` |
| 17 | `17_T800_walk_with_box.py` | 键盘遥控 + 场景里一个可推动的木箱 | `python 17_T800_walk_with_box.py` |

## 目录结构

脚本按“与本文件同级”的相对路径查找模型和策略，放成下面这样就能直接跑：

```
.
├── 01_mujoco_helloworld.py
├── ...
├── 17_T800_walk_with_box.py
├── engineai_robotics_native_sdk-main/          # 需要自行放置
│   └── assets/
│       ├── resource/t800.xml                   # 主模型（自动 include 机器人 + 地面）
│       └── config/t800/rl_walking_example/policy/
│           └── t800_260618_165257_30000.mnn    # 14-17 用的行走策略
├── policy/
│   └── t800_260318_150533_60000.mnn            # 13 用的策略
├── README.md
└── README_EN.md
```

`t800.xml` 会通过 `<include>` 把 `serial_t800.xml`（机器人本体）和 `ground.xml`（地面）一起加载，所以只需要保证整个 SDK 目录结构完整。脚本 01 是纯 MJCF 字符串，不依赖任何外部文件。

## 环境准备

依赖：

| 包 | 用途 | 说明 |
| --- | --- | --- |
| `mujoco` | 全部脚本 | 需 ≥ 3.2（17 用了 `MjSpec` 动态建模），已在 4.1.0 上验证 |
| `numpy` | 全部脚本 | 矩阵与数组运算 |
| `matplotlib` | 仅 07 | 画骨架图 |
| `MNN` | 13-17 | 推理 `.mnn` 策略网络 |

推荐用 conda 建一个独立环境：

```bash
conda create -n t800 python=3.10 -y
conda activate t800
pip install mujoco numpy matplotlib MNN
```

操作系统：**16、17 只能在 Windows 上跑**，它们用 Win32 低级键盘钩子（`ctypes.windll` + `WH_KEYBOARD_LL`）读键并拦截 viewer 的快捷键；其余 15 个脚本跨平台。带 viewer 的脚本需要一个能开图形窗口的环境（本地桌面即可，纯 SSH 无显示时会打不开窗口）。

先跑 01 确认环境没问题：

```bash
python 01_mujoco_helloworld.py
```

## 脚本详解

### 第一阶段：MuJoCo 基础

**01 `01_mujoco_helloworld.py`** — 一块 0.30 × 0.30 × 0.20 m 的木块从 8 m 高自由落体，每 200 ms（仿真时间）打印一次离地高度和竖直速度，落地即停。

- `--viewer` 打开可视化窗口，`--realtime` 按真实时间节流（约 1.3 s 落完）。
- 输出会同时给出理论对照：落地时间 1.277 s、落地速度 12.53 m/s。
- 模型用 MJCF 字符串直接写在代码里，是理解 `mj_step` / `data.time` / `qvel` 最省事的一课。
- 小提示：文件头说明里写的密度是 600 kg/m³，代码里 `geom` 实际是 60 kg/m³，质量约 1.08 kg，以代码为准。

### 第二阶段：认识 T800 模型

这一组都是“把模型读出来、看清楚”，不涉及控制，可以放心在无界面环境下跑。

**02 `02_T800_info.py`** — 模型体检：body（30）、驱动关节（25）、电机（25）、nq/nv、geom 数、整机质量、仿真步长，并列出前 5 个关节名。

**04 `04_T800_joints.py`** — 关节全表：序号、名称、类型、qpos 地址、限位、所属部位、对应电机、力矩上限；`--deg` 用角度表示限位。末尾按部位统计数量。

**05 `05_T800_links.py`** — 连杆表（名称、父连杆、安装偏置、质量、所挂关节、geom 数），最后用缩进画出整棵运动学树。脚底、手腕这类 body 质量只有 1e-3 kg，是挂接触几何和传感器的“占位体”，真实质量算在上一级。

**06 `06_T800_body_pos.py`** — 每个连杆的位置。默认世界坐标（`data.xpos`，需先 `mj_forward`），`--local` 换成相对父连杆的安装偏置。还会打印浮动基座高度和最低连杆。

**07 `07_T800_skeleton.py`** — 用 matplotlib 把 30 个连杆连成骨架：左边 3D 斜视图、右边正视图，六个部位用不同颜色，便于检查左右对称。

```bash
python 07_T800_skeleton.py                    # 弹窗
python 07_T800_skeleton.py --save             # 存成 07_T800_skeleton.png
python 07_T800_skeleton.py --labels all --elev 20 --azim -70
```

中文标注会自动在“微软雅黑 / SimHei / Noto Sans CJK / 文泉驿”里挑一个可用字体，并关掉 `unicode_minus` 避免负号变方块。

**08 `08_T800_state.py`** — 讲清三个核心数组：`qpos`(32)、`qvel`(31)、`ctrl`(25)，逐个元素打印初值并分段说明含义。`qpos` 比 `qvel` 多 1，是因为四元数用 4 个数表示 3 个转动自由度。

**10 `10_T800_ctrlrange.py`** — 25 个电机逐个列出 `ctrlrange`（力矩上下限）、是否限幅、gear、所属部位，末尾给出各部位上限分布和全局最大/最小/均值。T800 全是力矩电机（gear = 1），所以 `ctrlrange` 就是力矩范围。

### 第三阶段：显示与力矩控制

**03 `03_T800_viewer.py`** — 在 viewer 里实时显示 T800，用一组 PD 力矩把它“扶住”站立：`tau = Kp·(q_target − q) − Kd·qd`，再按 `actuator_ctrlrange` 裁剪。站立目标位姿和增益取自 SDK 的 `pd_stand/default.yaml`，为了不依赖 PyYAML 直接写成了常量。`--free` 不加控制，看它在重力下自己倒下。

**09 `09_T800_monitor.py`** — 在 03 基础上每 500 ms 打印一次浮动基座的位置和姿态角（四元数转 ZYX 欧拉角）。`--interval 0.2` 改打印频率，`--free` 看自由倒下的姿态变化。

**11 `11_T800_clamp_test.py`** — 给所有电机灌 1000 N·m（远超上限），分四组对照：

- A 不手动钳制直接写 `data.ctrl`：`data.ctrl` 保留原值，但引擎实际施加的 `data.actuator_force` 已被截断；
- B 先用 `np.clip` 按 `ctrlrange` 裁剪再写；
- C 输入 −1000 验证下限；
- D 反证：把 `ctrllimited` 关掉后 1000 会原样通过。

结论是“`data.ctrl` 是你写的，`data.actuator_force` 才是真正生效的”——这也是 03 号脚本为什么要自己做一次 `np.clip`。

**12 `12_T800_simulate_ui.py`** — 直接调起 MuJoCo 自带的 Simulate 界面（和官方 C++ 版同一个 UI），右侧 Control 面板给 25 个电机各一个力矩滑块。注意滑块给的是**力矩**不是目标角度：不拖的时候力矩为 0，机器人会自己倒下。

### 第四阶段：强化学习行走

策略是训练好的 `.mnn`，观测 1083 维、动作 22 维，控制周期 10 ms（100 Hz）。

**13 `13_T800_mnn_action_test.py`** — 最小可用的 MNN 推理自检：零观测进网络，看能不能正常吐出 22 维动作。用来先确认 MNN 装好了、策略文件和维度都对，再去跑 14 及之后的脚本。

**14 `14_T800_rl_walk.py`** — 标准 RL 部署闭环：拼观测 → MNN 推理 → 动作映射成目标关节角 → PD 算力矩 → `mj_step`。

策略本身只跟踪本体坐标系下的速度指令 `[vx, vy, wz]`；`wz` 恒为 0 时 yaw 会慢慢漂移（仿真里 60 s 能偏 160° 以上），前进方向跟着转，轨迹就成了大圆弧。所以这里额外加了两个很轻的 P 闭环：

```
wz = −heading_gain × yaw    # 航向拉回 0°
vy = −lateral_gain × y     # 横向位置拉回 0 m
```

它们只改速度指令，不动策略。

```bash
python 14_T800_rl_walk.py                       # 边看边走
python 14_T800_rl_walk.py --headless            # 不开窗口跑 8 s 打印结果
python 14_T800_rl_walk.py --speed 0.5           # 慢一点
python 14_T800_rl_walk.py --turn 0.3            # 一边走一边左转
python 14_T800_rl_walk.py --heading-gain 0      # 关掉航向闭环（等价开环）
```

**15 `15_T800_rl_walk_openloop.py`** — 和 14 唯一的区别：指令固定为 `[vx, 0, 0]`，不做任何反馈修正。用它可以直接看到“开环会走歪”这件事，也是理解 14 里那两个闭环为什么必要的对照组。参数少 `--turn / --heading-gain / --lateral-gain`。

**16 `16_T800_keyboard_walk.py`** — 键盘遥控：W 前进 0.4 m/s、S 后退 0.25 m/s、A/D 左右各 0.2 m/s，松开即停，航向用 P 闭环压住。

它必须用 Windows 低级键盘钩子的原因是：MuJoCo viewer 自己绑了这些键（A = 连杆连线、D = 关静态物体、方向键 = 改仿真速度），只“读”键盘会让画面跟着变形或闪烁。所以钩子负责记录 W/A/S/D 状态，并在 viewer 是前台窗口时把这 8 个键吞掉；焦点不在 viewer 上时按键照常传递，不影响打字。

**17 `17_T800_walk_with_box.py`** — 在 16 的基础上，用 `MjSpec` 在内存里给场景加一个 0.8 m 的正方体木箱（中心 (2.0, 0.0, 0.4)，正前方 2 m），**不修改 `t800.xml`**。木箱带自由关节，可以被推、被撞倒。

木箱自带 `freejoint` 后，它的 `qpos/qvel` 会追加在机器人后面，所以取机器人关节必须用固定切片 `qpos[7:32]` / `qvel[6:31]`，不能用 `qpos[7:]`——这是这个脚本最容易踩的坑。

木箱密度参数是 20 kg/m³（0.8³ × 20 ≈ 10 kg）；文件头注释里的 307 kg 是按 600 kg/m³ 估的，以代码和运行时打印为准。

## 关键概念速查

**三个核心数组**（MuJoCo 约定，T800 的维度）：

| 数组 | 维度 | 构成 |
| --- | --- | --- |
| `qpos` | 32 | 3 基座位置 + 4 基座四元数 + 25 关节角 |
| `qvel` | 31 | 3 基座线速度 + 3 基座角速度 + 25 关节角速度 |
| `ctrl` | 25 | 25 个力矩电机的输入，单位 N·m |

**25 个关节的分组**（J00–J24，顺序在所有脚本里一致）：左腿 6 / 右腿 6 / 腰 1（J12）/ 左臂 5 / 右臂 5 / 头 2（J23、J24）。

**策略的输入输出**：

- 单帧观测 72 维 = 22 个受控关节的“关节角 − 默认角” + 22 个关节角速度 + 22 维上一步动作 + 3 维机身角速度 + 3 维重力投影；缩放后裁剪到 ±100。
- 最近 15 帧拼成 1080，末尾接 3 维速度指令（前两维 ×2 缩放），合计 **1083**。
- 输出 **22** 维动作，对应 25 个关节去掉腰和头；目标角 = 默认角 + 动作 × `ACTION_SCALE`。
- 启动前 0.5 s 从当前姿态线性过渡到策略目标，避免第一帧就跳。

**控制频率**：策略 100 Hz（10 ms 一拍），模型物理步长 2 ms，因此每拍跑 5 个 `mj_step`。所有 PD 力矩都会先按 `actuator_ctrlrange` 裁剪。

## 常见问题

- **`FileNotFoundError: 找不到模型文件`** — 没有把 `engineai_robotics_native_sdk-main` 放在脚本同级目录，或目录结构被改动导致 `<include>` 断链。
- **`ModuleNotFoundError: No module named 'MNN'`** — 13 及之后的脚本都要 MNN：`pip install MNN`，注意装进当前激活的 conda 环境。
- **`策略形状不对: 输入 (...), 输出 (...)`** — 拿错了 `.mnn`。必须是输入 `(1, 1083)`、输出 `(1, 22)`。
- **viewer 打不开 / 立刻退出** — 无图形环境（远程 SSH）或缺少 OpenGL。14/15 可以加 `--headless` 纯终端跑；13 完全不依赖窗口。
- **07 图里的中文变方块** — 系统缺中文字体，装 `fonts-noto-cjk` 或文泉驿即可，脚本会自动在候选字体里挑。
- **16/17 在 Linux/macOS 报 `ctypes.windll` 不存在** — 键盘钩子是 Windows 专有实现，跨平台请用 14/15。
- **按 WASD 没反应 / 提示“键盘拦截: 未启用”** — 让 viewer 窗口保持前台；钩子被安全软件拦掉时会退化成 `GetAsyncKeyState` 轮询，能走但不再拦截快捷键。
- **提示“机器人摔倒了，提前结束”** — 基座高度低于 0.55 m 的保护性退出，通常是策略没跑起来（维度不对）或初始过渡被打断。