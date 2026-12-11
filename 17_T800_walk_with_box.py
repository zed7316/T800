"""17_T800_walk_with_box.py

用键盘 WASD 遥控 T800 行走,场景里多放一个 0.8 m 的正方体木箱。
木箱在机器人正前方 2 m 处,只存在于本脚本的仿真里(t800.xml 没有被修改),
是在加载模型时用 MjSpec 动态加进去的。

    W: 前进      S: 后退
    A: 向左平移  D: 向右平移
    松开按键即停,关闭窗口退出。

速度是慢速:前进 0.4 m/s、后退 0.25 m/s、左右各 0.2 m/s。

木箱参数:
    边长 0.8 m,中心在 (2.0, 0.0, 0.4),密度 20 kg/m^3(木头),
    质量约 307 kg,带自由关节,可以被推、被撞倒。

为什么需要键盘钩子:
    MuJoCo viewer 给不少按键绑了自己的快捷键:
        A = 画连杆连线(AUTOCONNECT)   D = 关静态物体(STATIC)
        X = 关纹理(TEXTURE)          Z = 灯光   Q = 相机   E = 约束
        方向键 = 改仿真速度 / 单步
    如果只是"读"键盘,viewer 也会收到这些键,于是按 A/D 画面会变形、
    按方向键会闪。所以这里用 Windows 低级键盘钩子(WH_KEYBOARD_LL):
        - 由钩子记录 W/A/S/D 的按下状态(不再依赖轮询)
        - 当 viewer 是前台窗口时,把这 8 个键吞掉,viewer 完全收不到
    焦点在控制台或别的窗口时,按键照常传下去,不影响正常打字。

注意:
    木箱自带一个 freejoint,它的 qpos/qvel 追加在机器人后面,
    所以取机器人关节要用固定切片 qpos[7:32] / qvel[6:31],
    不能用 qpos[7:](那样会把木箱的位姿也算进关节里)。

用法:
    python 17_T800_walk_with_box.py
"""

import ctypes
import math
import os
import threading
import time
from ctypes import wintypes

import MNN
import mujoco
import mujoco.viewer
import numpy as np

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")
POLICY_PATH = os.path.join(SDK_DIR, "assets", "config", "t800",
                           "rl_walking_example", "policy",
                           "t800_260618_165257_30000.mnn")

# ---------------------------------------------------------------------------
# 木箱参数:边长 0.8 m,中心放在机器人正前方 2 m 的地面上
# ---------------------------------------------------------------------------
BOX_SIZE = 0.8
BOX_POS = (2.0, 0.0, BOX_SIZE / 2)   # z = 0.4,正好坐在地面上
BOX_DENSITY = 20.0                   # 木头密度 [kg/m^3],质量约 307 kg

# 机器人有 25 个关节;木箱的 freejoint 追加在后面,所以取关节要用固定切片
NUM_ROBOT_JOINTS = 25
QPOS_JOINTS = slice(7, 7 + NUM_ROBOT_JOINTS)
QVEL_JOINTS = slice(6, 6 + NUM_ROBOT_JOINTS)


def load_model():
    """加载 t800.xml,并用 MjSpec 在内存里加一个木箱(不修改 xml 文件)。"""
    spec = mujoco.MjSpec.from_file(MODEL_PATH)
    box = spec.worldbody.add_body(name="wood_box", pos=list(BOX_POS))
    box.add_freejoint(name="wood_box_free")
    box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[BOX_SIZE / 2] * 3,
                 density=BOX_DENSITY,
                 rgba=[0.6, 0.4, 0.2, 1.0])
    return spec.compile()


# ---------------------------------------------------------------------------
# 控制参数
# ---------------------------------------------------------------------------
SPEED_FORWARD = 0.4    # 前进 [m/s]
SPEED_BACKWARD = 0.25  # 后退 [m/s]
SPEED_SIDE = 0.2       # 左右平移 [m/s]
HEADING_GAIN = 1.5     # 航向闭环增益

# 策略相关常量,来自 assets/config/t800/rl_walking_example/default.yaml
NUM_OBS = 72
NUM_HISTORY = 15
NUM_ACTION = 22
CONTROL_DT = 0.01      # 10 ms 推理一次
TRANSITION_TIME = 0.5  # 启动时从当前姿态过渡到策略姿态的时间

# 受控关节:25 个关节去掉腰(J12)和头(J23、J24)
ACTIVE_JOINTS = np.array(list(range(0, 12)) + list(range(13, 23)))

DEFAULT_Q = np.array([
    -0.06, 0.0, 0.0, 0.12, -0.06, 0.0,      # 左腿
    -0.06, 0.0, 0.0, 0.12, -0.06, 0.0,      # 右腿
    0.0,                                     # 腰
    0.0, 0.15, 0.0, -0.25, 0.0,             # 左臂
    0.0, -0.15, 0.0, -0.25, 0.0,            # 右臂
    0.0, 0.0,                                # 头
])

KP = np.array([180, 100, 100, 180, 40, 40] * 2 + [100]
              + [60, 50, 50, 60, 50] * 2 + [100, 100], dtype=float)
KD = np.array([5, 3, 3, 5, 0.3, 0.3] * 2 + [5]
              + [0.3] * 5 + [0.3] * 5 + [1, 1], dtype=float)

ACTION_SCALE = np.array([
    0.5, 0.2, 0.2, 0.5, 0.5, 0.2,           # 左腿
    0.5, 0.2, 0.2, 0.5, 0.5, 0.2,           # 右腿
    0.2, 0.2, 0.05, 0.2, 0.05,              # 左臂
    0.2, 0.2, 0.05, 0.2, 0.05,              # 右臂
])

OBS_SCALE = np.concatenate([
    np.ones(NUM_ACTION),
    np.full(NUM_ACTION, 0.05),
    np.ones(NUM_ACTION),
    np.ones(3),
    np.ones(3),
]).astype(np.float32)

COMMAND_OBS_SCALE = np.array([2.0, 2.0, 1.0], dtype=np.float32)

# ---------------------------------------------------------------------------
# 键盘:低级钩子
# ---------------------------------------------------------------------------
VK_W, VK_A, VK_S, VK_D = 0x57, 0x41, 0x53, 0x44
VK_LEFT, VK_UP, VK_RIGHT, VK_DOWN = 0x25, 0x26, 0x27, 0x28

# 需要拦截的键:WASD + 方向键
BLOCKED_VKS = frozenset({VK_W, VK_A, VK_S, VK_D,
                         VK_LEFT, VK_UP, VK_RIGHT, VK_DOWN})

WH_KEYBOARD_LL = 13
WM_KEYDOWN, WM_KEYUP = 0x0100, 0x0101
WM_SYSKEYDOWN, WM_SYSKEYUP = 0x0104, 0x0105


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("vkCode", wintypes.DWORD),
                ("scanCode", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class Keyboard:
    """用低级键盘钩子读 WASD,并在 viewer 是前台窗口时把按键吞掉。"""

    def __init__(self, target_hwnd):
        self.target_hwnd = target_hwnd
        self.pressed = set()
        self.hook_ok = False
        self._lock = threading.Lock()
        self._ready = threading.Event()

        # 低级钩子必须跑在带消息循环的线程里,所以单开一个 daemon 线程
        threading.Thread(target=self._hook_thread, daemon=True).start()
        self._ready.wait(2.0)

    def _hook_thread(self):
        user32 = ctypes.windll.user32
        hook_proc_type = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        # 64 位下必须声明参数/返回类型,否则句柄会被截断、lParam 会溢出
        user32.SetWindowsHookExW.argtypes = [
            ctypes.c_int, hook_proc_type, ctypes.c_void_p, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = ctypes.c_void_p
        user32.CallNextHookEx.argtypes = [
            ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = ctypes.c_ssize_t
        user32.GetForegroundWindow.restype = ctypes.c_void_p

        def proc(n_code, w_param, l_param):
            if n_code == 0:
                info = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                vk = info.vkCode
                if vk in BLOCKED_VKS:
                    if w_param in (WM_KEYDOWN, WM_SYSKEYDOWN):
                        with self._lock:
                            self.pressed.add(vk)
                    elif w_param in (WM_KEYUP, WM_SYSKEYUP):
                        with self._lock:
                            self.pressed.discard(vk)

                    # viewer 在前台时把键吃掉,不让它触发显示快捷键
                    if user32.GetForegroundWindow() == self.target_hwnd:
                        return 1
            return user32.CallNextHookEx(None, n_code, w_param, l_param)

        self._proc = hook_proc_type(proc)   # 必须保住引用,否则回调会被回收
        # 低级键盘钩子的回调在本进程里,模块句柄必须传 0(传 python.exe 的句柄会报 126)
        self._hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._proc, 0, 0)
        self.hook_ok = bool(self._hook)
        self._ready.set()
        if not self.hook_ok:
            return

        # 钩子线程的消息循环
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def is_pressed(self, vk):
        if not self.hook_ok:   # 钩子装不上时退化成轮询(会失去拦截效果)
            return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
        with self._lock:
            return vk in self.pressed


def find_viewer_hwnd(timeout=3.0):
    """找本进程里的 MuJoCo viewer 窗口句柄。"""
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.GetWindowThreadProcessId.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
    user32.GetWindowTextW.argtypes = [
        ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int]

    pid = os.getpid()
    found = []
    enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd, _):
        window_pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
        if window_pid.value == pid:
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value.startswith("MuJoCo"):
                    found.append(int(hwnd or 0))
        return True

    cb = enum_proc(callback)
    deadline = time.time() + timeout
    while time.time() < deadline:
        found.clear()
        user32.EnumWindows(cb, 0)
        if found and found[0]:
            return found[0]
        time.sleep(0.05)
    return 0


# ---------------------------------------------------------------------------
# 策略与观测
# ---------------------------------------------------------------------------
class MnnPolicy:
    """MNN 策略网络的简单封装:infer(obs) -> action。"""

    def __init__(self, path):
        self.net = MNN.Interpreter(path)
        self.session = self.net.createSession()
        self.input_tensor = self.net.getSessionInput(self.session)
        self.output_tensor = self.net.getSessionOutput(self.session)

        in_shape = tuple(self.input_tensor.getShape())
        out_shape = tuple(self.output_tensor.getShape())
        if in_shape != (1, NUM_OBS * NUM_HISTORY + 3) or out_shape != (1, NUM_ACTION):
            raise ValueError(f"策略形状不对: 输入 {in_shape}, 输出 {out_shape}")

    def infer(self, obs):
        data = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        host_input = MNN.Tensor(self.input_tensor.getShape(),
                                MNN.Halide_Type_Float, data,
                                MNN.Tensor_DimensionType_Caffe)
        self.input_tensor.copyFrom(host_input)
        self.net.runSession(self.session)

        host_output = MNN.Tensor(self.output_tensor.getShape(),
                                 MNN.Halide_Type_Float,
                                 np.zeros(self.output_tensor.getShape(), dtype=np.float32),
                                 MNN.Tensor_DimensionType_Caffe)
        self.output_tensor.copyToHostTensor(host_output)
        return np.asarray(host_output.getData(), dtype=np.float32).reshape(-1)


def quat_to_matrix(quat):
    """四元数 (w, x, y, z) -> 3x3 旋转矩阵(本体 -> 世界)。"""
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_to_rpy(quat):
    """四元数 -> (roll, pitch, yaw),单位:度。"""
    w, x, y, z = quat
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def build_observation(data, last_action):
    """拼一帧 72 维观测(顺序必须和训练时一致)。"""
    q = data.qpos[QPOS_JOINTS]
    qd = data.qvel[QVEL_JOINTS]
    rot = quat_to_matrix(data.qpos[3:7])
    gravity_body = rot.T @ np.array([0.0, 0.0, -1.0])

    obs = np.concatenate([
        q[ACTIVE_JOINTS] - DEFAULT_Q[ACTIVE_JOINTS],   # 关节角偏差
        qd[ACTIVE_JOINTS],                             # 关节角速度
        last_action,                                   # 上一步动作
        data.qvel[3:6],                                # 角速度(本体坐标)
        gravity_body,                                  # 重力投影
    ]).astype(np.float32)
    return np.clip(obs * OBS_SCALE, -100.0, 100.0)


def main():
    model = load_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    policy = MnnPolicy(POLICY_PATH)

    print(f"模型: {MODEL_PATH} + 动态木箱")
    print(f"策略: {POLICY_PATH}")
    print(f"木箱: {BOX_SIZE:.1f} x {BOX_SIZE:.1f} x {BOX_SIZE:.1f} m,"
          f"质量约 {BOX_DENSITY * BOX_SIZE ** 3:.0f} kg,"
          f"位置 ({BOX_POS[0]:.1f}, {BOX_POS[1]:.1f}, {BOX_POS[2]:.1f})")
    print("控制: W 前进 / S 后退 / A 左移 / D 右移,松开即停,关闭窗口退出")

    viewer = mujoco.viewer.launch_passive(model, data)
    viewer.cam.distance = 4.0
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -12.0

    # 找到 viewer 窗口后启动键盘钩子
    hwnd = find_viewer_hwnd()
    keyboard = Keyboard(hwnd)
    if keyboard.hook_ok and hwnd:
        print("键盘拦截: 已启用(WASD/方向键不会传给 viewer)")
    else:
        print("键盘拦截: 未启用(可能被安全软件拦了),请把焦点留在控制台")

    history = np.zeros((NUM_HISTORY, NUM_OBS), dtype=np.float32)
    last_action = np.zeros(NUM_ACTION, dtype=np.float32)
    first_frame = True
    q_init = data.qpos[QPOS_JOINTS].copy()
    last_keys = (False, False, False, False)

    steps_per_control = int(round(CONTROL_DT / model.opt.timestep))
    wall_start = time.perf_counter()
    sim_time = 0.0
    next_report = 0.0

    try:
        while viewer.is_running():
            # ---------- 1. 读键盘 ----------
            pressed_w = keyboard.is_pressed(VK_W)
            pressed_s = keyboard.is_pressed(VK_S)
            pressed_a = keyboard.is_pressed(VK_A)
            pressed_d = keyboard.is_pressed(VK_D)

            vx = (SPEED_FORWARD if pressed_w else 0.0) - \
                 (SPEED_BACKWARD if pressed_s else 0.0)
            vy = (SPEED_SIDE if pressed_a else 0.0) - \
                 (SPEED_SIDE if pressed_d else 0.0)

            # 航向闭环,避免越走越歪
            yaw_err = math.radians(quat_to_rpy(data.qpos[3:7])[2])
            yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))
            wz = max(-1.0, min(1.0, -HEADING_GAIN * yaw_err))

            command = np.array([vx, vy, wz], dtype=np.float32)
            command_obs = command * COMMAND_OBS_SCALE

            keys = (pressed_w, pressed_s, pressed_a, pressed_d)
            if keys != last_keys:
                print(f"[按键] W={int(pressed_w)} S={int(pressed_s)} "
                      f"A={int(pressed_a)} D={int(pressed_d)}  ->  "
                      f"vx={vx:+.2f} m/s, vy={vy:+.2f} m/s", flush=True)
                last_keys = keys

            # ---------- 2. 观测 ----------
            single = build_observation(data, last_action)
            if first_frame:
                history[:] = single
                first_frame = False
            else:
                history[:-1] = history[1:]
                history[-1] = single

            # ---------- 3. 策略推理 ----------
            action = policy.infer(np.concatenate([history.reshape(-1), command_obs]))
            last_action = np.clip(action, -100.0, 100.0).astype(np.float32)

            # ---------- 4. 动作 -> 目标关节角 ----------
            target_q = DEFAULT_Q.copy()
            target_q[ACTIVE_JOINTS] += last_action * ACTION_SCALE
            if sim_time < TRANSITION_TIME:
                ratio = sim_time / TRANSITION_TIME
                target_q = ratio * target_q + (1.0 - ratio) * q_init

            # ---------- 5. PD 控制 + 物理 ----------
            for _ in range(steps_per_control):
                tau = KP * (target_q - data.qpos[QPOS_JOINTS]) - KD * data.qvel[QVEL_JOINTS]
                data.ctrl[:] = np.clip(tau,
                                       model.actuator_ctrlrange[:, 0],
                                       model.actuator_ctrlrange[:, 1])
                mujoco.mj_step(model, data)

            sim_time += CONTROL_DT

            # 相机跟着机器人走
            viewer.cam.lookat[:] = (data.qpos[0], data.qpos[1], 0.95)
            viewer.sync()

            # 每秒打印一次状态
            if sim_time >= next_report:
                roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
                print(f"t={sim_time:5.1f}s  "
                      f"pos=({data.qpos[0]:6.2f}, {data.qpos[1]:+6.2f}, "
                      f"{data.qpos[2]:5.3f}) m  "
                      f"rpy=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}) deg  "
                      f"cmd=({vx:+.2f}, {vy:+.2f}) m/s", flush=True)
                next_report += 1.0

            # 摔倒了就结束
            if data.qpos[2] < 0.55 and sim_time > 1.0:
                print("机器人摔倒了,提前结束。", flush=True)
                break

            # 按真实时间节流
            lag = wall_start + sim_time - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
    except KeyboardInterrupt:
        print("用户中断。", flush=True)
    finally:
        viewer.close()

    print(f"结束:仿真 {sim_time:.2f} s,位移 "
          f"({data.qpos[0]:.2f}, {data.qpos[1]:+.2f}) m", flush=True)


if __name__ == "__main__":
    main()
