"""11_T800_clamp_test.py

钳制(限幅)实验:给电机输入超过上限的控制值(如 1000 N·m),
打印"输入值"和"真正生效的值",验证钳制有没有起作用。

用法:
    python 11_T800_clamp_test.py

实验分四组:
    A. 不手动钳制,直接把 1000 写进 data.ctrl -> 看 MuJoCo 引擎自己怎么处理
    B. 按 03 号脚本的做法,先用 np.clip 钳制到 ctrlrange,再写入 -> 看结果
    C. 输入 -1000,验证下限钳制
    D. 反证:把 ctrlrange 限制关掉(ctrllimited=0)后 1000 是否原样通过

要用到两个量:
    data.ctrl          我们写进去的控制量(MuJoCo 不会改它)
    data.actuator_force 引擎实际施加的执行器力(gear=1,数值上就是生效的控制量)
"""

import os

import mujoco
import numpy as np

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")

# 挑 4 个不同力矩档位的电机做展示,够看出规律
SHOW = [0, 1, 4, 17]          # 髋 pitch(415) / 髋 roll(370) / 踝 pitch(160) / 肘 yaw(52)
REQUEST = 1000.0              # 故意超过所有上限的输入


def display_width(text):
    """按显示宽度算(中文算 2 个字符宽),用于对齐表格。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def pad(text, width):
    return text + " " * max(0, width - display_width(text))


def motor_name(model, act):
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act)


def run_case(model, data, requested):
    """把 requested 原样写进 ctrl,算一次前向,返回 (写入后的 ctrl, 实际力)。"""
    mujoco.mj_resetData(model, data)
    data.ctrl[:] = requested
    mujoco.mj_forward(model, data)
    return data.ctrl.copy(), data.actuator_force.copy()


def clamp_to_range(model, requested):
    """和 03_T800_viewer.py 里 pd_stand_control 完全相同的钳制。"""
    low = model.actuator_ctrlrange[:, 0]
    high = model.actuator_ctrlrange[:, 1]
    return np.clip(requested, low, high)


def print_block(title, rows, header_cols):
    """按内容动态算列宽,保证中文标签也能对齐。"""
    header = ("电机",) + tuple(header_cols)
    rows = list(rows)
    widths = [max(display_width(row[i]) for row in (header,) + tuple(rows)) + 2
              for i in range(4)]

    print(title)
    print("".join(pad(h, w) for h, w in zip(header, widths)).rstrip())
    for row in rows:
        print("".join(pad(c, w) for c, w in zip(row, widths)).rstrip())
    print()


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    limits = model.actuator_ctrlrange[:, 1]
    print(f"模型: {MODEL_PATH}")
    print(f"电机数 {model.nu},ctrlrange 上限: "
          f"{', '.join(f'{v:.0f}' for v in np.unique(limits))} N·m")
    print(f"本次实验输入: 全部 {REQUEST:+.0f} N·m(远超所有上限)")
    print()

    request = np.full(model.nu, REQUEST)

    # ---------- A. 不钳制,直接写 1000 ----------
    ctrl_a, force_a = run_case(model, data, request)
    rows = []
    for idx in SHOW:
        rows.append((
            f"[{idx}] {motor_name(model, idx)}",
            f"limit ±{limits[idx]:.0f}",
            f"ctrl = {ctrl_a[idx]:+.1f}",
            f"force = {force_a[idx]:+.1f}",
        ))
    print_block("A. 不钳制,直接写入 1000(观察 MuJoCo 自己怎么截断):",
                rows, ("ctrlrange", "写入的 ctrl", "引擎实际施加"))
    print(f"   data.ctrl 是否还等于 1000: {np.allclose(ctrl_a, REQUEST)}")
    print(f"   实际力是否全部 <= 上限: "
          f"{np.all(np.abs(force_a) <= limits + 1e-9)}")
    print()

    # ---------- B. 先 np.clip 再写 ----------
    clipped = clamp_to_range(model, request)
    ctrl_b, force_b = run_case(model, data, clipped)
    rows = []
    for idx in SHOW:
        rows.append((
            f"[{idx}] {motor_name(model, idx)}",
            f"输入 {request[idx]:+.1f}",
            f"clip 后 {clipped[idx]:+.1f}",
            f"force = {force_b[idx]:+.1f}",
        ))
    print_block("B. 按 03 号脚本的做法,先 np.clip 再写入:",
                rows, ("钳制", "写入的 ctrl", "引擎实际施加"))
    print(f"   钳制后是否全部 <= 上限: "
          f"{np.all(np.abs(ctrl_b) <= limits + 1e-9)}")
    print()

    # ---------- C. 负方向 ----------
    neg = np.full(model.nu, -REQUEST)
    neg_clipped = clamp_to_range(model, neg)
    _, force_c = run_case(model, data, neg_clipped)
    print(f"C. 输入 -1000 并钳制: 写入 -415/-370/... ,"
          f"实际力 = {force_c[0]:+.1f}(髋 pitch),"
          f"{force_c[17]:+.1f}(肘 yaw)")
    print()

    # ---------- D. 反证:关掉 ctrllimited ----------
    saved = model.actuator_ctrllimited.copy()
    model.actuator_ctrllimited[:] = 0
    _, force_d = run_case(model, data, request)
    model.actuator_ctrllimited[:] = saved
    print(f"D. 反证:关掉 ctrllimited 后再输入 1000 -> "
          f"实际力 = {force_d[0]:+.1f}(不再被截断)")
    print()


if __name__ == "__main__":
    main()
