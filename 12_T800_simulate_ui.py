"""12_T800_simulate_ui.py

不引入任何外部 GUI,直接调用 MuJoCo 自带的 Simulate 界面(和官方 C++
simulate 程序是同一个 UI),用界面里默认的电机滑块来控制 T800。

用法:
    python 12_T800_simulate_ui.py

界面说明:
    - 右侧 "Control" 面板:25 个电机各一个滑块,拖动即写 data.ctrl
      单位是 N·m(力矩),范围就是各电机的 ctrlrange,例如髋 ±415、头 ±52
    - 左侧 "Rendering" / "Scene" 面板:显示选项、相机、灯光等
    - 界面顶部/底部有暂停、步进、重置等按钮
    - 关闭窗口或按 Esc 退出,脚本随之结束

注意:
    T800 的电机是力矩电机,滑块给的是"力矩"而不是"目标角度"。
    不拖滑块时力矩为 0,机器人在重力作用下会自己倒下去;
    拖住某个关节的滑块能给它一个持续的力矩,松回到 0 就撤掉力矩。
"""

import os

import mujoco
import mujoco.viewer  # 子模块不会随 import mujoco 自动加载,显式导入

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    print(f"模型: {MODEL_PATH}")
    print(f"MuJoCo {mujoco.__version__}: {model.nbody - 1} 个 body,"
          f"{model.njnt - 1} 个关节,{model.nu} 个电机")
    print("已打开官方 Simulate 界面:拖动右侧 Control 面板的滑块即可给电机施加力矩。")
    print("滑块示例:")

    # 打印几个滑块的名字和范围,方便对照界面
    for act in (0, 1, 4, 17, 24):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act)
        low, high = model.actuator_ctrlrange[act]
        print(f"  {name:<28} [{low:+.0f}, {high:+.0f}] N·m")
    print("  其余滑块同理,共 25 个。")
    print("关闭窗口或按 Esc 退出。", flush=True)

    # launch 会启动官方 GUI 并自己跑物理循环,阻塞到窗口关闭为止
    mujoco.viewer.launch(model, data)

    print("窗口已关闭,程序退出。", flush=True)


if __name__ == "__main__":
    main()
