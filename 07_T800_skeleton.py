"""07_T800_skeleton.py

用 matplotlib 画 T800 的骨架结构图:把每个 body 的世界坐标连成骨架。

用法:
    python 07_T800_skeleton.py                 # 弹窗显示
    python 07_T800_skeleton.py --save          # 保存为 07_T800_skeleton.png(不弹窗)
    python 07_T800_skeleton.py --save out.png  # 保存到指定文件
    python 07_T800_skeleton.py --elev 20 --azim -70   # 调整 3D 视角
    python 07_T800_skeleton.py --labels all           # 标注全部 30 个连杆

说明:
    - 数据来自 06 号脚本的同一套世界坐标:加载 t800.xml -> mj_forward -> data.xpos
    - 左图是 3D 骨架,右图是从正前方看的 2D 投影(横轴 Y,纵轴 Z),方便看左右对称
    - 中文显示:优先用微软雅黑,找不到再试黑体;并关闭 unicode_minus,
      否则负号 "-" 会显示成方块
"""

import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")
DEFAULT_SAVE = "07_T800_skeleton.png"

# 各部位配色:左腿蓝、右腿红、躯干绿、左臂紫、右臂橙、头灰
LIMB_COLORS = {
    "left_leg": "#1f77b4",
    "right_leg": "#d62728",
    "torso": "#2ca02c",
    "left_arm": "#9467bd",
    "right_arm": "#ff7f0e",
    "head": "#7f7f7f",
}
LIMB_LABELS = {
    "left_leg": "左腿",
    "right_leg": "右腿",
    "torso": "躯干",
    "left_arm": "左臂",
    "right_arm": "右臂",
    "head": "头部",
}

# 3D 图上默认只标四肢末端和头顶,这些点分散,不会糊在一起;
# 想标全部用 --labels all
KEY_LABELS = {
    "LINK_FOOT_L", "LINK_FOOT_R",
    "LINK_WRIST_END_L", "LINK_WRIST_END_R",
    "LINK_HEAD_YAW",
}


def setup_chinese_font():
    """设置中文字体,避免图表里的中文变成方块。"""
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]
    installed = {f.name for f in font_manager.fontManager.ttflist}

    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    else:
        # 字体列表里没有时,直接按文件注册 Windows 自带字体
        for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
            if os.path.exists(path):
                font_manager.fontManager.addfont(path)
                name = font_manager.FontProperties(fname=path).get_name()
                plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
                break

    # 负号用 ASCII 的 '-' 显示,否则某些中文字体缺 U+2212 会显示成方块
    plt.rcParams["axes.unicode_minus"] = False


def limb_of(name):
    """根据 body 名判断属于哪个部位。"""
    if "HIP" in name or "KNEE" in name or "ANKLE" in name or "FOOT" in name:
        return "left_leg" if name.endswith("_L") else "right_leg"
    if "SHOULDER" in name or "ELBOW" in name or "WRIST" in name:
        return "left_arm" if name.endswith("_L") else "right_arm"
    if "HEAD" in name:
        return "head"
    return "torso"


def load_skeleton():
    """加载模型并返回 (名字列表, 世界坐标, 父节点索引)。"""
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # 算出 data.xpos

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
             or f"body_{i}" for i in range(model.nbody)]
    positions = np.array(data.xpos, dtype=float)
    parents = np.array(model.body_parentid, dtype=int)
    return model, names, positions, parents


def draw_3d(ax, names, positions, parents, label_mode):
    """画 3D 骨架:父节点 -> 子节点逐段连线。"""
    for bid in range(1, len(names)):
        parent = parents[bid]
        if parent == 0:  # world -> LINK_BASE 不算一段连杆
            continue
        p0, p1 = positions[parent], positions[bid]
        color = LIMB_COLORS[limb_of(names[bid])]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                color=color, linewidth=3.5, solid_capstyle="round")

    # 关节(节点)用散点画出来
    for bid in range(1, len(names)):
        color = LIMB_COLORS[limb_of(names[bid])]
        ax.scatter(*positions[bid], s=35, color=color, edgecolor="white",
                   linewidth=0.6, depthshade=False)

    # 浮动基座单独用星号标出来
    ax.scatter(*positions[1], s=160, marker="*", color="black", depthshade=False,
               label="LINK_BASE(浮动基座)")

    if label_mode != "none":
        for bid in range(1, len(names)):
            if label_mode == "key" and names[bid] not in KEY_LABELS:
                continue
            label = names[bid].replace("LINK_", "")
            p = positions[bid]
            ax.text(p[0], p[1], p[2] + 0.02, label, fontsize=8, color="0.15",
                    ha="left", va="bottom")

    ax.set_xlabel("X 前后 [m]", labelpad=-2)
    ax.set_ylabel("Y 左右 [m]", labelpad=8)
    ax.set_zlabel("Z 高度 [m]", labelpad=-2)
    ax.tick_params(labelsize=7)
    # 机器人只有 0.5 m 宽,默认刻度会挤成 "-0.20-0.15-0.10...",手动控制间隔
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.zaxis.set_major_locator(MultipleLocator(0.4))
    ax.set_title("3D 斜视图", fontsize=11)

    # 按真实长宽高设置坐标范围和 box 比例,别硬塞成立方体,
    # 否则 1.56 m 高、0.5 m 宽的机器人会被压成一根细线
    mins = positions[1:].min(axis=0)
    maxs = positions[1:].max(axis=0)
    pad = (maxs - mins).max() * 0.12
    x_range = (maxs[0] - mins[0]) + 2 * pad
    y_range = (maxs[1] - mins[1]) + 2 * pad
    z_range = maxs[2] + pad
    longest = max(x_range, y_range, z_range)

    ax.set_xlim(mins[0] - pad, maxs[0] + pad)
    ax.set_ylim(mins[1] - pad, maxs[1] + pad)
    ax.set_zlim(0, z_range)
    ax.set_box_aspect((x_range / longest, y_range / longest, z_range / longest),
                      zoom=1.30)

    # 地面参考面(z = 0)
    gx = np.linspace(mins[0] - pad, maxs[0] + pad, 2)
    gy = np.linspace(mins[1] - pad, maxs[1] + pad, 2)
    gx, gy = np.meshgrid(gx, gy)
    ax.plot_surface(gx, gy, np.zeros_like(gx), alpha=0.12, color="0.5",
                    linewidth=0, shade=False)


def draw_front(ax, names, positions, parents):
    """画正视图(Y-Z 平面),检验左右对称。"""
    for bid in range(1, len(names)):
        parent = parents[bid]
        if parent == 0:
            continue
        p0, p1 = positions[parent], positions[bid]
        color = LIMB_COLORS[limb_of(names[bid])]
        ax.plot([p0[1], p1[1]], [p0[2], p1[2]], color=color, linewidth=3,
                solid_capstyle="round")

    ax.scatter(positions[1:, 1], positions[1:, 2], s=25, color="white",
               edgecolor="0.3", zorder=3)
    ax.scatter(positions[1, 1], positions[1, 2], s=120, marker="*",
               color="black", zorder=4, label="LINK_BASE")

    ax.axhline(0, color="0.5", linewidth=1, linestyle="--")
    ax.text(0.02, 0.02, "地面 z = 0", transform=ax.transAxes, fontsize=8, color="0.4")
    ax.set_xlabel("Y 左右 [m]")
    ax.set_ylabel("Z 高度 [m]")
    ax.set_title("正视图(Y-Z 平面)", fontsize=12)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)


def main():
    parser = argparse.ArgumentParser(description="绘制 T800 骨架结构图")
    parser.add_argument("--save", nargs="?", const=DEFAULT_SAVE, default=None,
                        help=f"保存图片(默认 {DEFAULT_SAVE}),不弹窗")
    parser.add_argument("--labels", choices=["key", "all", "none"], default="key",
                        help="3D 图标注:key=只标关键连杆(默认), all=全部标注, none=不标")
    parser.add_argument("--elev", type=float, default=18.0, help="3D 仰角")
    parser.add_argument("--azim", type=float, default=-60.0, help="3D 方位角")
    args = parser.parse_args()

    setup_chinese_font()

    model, names, positions, parents = load_skeleton()

    fig = plt.figure(figsize=(11.5, 7.6))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.02)
    ax3d = fig.add_subplot(grid[0, 0], projection="3d")
    ax2d = fig.add_subplot(grid[0, 1])

    draw_3d(ax3d, names, positions, parents, label_mode=args.labels)
    draw_front(ax2d, names, positions, parents)

    ax3d.view_init(elev=args.elev, azim=args.azim)

    # 图例:每个部位一条线
    handles = [Line2D([0], [0], color=c, linewidth=3, label=LIMB_LABELS[k])
               for k, c in LIMB_COLORS.items()]
    handles.append(Line2D([0], [0], marker="*", color="black", linestyle="None",
                          markersize=12, label="LINK_BASE(浮动基座)"))
    ax3d.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.85)

    fig.suptitle("T800 人形机器人骨架结构(初始站姿,关节角全 0)", fontsize=15)
    # 统计信息放右上角,避免和 3D 图的轴标签重叠
    fig.text(0.98, 0.93,
             f"共 {model.nbody - 1} 个连杆、{model.njnt - 1} 个驱动关节,"
             f"站姿总高 {positions[:, 2].max():.2f} m",
             ha="right", fontsize=9, color="0.35")

    # 3D 轴和 tight_layout 不兼容(会报警告),这里手动留边距
    fig.subplots_adjust(left=0.03, right=0.98, top=0.88, bottom=0.10, wspace=0.02)

    if args.save:
        out = os.path.abspath(args.save)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"已保存图片: {out}")
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
