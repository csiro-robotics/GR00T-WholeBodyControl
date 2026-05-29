"""
Quick hand-tracking visualizer.

Usage:
    python visualize_hand.py              # heatmap grid  (sample data)
    python visualize_hand.py --live       # heatmap grid  (live XRToolkit)
    python visualize_hand.py --3d         # 3-D: XR skeleton + Dex3 FK  (sample data)
    python visualize_hand.py --live --3d  # 3-D: XR skeleton + Dex3 FK  (live XRToolkit)
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import subprocess

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from gear_sonic.utils.hand.dex3_retargeting_solver import Dex3RetargetingSolver
from gear_sonic.utils.hand.dex3_fk import dex3_fk

from gear_sonic.utils.hand.hand_calibration import CALIBRATION

# ──────────────────────────────────────────────────────────────
# OpenXR joints we care about (thumb + index + middle only)
# ──────────────────────────────────────────────────────────────
FINGER_JOINTS = {
    "Thumb":  [2, 3, 4, 5],           # Meta Prox Dist Tip
    "Index":  [6, 7, 8, 9, 10],       # Meta Prox Mid  Dist Tip
    "Middle": [11, 12, 13, 14, 15],   # Meta Prox Mid  Dist Tip
}
FINGER_COLORS = {"Thumb": "#e05c5c", "Index": "#5c8de0", "Middle": "#5cc47a"}

# ──────────────────────────────────────────────────────────────
# 3-D skeleton constants
# ──────────────────────────────────────────────────────────────
FINGER_COLORS_3D = {
    "Thumb":  "#e05c5c",
    "Index":  "#5c8de0",
    "Middle": "#5cc47a",
    "Ring":   "#e0c45c",
    "Pinky":  "#c45ce0",
}

# Each tuple: (joint_a, joint_b, finger_name)
HAND_SKELETON = [
    (0, 1,  "Thumb"),                                                           # Palm → Wrist
    (1, 2,  "Thumb"),  (2, 3,  "Thumb"),  (3, 4,  "Thumb"),  (4, 5,  "Thumb"), # Thumb
    (1, 6,  "Index"),  (6, 7,  "Index"),  (7, 8,  "Index"),  (8, 9,  "Index"),  (9, 10, "Index"),  # Index
    (1, 11, "Middle"), (11, 12, "Middle"), (12, 13, "Middle"), (13, 14, "Middle"), (14, 15, "Middle"),  # Middle
    (1, 16, "Ring"),   (16, 17, "Ring"),   (17, 18, "Ring"),   (18, 19, "Ring"),   (19, 20, "Ring"),   # Ring
    (1, 21, "Pinky"),  (21, 22, "Pinky"),  (22, 23, "Pinky"),  (23, 24, "Pinky"),  (24, 25, "Pinky"),  # Pinky
    # Knuckle bar connecting meta joints
    (2, 6, "Thumb"), (6, 11, "Index"), (11, 16, "Middle"), (16, 21, "Ring"),
]

ALL_JOINT_NAMES = [
    "Palm", "Wrist",
    "Thumb_Meta", "Thumb_Prox", "Thumb_Dist", "Thumb_Tip",
    "Index_Meta",  "Index_Prox",  "Index_Mid",  "Index_Dist",  "Index_Tip",
    "Mid_Meta",    "Mid_Prox",    "Mid_Mid",    "Mid_Dist",    "Mid_Tip",
    "Ring_Meta",   "Ring_Prox",   "Ring_Mid",   "Ring_Dist",   "Ring_Tip",
    "Pinky_Meta",  "Pinky_Prox",  "Pinky_Mid",  "Pinky_Dist",  "Pinky_Tip",
]

COL_NAMES  = ["x", "y", "z", "qx", "qy", "qz", "qw"]
COL_RANGES = [(-0.5, 0.5)] * 3 + [(-1.0, 1.0)] * 4   # pos / quat

# ──────────────────────────────────────────────────────────────
# Solver output layout
# ──────────────────────────────────────────────────────────────
SOLVER_DOF = [
    ("thumb_spread", -60,   60),
    ("thumb_prox",   -35,   60),
    ("thumb_dist",     0,  100),
    ("index_prox",     0,   90),
    ("index_dist",     0,  100),
    ("middle_prox",    0,   90),
    ("middle_dist",    0,  100),
]

LEFT_SOLVER  = Dex3RetargetingSolver("left")
RIGHT_SOLVER = Dex3RetargetingSolver("right")

# ──────────────────────────────────────────────────────────────
# Sample data (26 joints × 7)
# ──────────────────────────────────────────────────────────────
SAMPLE_LEFT = CALIBRATION["left_thumb_open"]   # shape (26, 7)

# ──────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────

def draw_joints_grid(ax, joints26: np.ndarray, title: str):
    """Heatmap grid for thumb + index + middle joints only."""
    cmap = plt.cm.RdYlGn

    # Flatten the joints we want, preserving finger grouping
    rows = []          # (label, joint_index, finger_name)
    for finger, indices in FINGER_JOINTS.items():
        for idx in indices:
            rows.append((f"{idx:2d} {ALL_JOINT_NAMES[idx]}", idx, finger))

    n_rows = len(rows)   # 14
    n_cols = len(COL_NAMES)   # 7

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)

    # Column headers
    for c, name in enumerate(COL_NAMES):
        ax.text(c + 0.5, -0.6, name, ha="center", va="center",
                fontsize=8, fontweight="bold")

    for r, (label, jidx, finger) in enumerate(rows):
        # Finger-colour sidebar
        bar_color = FINGER_COLORS[finger]
        ax.add_patch(patches.Rectangle((-0.25, r), 0.18, 1,
                                      facecolor=bar_color, lw=0))
        ax.text(-0.5, r + 0.5, label, ha="right", va="center",
                fontsize=7, family="monospace")

        for c, (colname, (lo, hi)) in enumerate(zip(COL_NAMES, COL_RANGES)):
            val = joints26[jidx, c]
            v_norm = float(np.clip((val - lo) / (hi - lo), 0.0, 1.0))
            color = cmap(v_norm)
            ax.add_patch(patches.Rectangle((c, r), 1, 1,
                                          facecolor=color, edgecolor="white", lw=0.5))
            brightness = 0.299*color[0] + 0.587*color[1] + 0.114*color[2]
            ax.text(c + 0.5, r + 0.5, f"{val:.3f}",
                    ha="center", va="center", fontsize=5.5,
                    color="black" if brightness > 0.5 else "white",
                    family="monospace")

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def draw_solver_bars(ax, q: np.ndarray, title: str):
    """
    Horizontal bar chart for the 7 solver DOF outputs.
    Each bar fills from the DOF minimum to the current value,
    inside a background track showing the full range.
    """
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlim(-70, 110)
    ax.set_ylim(-0.5, len(SOLVER_DOF) - 0.5)
    ax.invert_yaxis()
    ax.set_xlabel("degrees", fontsize=8)

    dof_colors = [
        FINGER_COLORS["Thumb"],  FINGER_COLORS["Thumb"],  FINGER_COLORS["Thumb"],
        FINGER_COLORS["Index"],  FINGER_COLORS["Index"],
        FINGER_COLORS["Middle"], FINGER_COLORS["Middle"],
    ]

    for i, ((name, lo, hi), val, color) in enumerate(zip(SOLVER_DOF, q, dof_colors)):
        # Grey background track for full range
        ax.barh(i, hi - lo, left=lo, height=0.55,
                color="#e0e0e0", edgecolor="#aaaaaa", lw=0.5)
        # Filled portion
        ax.barh(i, val - lo, left=lo, height=0.55,
                color=color, alpha=0.85, edgecolor="white", lw=0.5)
        # Value marker line
        ax.axvline(val, color="black", lw=0.8, alpha=0.4,
                   ymin=(len(SOLVER_DOF)-1-i)/len(SOLVER_DOF),
                   ymax=(len(SOLVER_DOF)-i)/len(SOLVER_DOF))
        # Labels
        ax.text(-71, i, name, ha="right", va="center", fontsize=8, family="monospace")
        ax.text(val + 1.5, i, f"{val:.1f}°", ha="left", va="center", fontsize=8)

    ax.axvline(0, color="#888888", lw=0.8, ls="--")
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)


def draw_hand_3d(ax, joints26: np.ndarray, title: str):
    """Draw a 3-D hand skeleton from a (26, 7) joint array."""
    pts = joints26[:, :3]   # x, y, z positions  →  shape (26, 3)

    # Joint dots
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               s=20, c="#222222", depthshade=True, zorder=5)

    # Bones, coloured per finger
    for a, b, finger in HAND_SKELETON:
        color = FINGER_COLORS_3D[finger]
        ax.plot(
            [pts[a, 0], pts[b, 0]],
            [pts[a, 1], pts[b, 1]],
            [pts[a, 2], pts[b, 2]],
            color=color, lw=2.2, alpha=0.85,
        )

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("X", fontsize=7)
    ax.set_ylabel("Y", fontsize=7)
    ax.set_zlabel("Z", fontsize=7)
    ax.tick_params(labelsize=6)


def draw_dex3_3d(ax, q: np.ndarray, title: str, side: str = "left"):
    """Draw the Dex3 hand FK result as a 3-D skeleton."""
    pts = dex3_fk(q, side)

    # Finger chains: (list of point-name keys, colour)
    # Dex3 has 3 fingers: thumb (3 DOF), index (2 DOF), middle (2 DOF)
    chains = [
        (["t_cmc", "t_meta", "t_prox", "t_tip"], FINGER_COLORS_3D["Thumb"]),
        (["i_mcp", "i_pip",  "i_tip"],            FINGER_COLORS_3D["Index"]),
        (["m_mcp", "m_pip",  "m_tip"],            FINGER_COLORS_3D["Middle"]),
    ]

    # Palm connections: wrist to each MCP
    for key in ("t_cmc", "i_mcp", "m_mcp"):
        p0, p1 = pts["wrist"], pts[key]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                color="#aaaaaa", lw=1.2, alpha=0.5)

    # Knuckle bar between index and middle
    p0, p1 = pts["i_mcp"], pts["m_mcp"]
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
            color="#aaaaaa", lw=1.2, alpha=0.5)

    # Finger bones
    for keys, color in chains:
        positions = [pts[k] for k in keys]
        ax.plot([p[0] for p in positions],
                [p[1] for p in positions],
                [p[2] for p in positions],
                color=color, lw=2.5, alpha=0.9)

    # Joint dots
    all_pts = np.array(list(pts.values()))
    ax.scatter(all_pts[:, 0], all_pts[:, 1], all_pts[:, 2],
               s=22, c="#222222", depthshade=True, zorder=5)

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("X", fontsize=7)
    ax.set_ylabel("Y", fontsize=7)
    ax.set_zlabel("Z", fontsize=7)
    ax.tick_params(labelsize=6)


# ──────────────────────────────────────────────────────────────
# Public entry points
# ──────────────────────────────────────────────────────────────

def visualize_static(left: np.ndarray):
    q = LEFT_SOLVER(left[1:])   # drop palm joint

    fig = plt.figure(figsize=(13, 8))
    ax_joints = fig.add_axes([0.18, 0.06, 0.52, 0.88])  # left: joints grid
    ax_solver  = fig.add_axes([0.75, 0.10, 0.22, 0.80])  # right: solver bars

    draw_joints_grid(ax_joints, left, "Hand joints  (thumb · index · middle)")
    draw_solver_bars(ax_solver, q,    "Dex3 solver output")

    plt.show()


def visualize_live():
    """Poll XRToolkit directly and redraw in real time."""
    try:
        import xrobotoolkit_sdk as xrt
    except ImportError:
        print("ERROR: xrobotoolkit_sdk not available.")
        return

    subprocess.Popen(["bash", "/opt/apps/roboticsservice/runService.sh"])
    xrt.init()

    plt.ion()
    fig = plt.figure(figsize=(26, 8))

    ax_lj = fig.add_axes([0.09, 0.06, 0.26, 0.88])
    ax_ls = fig.add_axes([0.37, 0.10, 0.10, 0.80])
    ax_rj = fig.add_axes([0.55, 0.06, 0.26, 0.88])
    ax_rs = fig.add_axes([0.83, 0.10, 0.10, 0.80])

    left  = SAMPLE_LEFT
    right = SAMPLE_LEFT

    print("Reading from XRToolkit… (close window to quit)")

    while plt.fignum_exists(fig.number):
        try:
            print("Polling XRToolkit…", end="\r")
            if xrt.get_left_hand_is_active() == 1:
                raw = xrt.get_left_hand_tracking_state()
                if raw is not None:
                    left = np.array(raw, dtype=np.float32)

            if xrt.get_right_hand_is_active() == 1:
                raw = xrt.get_right_hand_tracking_state()
                if raw is not None:
                    right = np.array(raw, dtype=np.float32)
        except Exception as e:
            print(f"XRT read error: {e}")

        q_l = LEFT_SOLVER(left[1:])
        q_r = RIGHT_SOLVER(right[1:])

        for ax in (ax_lj, ax_ls, ax_rj, ax_rs):
            ax.cla()

        draw_joints_grid(ax_lj, left,  "Left  — joints")
        draw_solver_bars(ax_ls, q_l,   "Left  — Dex3")
        draw_joints_grid(ax_rj, right, "Right — joints")
        draw_solver_bars(ax_rs, q_r,   "Right — Dex3")

        fig.canvas.draw_idle()
        plt.pause(0.05)


def visualize_static_3d(left: np.ndarray):
    """3-D view: XR tracking skeleton  +  Dex3 FK  (sample data)."""
    q_l = LEFT_SOLVER(left[1:])

    fig = plt.figure(figsize=(14, 7))
    ax_xr = fig.add_subplot(121, projection="3d")
    ax_d3 = fig.add_subplot(122, projection="3d")

    draw_hand_3d(ax_xr, left, "Left — XR tracking")
    draw_dex3_3d(ax_d3, q_l,  "Left — Dex3 FK", "left")

    plt.tight_layout()
    plt.show()


def visualize_live_3d():
    """Live 3-D view: XR tracking skeleton  +  Dex3 FK for both hands."""
    try:
        import xrobotoolkit_sdk as xrt
    except ImportError:
        print("ERROR: xrobotoolkit_sdk not available.")
        return

    subprocess.Popen(["bash", "/opt/apps/roboticsservice/runService.sh"])
    xrt.init()

    plt.ion()
    fig = plt.figure(figsize=(22, 6))
    ax_xrl = fig.add_subplot(141, projection="3d")
    ax_d3l = fig.add_subplot(142, projection="3d")
    ax_xrr = fig.add_subplot(143, projection="3d")
    ax_d3r = fig.add_subplot(144, projection="3d")

    left  = SAMPLE_LEFT
    right = SAMPLE_LEFT

    print("Reading from XRToolkit (3D mode)… close window to quit")

    while plt.fignum_exists(fig.number):
        try:
            if xrt.get_left_hand_is_active() == 1:
                raw = xrt.get_left_hand_tracking_state()
                if raw is not None:
                    left = np.array(raw, dtype=np.float32)
            if xrt.get_right_hand_is_active() == 1:
                raw = xrt.get_right_hand_tracking_state()
                if raw is not None:
                    right = np.array(raw, dtype=np.float32)
        except Exception as e:
            print(f"XRT read error: {e}")

        q_l = LEFT_SOLVER(left[1:])
        q_r = RIGHT_SOLVER(right[1:])

        # Preserve view angles across redraws
        azim = [ax.azim for ax in (ax_xrl, ax_d3l, ax_xrr, ax_d3r)]
        elev = [ax.elev for ax in (ax_xrl, ax_d3l, ax_xrr, ax_d3r)]

        for ax in (ax_xrl, ax_d3l, ax_xrr, ax_d3r):
            ax.cla()

        draw_hand_3d(ax_xrl, left,  "Left  — XR tracking")
        draw_dex3_3d(ax_d3l, q_l,   "Left  — Dex3 FK",    "left")
        draw_hand_3d(ax_xrr, right, "Right — XR tracking")
        draw_dex3_3d(ax_d3r, q_r,   "Right — Dex3 FK",    "right")

        for ax, az, el in zip((ax_xrl, ax_d3l, ax_xrr, ax_d3r), azim, elev):
            ax.view_init(elev=el, azim=az)

        fig.canvas.draw_idle()
        plt.pause(0.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true",
                        help="Read live data from XRToolkit")
    parser.add_argument("--3d", dest="three_d", action="store_true",
                        help="Show interactive 3-D skeleton instead of heatmap grid")
    args = parser.parse_args()

    if args.live and args.three_d:
        visualize_live_3d()
    elif args.live:
        visualize_live()
    elif args.three_d:
        visualize_static_3d(SAMPLE_LEFT)
    else:
        visualize_static(SAMPLE_LEFT)
