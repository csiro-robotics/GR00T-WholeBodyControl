"""
Visualization test for SMPLService frames using PyVista.

Run with:
    python gear_sonic/utils/slime/test_smpl_visualize.py

Requires:
    pip install pyvista python-osc scipy
"""

import json
import subprocess

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation as R

from smpl_service import (
    NUM_SMPL_JOINTS,
    SMPL_PARENTS,
    SMPLService,
    forward_kinematics,
)

try:
    import xrobotoolkit_sdk as xrt
except ImportError:
    xrt = None

USE_SMPL = True

# ── Joint names for labels ────────────────────────────────────────────────────
SMPL_JOINT_NAMES = [
    "Hips", "LeftUpperLeg", "RightUpperLeg", "Spine",
    "LeftLowerLeg", "RightLowerLeg", "Chest", "LeftFoot",
    "RightFoot", "UpperChest", "LeftToes", "RightToes",
    "Neck", "LeftShoulder", "RightShoulder", "Head",
    "LeftUpperArm", "RightUpperArm", "LeftLowerArm", "RightLowerArm",
    "LeftHand", "RightHand", "LeftWrist", "RightWrist",
]


def build_skeleton_mesh(positions: np.ndarray) -> pv.PolyData:
    """Build a PyVista PolyData of lines connecting parent→child joints."""
    lines = []
    for child, parent in enumerate(SMPL_PARENTS):
        if parent == -1:
            continue
        lines += [2, parent, child]          # cell: [npts, i, j]

    mesh = pv.PolyData()
    mesh.points = positions.astype(np.float32)
    mesh.lines = np.array(lines, dtype=int)
    return mesh


def visualize_frame(frame: np.ndarray, title: str = "SMPL Skeleton") -> None:
    """
    Visualise a single SMPL frame.

    Parameters
    ----------
    frame : np.ndarray, shape (24, 7)
        Each row is [x, y, z, qx, qy, qz, qw].
    title : str
        Window title.
    """
    assert frame.shape == (NUM_SMPL_JOINTS, 7), \
        f"Expected shape ({NUM_SMPL_JOINTS}, 7), got {frame.shape}"

    positions = frame[:, :3].astype(np.float32)

    plotter = pv.Plotter(title=title)
    plotter.set_background("white")

    # ── Skeleton lines ────────────────────────────────────────────────────────
    skeleton_mesh = build_skeleton_mesh(positions)
    plotter.add_mesh(
        skeleton_mesh,
        color="steelblue",
        line_width=4,
        label="Bones",
    )

    # ── Joint spheres ─────────────────────────────────────────────────────────
    joint_cloud = pv.PolyData(positions)
    plotter.add_mesh(
        joint_cloud,
        render_points_as_spheres=True,
        point_size=14,
        color="tomato",
        label="Joints",
    )

    # ── Joint labels ──────────────────────────────────────────────────────────
    label_names = SMPL_JOINT_NAMES[:NUM_SMPL_JOINTS]
    plotter.add_point_labels(
        positions,
        label_names,
        font_size=10,
        point_color="tomato",
        point_size=0,
        render_points_as_spheres=False,
        always_visible=True,
        shape_opacity=0.5,
    )

    # ── Rotation axes ─────────────────────────────────────────────────────────
    quats = frame[:, 3:]  # (N, 4) qx, qy, qz, qw
    rots = R.from_quat(quats)
    rot_mats = rots.as_matrix()  # (N, 3, 3)
    axis_scale = 0.05
    plotter.add_arrows(positions, rot_mats[:, :, 0] * axis_scale, color="red", label="X")
    plotter.add_arrows(positions, rot_mats[:, :, 1] * axis_scale, color="lime", label="Y")
    plotter.add_arrows(positions, rot_mats[:, :, 2] * axis_scale, color="dodgerblue", label="Z")

    # ── Rotation direction arrow (axis-angle vector) ──────────────────────────
    rotvecs = rots.as_rotvec()  # (N, 3)  direction=axis, magnitude=angle(rad)
    rotvec_norms = np.linalg.norm(rotvecs, axis=1, keepdims=True)
    rotvec_dirs = np.where(rotvec_norms > 1e-6, rotvecs / rotvec_norms, rot_mats[:, :, 2])
    plotter.add_arrows(positions, rotvec_dirs * axis_scale * 1.8, color="orange", label="RotAxis")

    plotter.add_legend()
    plotter.add_axes()
    plotter.show_grid()
    plotter.show()


# ── Stand-alone demo ──────────────────────────────────────────────────────────

def make_dummy_frame() -> np.ndarray:
    """Return a T-pose frame built purely from the joint offsets (no live data)."""
    from smpl_service import SMPL_JOINT_LOCAL_OFFSETS
    from scipy.spatial.transform import Rotation

    root_pos = np.zeros(3, dtype=np.float64)
    identity_quats = [
        Rotation.identity().as_quat() for _ in range(NUM_SMPL_JOINTS)
    ]
    world_pos = forward_kinematics(root_pos, identity_quats)

    frame = np.zeros((NUM_SMPL_JOINTS, 7), dtype=np.float32)
    frame[:, :3] = world_pos
    frame[:, 3:6] = 0.0   # qx, qy, qz = 0
    frame[:, 6] = 1.0     # qw = 1 (identity)
    return frame


def test_visualize_dummy_frame():
    """Smoke-test: build a T-pose frame and open the visualiser."""
    frame = make_dummy_frame()
    assert frame.shape == (NUM_SMPL_JOINTS, 7)
    visualize_frame(frame, title="SMPL T-Pose (dummy data)")


def test_visualize_live_frame(host: str = "0.0.0.0", port: int = 39539, timeout: float = 10.0):
    """
    Wait for one live frame from a running VMC source, then visualise it.

    Parameters
    ----------
    host : str
        Host to bind the OSC server on.
    port : int
        UDP port that the VMC sender is targeting.
    timeout : float
        Seconds to wait for the first valid frame.
    """
    import time

    received = []

    def on_frame(frame: np.ndarray):
        if not received:
            received.append(frame.copy())

    service = SMPLService(on_frame=on_frame, with_hand_vr=True)
    service.start()

    deadline = time.time() + timeout
    while time.time() < deadline and not received:
        time.sleep(0.05)

    service.stop()

    if not received:
        raise TimeoutError(f"No VMC frame received within {timeout}s on {host}:{port}")

    visualize_frame(received[0], title="SMPL Skeleton (live frame)")


def stream_frames(host: str = "0.0.0.0", port: int = 39539, max_frames: int = None):
    """
    Stream and visualize live SMPL frames continuously.

    Parameters
    ----------
    host : str
        Host to bind the OSC server on.
    port : int
        UDP port that the VMC sender is targeting.
    max_frames : int, optional
        Maximum frames to display. If None, streams indefinitely.
    """
    
    plotter = pv.Plotter(title="SMPL Skeleton Stream")
    plotter.set_background("white")
    frame_count = [0]
    save_count = 0
    last_frame = [None]
    actors = {"skeleton": None, "joints": None, "axes_x": None, "axes_y": None, "axes_z": None, "axes_rot": None}
    last_update = [time.time()]

    def on_frame(frame: np.ndarray):
        last_frame[0] = frame.copy()
        out_path = f"xrt_body_joints_smpl.json"
        with open(out_path, "w") as f:
            json.dump(last_frame[0].tolist(), f)

    if xrt is None:
        raise ImportError(
            "XRoboToolkit SDK not available. Install xrobotoolkit_sdk to run the manager."
        )

    service = SMPLService(on_frame=on_frame, with_hand_vr=True)
    if USE_SMPL:
        service.start()
    else:    
        subprocess.Popen(["bash", "/opt/apps/roboticsservice/runService.sh"])
        xrt.init()
        print("Waiting for body tracking data...")
        while not xrt.is_body_data_available():
            print("waiting for body data...")
            time.sleep(1)

    def update_plot():
        if last_frame[0] is not None and time.time() - last_update[0] >= 1.0:
            if max_frames and frame_count[0] >= max_frames:
                return False
            
            positions = last_frame[0][:, :3].astype(np.float32)
            
            # Remove old actors
            for actor in [actors["skeleton"], actors["joints"], actors["axes_x"], actors["axes_y"], actors["axes_z"], actors["axes_rot"]]:
                if actor is not None:
                    plotter.remove_actor(actor)
            
            # Add skeleton
            skeleton_mesh = build_skeleton_mesh(positions)
            actors["skeleton"] = plotter.add_mesh(
                skeleton_mesh, color="steelblue", line_width=4, label="Bones"
            )
            
            # Add joints
            joint_cloud = pv.PolyData(positions)
            actors["joints"] = plotter.add_mesh(
                joint_cloud,
                render_points_as_spheres=True,
                point_size=14,
                color="tomato",
                label="Joints",
            )

            # Add rotation axes
            quats = last_frame[0][:, 3:]  # (N, 4) qx, qy, qz, qw
            rots = R.from_quat(quats)
            rot_mats = rots.as_matrix()  # (N, 3, 3)
            axis_scale = 0.05
            actors["axes_x"] = plotter.add_arrows(positions, rot_mats[:, :, 0] * axis_scale, color="red")
            actors["axes_y"] = plotter.add_arrows(positions, rot_mats[:, :, 1] * axis_scale, color="lime")
            actors["axes_z"] = plotter.add_arrows(positions, rot_mats[:, :, 2] * axis_scale, color="dodgerblue")

            # Rotation direction arrow (axis-angle vector)
            rotvecs = rots.as_rotvec()  # direction=axis, magnitude=angle
            rotvec_norms = np.linalg.norm(rotvecs, axis=1, keepdims=True)
            rotvec_dirs = np.where(rotvec_norms > 1e-6, rotvecs / rotvec_norms, rot_mats[:, :, 2])
            actors["axes_rot"] = plotter.add_arrows(positions, rotvec_dirs * axis_scale * 1.8, color="orange")

            frame_count[0] += 1
            last_update[0] = time.time()
        
        return True

    plotter.show(interactive=False, auto_close=False)

    try:
        while True:
            a_pressed = bool(xrt.get_A_button())
            if not USE_SMPL:
                last_frame[0] = np.array(xrt.get_body_joints_pose(), dtype=np.float32)
                if a_pressed:
                    out_path = f"xrt_body_joints_{save_count:04d}.json"
                    with open(out_path, "w") as f:
                        json.dump(last_frame[0].tolist(), f)
                    print(f"Saved body joint poses to {out_path}")
                    save_count += 1
            update_plot()
            plotter.update()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if USE_SMPL:
            service.stop()


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1 and sys.argv[1] == "--live":
        port = int(sys.argv[2]) if len(sys.argv) > 2 else 39539
        print(f"Waiting for live VMC data on port {port}…")
        stream_frames(port=port)
    elif len(sys.argv) > 1 and sys.argv[1] == "--load":
        if len(sys.argv) < 3:
            print("Usage: test_smpl_visualize.py --load <file1.json> [file2.json ...]")
            sys.exit(1)
        files = sys.argv[2:]
        for path in files:
            with open(path) as f:
                frame = np.array(json.load(f), dtype=np.float32)
            print(f"Loaded {path}  shape={frame.shape}")
            visualize_frame(frame, title=f"SMPL Skeleton – {path}")
    else:
        print("Rendering T-pose dummy frame…")
        test_visualize_dummy_frame()
