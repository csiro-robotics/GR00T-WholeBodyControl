import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from smpl_service import (
    NUM_SMPL_JOINTS,
    SMPL_PARENTS,
    SMPLService,
    forward_kinematics,
)


# ------------------------
# Skeleton setup
# ------------------------
service = SMPLService(with_hand_vr=True)
service.start()

iso_view_on = False
top_view_on = True
front_view_on = True
left_view_on = True


# ------------------------
# Matplotlib setup
# ------------------------
plt.ion()
fig = plt.figure(figsize=(14, 14))

axis: list = [None, None, None, None]
if iso_view_on and not (top_view_on or front_view_on or left_view_on):
    axis[0] = fig.add_subplot(1, 1, 1, projection="3d")
elif iso_view_on:
    axis[0] = fig.add_subplot(2, 2, 1, projection="3d")
if top_view_on and not (iso_view_on or front_view_on or left_view_on):
    axis[1] = fig.add_subplot(1, 1, 1, projection="3d")
elif top_view_on:
    axis[1] = fig.add_subplot(2, 2, 2, projection="3d")
if front_view_on and not (iso_view_on or top_view_on or left_view_on):
    axis[2] = fig.add_subplot(1, 1, 1, projection="3d")
elif front_view_on:
    axis[2] = fig.add_subplot(2, 2, 3, projection="3d")
if left_view_on and not (iso_view_on or top_view_on or front_view_on):
    axis[3] = fig.add_subplot(1, 1, 1, projection="3d")
elif left_view_on:
    axis[3] = fig.add_subplot(2, 2, 4, projection="3d")



def style_3d_axes(ax, title, elev, azim):
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_zlim(-2, 2)

    ax.set_title(title)

    # Axis labels with RGB coloring
    ax.set_xlabel("X", color="red")
    ax.set_ylabel("Y", color="green")
    ax.set_zlabel("Z", color="blue")

    ax.xaxis.label.set_color("red")
    ax.yaxis.label.set_color("green")
    ax.zaxis.label.set_color("blue")

    ax.view_init(elev=elev, azim=azim)


# ------------------------
# Main loop
# ------------------------
while True:
    skeleton = service.skeleton

    points = []
    rotations = []
    joint_labels = []

    # Track all joints
    for name in skeleton.joints.keys():
        # if not name.startswith("Quest_"):
        #     continue
        joint = skeleton.joints.get(name)
        if joint is None or joint.pos is None:
            continue
        points.append(joint.pos)
        rotations.append(joint.rot)  # Assuming joint has rot attribute
        joint_labels.append(name)

    if not points:
        time.sleep(0.03)
        continue

    points = np.array(points)

    # Clear axes
    for ax, view_on in zip(axis, [iso_view_on, top_view_on, front_view_on, left_view_on]):
        if not view_on:
            continue
        ax.cla()

    # Style each view
    if iso_view_on:
        style_3d_axes(axis[0],   "Isometric View", elev=25, azim=45)
    if top_view_on:
        style_3d_axes(axis[1],   "Top View",       elev=90, azim=-90)
    if front_view_on:
        style_3d_axes(axis[2], "Front View",     elev=0,  azim=-90)
    if left_view_on:
        style_3d_axes(axis[3],  "Left View",      elev=0,  azim=0)

    # Draw joints on all views
    for ax, view_on in zip(axis, [iso_view_on, top_view_on, front_view_on, left_view_on]):
        if not view_on:
            continue
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   c="black", s=60)

        for i, (x, y, z) in enumerate(points):
            ax.text(x, y, z, joint_labels[i],
                    fontsize=9, color="purple")
            
            # Draw rotation axes (if rotation data exists)
            if rotations[i] is not None:
                # Convert quaternion to rotation matrix and draw the X-axis
                try:
                    rot = Rotation.from_quat([rotations[i][0], rotations[i][1], rotations[i][2], rotations[i][3]])
                    rot_matrix = rot.as_matrix()
                    ax.quiver(x, y, z, rot_matrix[0, 0]*0.3, rot_matrix[1, 0]*0.3, rot_matrix[2, 0]*0.3,
                             color="red", arrow_length_ratio=0.2, linewidth=2)
                except:
                    print(f"Invalid rotation for joint {joint_labels[i]}: {rotations[i]}")
                    pass

    plt.pause(0.05)