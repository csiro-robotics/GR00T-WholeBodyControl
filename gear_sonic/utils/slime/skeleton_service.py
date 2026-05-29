import time
import threading

from .vmc_quest_service import VMCQuestService
from .vmc_skeleton_service import VMCSkeletonService
from .xrt_service import XRTQuestService
from .joint_data import JointData, Skeleton
from scipy.spatial.transform import Rotation as R
import numpy as np

joints_vmc = [    
    "Pelvis", 
    "Left_Hip",
    "Left_Knee", 
    "Left_Foot",
    "Right_Hip", 
    "Right_Knee", 
    "Right_Foot",
    "Spine3",
    "Left_Shoulder",
    "Left_Elbow",
    "Left_Wrist",
    "Right_Shoulder",
    "Right_Elbow",
    "Right_Wrist",
]
joints_vmq = ["Quest_Head", "Quest_LeftHand", "Quest_RightHand"]
all_joints = joints_vmc + joints_vmq + ["Hips"]

return_joints = [
    "Pelvis", 
    "Left_Hip",
    "Left_Knee", 
    "Left_Foot",
    "Left_Toe",
    "Right_Hip", 
    "Right_Knee", 
    "Right_Foot",
    "Right_Toe",
    "Spine3",
    "Left_Shoulder",
    "Left_Elbow",
    "Left_Wrist",
    "Right_Shoulder",
    "Right_Elbow",
    "Right_Wrist",
]

return_joints_vmcs_mapping = {
    "Pelvis": "Hips",
    "Left_Hip": "LeftUpperLeg",
    "Left_Knee": "LeftLowerLeg",
    "Left_Foot": "LeftFoot",
    "Left_Toe": "LeftToes",
    "Right_Hip": "RightUpperLeg",
    "Right_Knee": "RightLowerLeg",
    "Right_Foot": "RightFoot",
    "Right_Toe": "RightToes",
    "Spine3": "Chest",
    "Left_Shoulder": "LeftUpperArm",
    "Left_Elbow": "LeftLowerArm",
    "Left_Wrist": "LeftHand",
    "Right_Shoulder": "RightUpperArm",
    "Right_Elbow": "RightLowerArm",
    "Right_Wrist": "RightHand",
}

skeleton_definition = {
    "Hips": {"parent": None, "offset": np.array([0.0, 0.0, 0.0])},

    # --- Torso ---
    "Spine": {"parent": "Hips", "offset": np.array([0.0, 0.25, 0.0])},
    "Chest": {"parent": "Spine", "offset": np.array([0.0, 0.15, 0.0])},
    "UpperChest": {"parent": "Chest", "offset": np.array([0.0, 0.15, 0.0])},
    "Neck": {"parent": "UpperChest", "offset": np.array([0.0, 0.10, 0.0])},
    "Head": {"parent": "Neck",  "offset": np.array([0.0, 0.15, 0.0])},

    # Optional shoulders (better kinematics)
    "LeftShoulder":  {"parent": "UpperChest", "offset": np.array([-0.15, 0.05, 0.0])},
    "RightShoulder": {"parent": "UpperChest", "offset": np.array([ 0.15, 0.05, 0.0])},

    # --- Arms ---
    "LeftUpperArm":  {"parent": "LeftShoulder",  "offset": np.array([0.0, 0, 0.0])},
    "LeftLowerArm":  {"parent": "LeftUpperArm",  "offset": np.array([-0.20, 0.0, 0.0])},
    "LeftHand":      {"parent": "LeftLowerArm",  "offset": np.array([-0.20, 0.0, 0.0])},

    "RightUpperArm": {"parent": "RightShoulder", "offset": np.array([0.0, 0, 0.0])},
    "RightLowerArm": {"parent": "RightUpperArm", "offset": np.array([0.20, 0.0, 0.0])},
    "RightHand":     {"parent": "RightLowerArm", "offset": np.array([0.20, 0.0, 0.0])},

    # --- Legs (unchanged) ---
    "LeftUpperLeg":  {"parent": "Hips", "offset": np.array([-0.15, 0, 0.0])},
    "LeftLowerLeg":  {"parent": "LeftUpperLeg", "offset": np.array([0.0, -0.40, 0.0])},
    "LeftFoot":      {"parent": "LeftLowerLeg", "offset": np.array([0.0, -0.40, 0.0])},

    "RightUpperLeg": {"parent": "Hips", "offset": np.array([0.15, 0, 0.0])},
    "RightLowerLeg": {"parent": "RightUpperLeg", "offset": np.array([0.0, -0.40, 0.0])},
    "RightFoot":     {"parent": "RightLowerLeg", "offset": np.array([0.0, -0.40, 0.0])},
}

def quat_mul_np(x, y, scalar_first=True):
    """
    Performs quaternion multiplication on arrays of quaternions
    :param x: tensor of quaternions of shape (..., 4)
    :param y: tensor of quaternions of shape (..., 4)
    :param scalar_first: True if quaternions are in [w, x, y, z] format
    :return: quaternion multiplication result in same format
    """
    if scalar_first:
        pass
    else: # convert to scalar-first
        x = x[..., [3, 0, 1, 2]]
        y = y[..., [3, 0, 1, 2]]

    x0, x1, x2, x3 = x[..., 0:1], x[..., 1:2], x[..., 2:3], x[..., 3:4]
    y0, y1, y2, y3 = y[..., 0:1], y[..., 1:2], y[..., 2:3], y[..., 3:4]

    res = np.concatenate([
        x0 * y0 - x1 * y1 - x2 * y2 - x3 * y3,
        x0 * y1 + x1 * y0 + x2 * y3 - x3 * y2,
        x0 * y2 - x1 * y3 + x2 * y0 + x3 * y1,
        x0 * y3 + x1 * y2 - x2 * y1 + x3 * y0
    ], axis=-1)

    if scalar_first:
        pass
    else:
        res = res[..., [1, 2, 3, 0]]  # back to [w, x, y, z]

    return res

def convert_slimevr_to_mujoco(pos, rot, invert=False):
    """
    Convert SlimeVR coordinates to MuJoCo coordinates (Z-up, right-hand system).
    pos: (x, y, z)
    rot: (qx, qy, qz, qw)  # SlimeVR quaternion, scalar-last
    Returns:
        mujoco_pos: (x, y, z)
        mujoco_rot: (qx, qy, qz, qw) scalar-last
    """
    x, y, z = pos
    qx, qy, qz, qw = rot

    # y *= -1
    # qx *= -1
    # qy *= -1
    qz *= -1
    qw *= -1

    # Rotate the whole skeleton around the Y axis by 90 degrees
    rot_y90 = R.from_euler('y', -90, degrees=True)
    new_pos = rot_y90.apply(np.array([x, y, z]))
    new_rot = (rot_y90 * R.from_quat([qx, qy, qz, qw])).as_quat()

    return tuple(new_pos), tuple(new_rot)
    rotation_quat = R.from_quat([0.5, 0.5, 0.5, 0.5], scalar_first=True).as_quat(scalar_first=True)
    rotation_matrix = R.from_quat(rotation_quat).as_matrix()
    orientation = quat_mul_np(rotation_quat, np.array([qw, qx, qy, qz]), scalar_first=True)
    position = np.array([x, y, z]) @ rotation_matrix.T
    position[1] *= -1
    orientation[1] *= -1
    orientation[3] *= -1
    return position.tolist(), orientation.tolist()


def convert_quest_to_mujoco(pos, rot):
    """
    Convert Quest (Unity left-handed, Y-up) to MuJoCo (right-handed, Y-up).
    pos: (x, y, z)
    rot: (qx, qy, qz, qw) scalar-last
    """
    x, y, z = pos
    qx, qy, qz, qw = rot


    qx *= -1

    rot_y90 = R.from_euler('y', -90, degrees=True)
    new_pos = rot_y90.apply(np.array([x, y, z]))
    new_rot = (rot_y90 * R.from_quat([qx, qy, qz, qw])).as_quat()

    return tuple(new_pos), tuple(new_rot)

    # Step 1: flip Z to convert left-handed Unity → right-handed
    # z_out = -z
    q_rh = R.from_quat([qx, qy, qz, qw])  # scalar-last

    # Step 2: frame correction to fix palm orientation (forward → sideways).
    # Component flips cannot produce 90° frame rotations — quaternion multiply is needed.
    # Tune axis and sign here:
    #   'x'  +90° / -90° : palm forward ↔ sideways  (most likely fix)
    #   'y'  +90° / -90° : wrist yaw correction
    #   'z'  +90° / -90° : wrist roll correction
    frame_correction = R.from_euler('x', -90, degrees=True)
    q_out = frame_correction * q_rh

    qx_out, qy_out, qz_out, qw_out = q_out.as_quat()
    return (x, y, z), (qx_out, qy_out, qz_out, qw_out)

XQS_ENABLED = False


class SkeletonService:
    def __init__(self, with_hand_vr=False, on_frame=None):
        self.svc = VMCQuestService()
        self.xqs = XRTQuestService()
        self.svmc = VMCSkeletonService(skeleton_definition=skeleton_definition)
        self.pelvis_offset = (0, 0, -0.1)
        self.left_hip_offset = (0.15, 0, 0.1)
        self.right_hip_offset = (-0.15, 0, 0.1)
        self.left_shoulder_offset = (0.175, 0, -0.2)
        self.right_shoulder_offset = (-0.175, 0, -0.2)
        self.left_hand_offset = (0, 0, 0)
        self.right_hand_offset = (0, 0, 0)
        self.left_wrist_offset = (0, 0, -0.075)
        self.right_wrist_offset = (0, 0, -0.075)
        self.left_toe_offset = (0.1, 0, 0)
        self.right_toe_offset = (0.1, 0, 0)
        self.running = False
        self.skeleton: Skeleton = Skeleton()
        self.thread = None
        self.with_hand_vr = with_hand_vr
        self.on_frame = on_frame

        self.rec_quest_data = False

    def start(self):
        """Start the skeleton service and underlying services"""
        if self.with_hand_vr:
            if XQS_ENABLED:
                self.xqs.start()
            else:
                self.svc.start()
        self.svmc.start()
        self.running = True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the skeleton service"""
        self.running = False
        if self.thread:
            self.thread.join()
            self.thread = None
        if self.with_hand_vr:
            if XQS_ENABLED:
                self.xqs.stop()
            else:
                self.svc.stop()
        self.svmc.stop()


    def offset_joint(self, joint: JointData, offset: tuple) -> JointData:
        if not joint.pos:
            return joint
        return JointData(
            pos=(
                joint.pos[0] - offset[0],
                joint.pos[1] - offset[1],
                joint.pos[2] - offset[2],
            ),
            rot=joint.rot,
            timestamp=joint.timestamp,
        )

    @staticmethod
    def _safe_normalize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            return fallback
        return vec / norm

    @staticmethod
    def compute_arm_ik(
        shoulder_pos: np.ndarray,
        hand_pos: np.ndarray,
        upper_arm_len: float,
        forearm_len: float,
        pole_vec: np.ndarray,
    ) -> np.ndarray:
        """
        2-bone IK: given shoulder and hand world positions, compute elbow position.

        Uses the Law of Cosines to find the angle at the shoulder, then uses
        `pole_vec` as a hint for which way the elbow bends (projected onto the
        plane perpendicular to the shoulder→hand axis).

        Returns:
            elbow_pos (np.ndarray): world-space elbow position
        """
        d_vec = hand_pos - shoulder_pos
        d = np.linalg.norm(d_vec)

        max_reach = upper_arm_len + forearm_len
        min_reach = abs(upper_arm_len - forearm_len)
        d_clamped = np.clip(d, min_reach + 1e-4, max_reach - 1e-4)

        if d < 1e-8:
            d_unit = np.array([1.0, 0.0, 0.0])
        else:
            d_unit = d_vec / d

        # Law of cosines: angle at shoulder between (shoulder→hand) and (shoulder→elbow)
        cos_angle = (d_clamped**2 + upper_arm_len**2 - forearm_len**2) / (2 * d_clamped * upper_arm_len)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)

        # Project pole_vec onto the plane perpendicular to d_unit
        pole_perp = pole_vec - np.dot(pole_vec, d_unit) * d_unit
        pole_norm = np.linalg.norm(pole_perp)
        if pole_norm < 1e-8:
            fallback = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(fallback, d_unit)) > 0.9:
                fallback = np.array([0.0, 1.0, 0.0])
            pole_perp = fallback - np.dot(fallback, d_unit) * d_unit
            pole_perp /= np.linalg.norm(pole_perp)
        else:
            pole_perp /= pole_norm

        elbow_pos = shoulder_pos + upper_arm_len * (
            np.cos(angle) * d_unit + np.sin(angle) * pole_perp
        )
        return elbow_pos

    @staticmethod
    def _quat_from_to(from_vec: np.ndarray, to_vec: np.ndarray) -> np.ndarray:
        from_n = SkeletonService._safe_normalize(from_vec, np.array([1.0, 0.0, 0.0]))
        to_n = SkeletonService._safe_normalize(to_vec, np.array([1.0, 0.0, 0.0]))
        dot = np.clip(np.dot(from_n, to_n), -1.0, 1.0)

        if dot > 1.0 - 1e-8:
            return np.array([1.0, 0.0, 0.0, 0.0])

        if dot < -1.0 + 1e-8:
            ortho = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(from_n, ortho)) > 0.9:
                ortho = np.array([0.0, 1.0, 0.0])
            axis = SkeletonService._safe_normalize(np.cross(from_n, ortho), np.array([0.0, 0.0, 1.0]))
            return R.from_rotvec(axis * np.pi).as_quat(scalar_first=True)

        axis = SkeletonService._safe_normalize(np.cross(from_n, to_n), np.array([0.0, 0.0, 1.0]))
        angle = np.arccos(dot)
        return R.from_rotvec(axis * angle).as_quat(scalar_first=True)

    def update(self):
        """Update skeleton positions once"""
        new_skeleton: Skeleton = Skeleton()

        # Get skeleton from VMC Skeleton Service
        skeleton = self.svmc.get_latest()
        if skeleton:
            for joint_name in skeleton.joints.keys():
                # joint = skeleton.get_joint(return_joints_vmcs_mapping[joint_name])
                joint = skeleton.get_joint(joint_name)
                if not joint:
                    continue
                pos, rot = convert_slimevr_to_mujoco(joint.pos, joint.rot, invert=True)                    

                joint = JointData(
                    pos=pos,
                    rot=rot,
                    timestamp=joint.timestamp,
                )
                new_skeleton.set_joint(joint_name, joint)

        # get positions from VMC
        if self.with_hand_vr:
            for joint_name in joints_vmq:
                if not XQS_ENABLED:
                    joint = self.svc.get_joint(joint_name)
                else:
                    joint = self.xqs.get_joint(joint_name)
                if not joint or not joint.pos or not joint.rot:
                    continue

                pos, rot = convert_quest_to_mujoco(joint.pos, joint.rot)

                joint = JointData(
                    pos=pos,
                    rot=rot,
                    timestamp=joint.timestamp,
                )
                new_skeleton.set_joint(joint_name, joint)

        if not skeleton or not new_skeleton.joints:
            return
        
        left_foot = new_skeleton.get_joint("LeftFoot")
        if left_foot and left_foot.pos and left_foot.rot:
            foot_rot = R.from_quat(left_foot.rot)  # scalar-last xyzw
            rot_y90 = R.from_euler('y', 90, degrees=True)
            rotated_offset = foot_rot.apply(np.array(self.left_toe_offset)).dot(rot_y90.as_matrix().T)
            fp = np.array(left_foot.pos)
            left_toe = JointData(
                pos=tuple(fp + rotated_offset),
                rot=left_foot.rot,
                timestamp=left_foot.timestamp,
            )
            new_skeleton.set_joint("LeftToes", left_toe)

        right_foot = new_skeleton.get_joint("RightFoot")
        if right_foot and right_foot.pos and right_foot.rot:
            foot_rot = R.from_quat(right_foot.rot)  # scalar-last xyzw
            rot_y90 = R.from_euler('y', 90, degrees=True)
            rotated_offset = foot_rot.apply(np.array(self.right_toe_offset)).dot(rot_y90.as_matrix().T)
            fp = np.array(right_foot.pos)
            right_toe = JointData(
                pos=tuple(fp + rotated_offset),
                rot=right_foot.rot,
                timestamp=right_foot.timestamp,
            )
            new_skeleton.set_joint("RightToes", right_toe)

        if self.with_hand_vr:
            quest_head = new_skeleton.get_joint("Quest_Head")
            quest_left_hand = new_skeleton.get_joint("Quest_LeftHand")
            quest_right_hand = new_skeleton.get_joint("Quest_RightHand")
            if not quest_head or not quest_head.pos or not quest_head.rot or not quest_left_hand or not quest_left_hand.pos or not quest_left_hand.rot or not quest_right_hand or not quest_right_hand.pos or not quest_right_hand.rot:
                print("Missing Quest joints, skipping hand VR update")
                return
            else:
                if not self.rec_quest_data:
                    print("Received first valid Quest data, enabling hand VR")
                    self.rec_quest_data = True
                
        head_joint = new_skeleton.get_joint("Quest_Head")
        if self.with_hand_vr and head_joint and head_joint.pos:
            for joint_name in joints_vmq:
                joint = new_skeleton.get_joint(joint_name)
                if joint:
                    joint = self.offset_joint(joint, head_joint.pos)
                    new_skeleton.set_joint(joint_name, joint)

            # linear rescale the hand joint pos to the head pos distance with a factor of 0.5
            head_joint = new_skeleton.get_joint("Quest_Head")
            left_hand_joint = new_skeleton.get_joint("Quest_LeftHand")
            right_hand_joint = new_skeleton.get_joint("Quest_RightHand")

            if head_joint and left_hand_joint and left_hand_joint.pos and right_hand_joint and right_hand_joint.pos:
                left_hand_vec = np.array(left_hand_joint.pos) - np.array(head_joint.pos)
                right_hand_vec = np.array(right_hand_joint.pos) - np.array(head_joint.pos)

                scale_factor = 1.15
                left_hand_vec *= scale_factor
                right_hand_vec *= scale_factor

                lp = np.array(head_joint.pos) + left_hand_vec
                rp = np.array(head_joint.pos) + right_hand_vec
                left_hand_joint.pos = (lp[0], lp[1], lp[2])
                right_hand_joint.pos = (rp[0], rp[1], rp[2])

                new_skeleton.set_joint("Quest_LeftHand", left_hand_joint)
                new_skeleton.set_joint("Quest_RightHand", right_hand_joint)
            

            quest_head = new_skeleton.get_joint("Quest_Head")
            head_joint = new_skeleton.get_joint("Head")
            if quest_head and head_joint and quest_head.pos and head_joint.pos:
                offset = np.array(head_joint.pos) - np.array(quest_head.pos)
                for joint_name in joints_vmq:
                    joint = new_skeleton.get_joint(joint_name)
                    if joint and joint.pos:
                        p = np.array(joint.pos) + offset
                        joint.pos = (p[0], p[1], p[2])
                        new_skeleton.set_joint(joint_name, joint)
            

        # skeleton_head = skeleton.get_joint("Head")
        # if self.with_hand_vr and skeleton_head and skeleton_head.pos:
        #     for joint_name in joints_vmc:
        #         joint = new_skeleton.get_joint(joint_name)
        #         print(f"Got joint {joint_name}")
        #         if joint:
        #             joint = self.offset_joint(joint, skeleton_head.pos)
        #             print(f"Offset {joint_name} by head pos {skeleton_head.pos} to {joint.pos}")
        #             new_skeleton.set_joint(joint_name, joint)

        if self.with_hand_vr:
            # remove hand position data from VMC Skeleton Service and replace with VMC Quest Service
            q_head = new_skeleton.get_joint("Quest_Head")
            q_left_hand = new_skeleton.get_joint("Quest_LeftHand")
            q_right_hand = new_skeleton.get_joint("Quest_RightHand")
            if q_left_hand and q_right_hand:
                new_skeleton.remove_joint("Quest_Head")
                # new_skeleton.remove_joint("LeftElbow")
                # new_skeleton.remove_joint("RightElbow")
                # new_skeleton.remove_joint("LeftShoulder")
                # new_skeleton.remove_joint("RightShoulder")
                new_skeleton.remove_joint("LeftUpperArm")
                new_skeleton.remove_joint("LeftLowerArm")
                new_skeleton.remove_joint("LeftHand")
                new_skeleton.remove_joint("RightUpperArm")
                new_skeleton.remove_joint("RightLowerArm")
                new_skeleton.remove_joint("RightHand")
                for joint_name in ["LeftWrist", "RightWrist"]:
                    joint = new_skeleton.get_joint(joint_name)
                    new_skeleton.remove_joint(joint_name)

                # left_hand, right_hand = convert_vr_to_robot(q_head, q_left_hand, q_right_hand)
                # new_skeleton.set_joint("Left_Wrist", left_hand)
                # new_skeleton.set_joint("Right_Wrist", right_hand)

            for joint_name in ["Quest_LeftHand", "Quest_RightHand"]:
                joint = new_skeleton.get_joint(joint_name)
                if joint and joint.pos and joint.rot:
                    new_name = "LeftHand" if joint_name == "Quest_LeftHand" else "RightHand"
                    if new_name == "LeftHand":
                        joint.rot = (
                            joint.rot[0], 
                            joint.rot[1], 
                            joint.rot[2], 
                            joint.rot[3],  # invert w for hand rotation
                        )  # ensure scalar-last
                    else:
                        joint.rot = (
                            joint.rot[0], 
                            joint.rot[1], 
                            joint.rot[2],  # invert z for right hand rotation
                            joint.rot[3], 
                        )  # ensure scalar-last

                    new_skeleton.set_joint(new_name, joint)
                    # print(f"Set {new_name} from {joint_name} with pos {joint.pos} and rot {joint.rot}")
                
                new_skeleton.remove_joint(joint_name)

            # 2-bone IK: compute elbow and wrist from shoulder and hand
            for side, sign in [("Left", -1.0), ("Right", 1.0)]:
                shoulder = new_skeleton.get_joint(f"{side}Shoulder")
                hand = new_skeleton.get_joint(f"{side}Hand")
                if shoulder and hand and shoulder.pos and hand.pos:
                    pole = np.array([sign * 0.5, -1.0, 0.0])
                    shoulder_pos_arr = np.array(shoulder.pos)
                    hand_offset = self.left_hand_offset if side == "Left" else self.right_hand_offset
                    hand_pos_arr = np.array(hand.pos) - np.array(hand_offset)
                    elbow_pos = SkeletonService.compute_arm_ik(
                        shoulder_pos_arr,
                        hand_pos_arr,
                        upper_arm_len=0.20,
                        forearm_len=0.20,
                        pole_vec=pole,
                    )

                    # Default bone direction: left arm goes -X, right arm goes +X
                    default_dir = np.array([sign, 0.0, 0.0])

                    # Shoulder rotation: point from shoulder toward elbow
                    shoulder_to_elbow = SkeletonService._safe_normalize(elbow_pos - shoulder_pos_arr, default_dir)
                    shoulder_rot_sf = SkeletonService._quat_from_to(default_dir, shoulder_to_elbow)
                    shoulder_rot = (float(shoulder_rot_sf[1]), float(shoulder_rot_sf[2]), float(shoulder_rot_sf[3]), float(shoulder_rot_sf[0]))
                    new_skeleton.set_joint(f"{side}Shoulder", JointData(
                        pos=shoulder.pos,
                        rot=shoulder_rot,
                        timestamp=shoulder.timestamp,
                    ))

                    # Elbow rotation: point from elbow toward hand
                    elbow_to_hand = SkeletonService._safe_normalize(hand_pos_arr - elbow_pos, default_dir)
                    elbow_rot_sf = SkeletonService._quat_from_to(default_dir, elbow_to_hand)
                    elbow_rot = (float(elbow_rot_sf[1]), float(elbow_rot_sf[2]), float(elbow_rot_sf[3]), float(elbow_rot_sf[0]))

                    new_skeleton.set_joint(f"{side}Elbow", JointData(
                        pos=(float(elbow_pos[0]), float(elbow_pos[1]), float(elbow_pos[2])),
                        rot=elbow_rot,
                        timestamp=hand.timestamp,
                    ))
                    wrist_offset = self.left_wrist_offset if side == "Left" else self.right_wrist_offset
                    wrist_pos = hand_pos_arr - np.array(wrist_offset)
                    new_skeleton.set_joint(f"{side}Wrist", JointData(
                        pos=(float(wrist_pos[0]), float(wrist_pos[1]), float(wrist_pos[2])),
                        rot=hand.rot,
                        timestamp=hand.timestamp,
                    ))

        # left_elbow = new_skeleton.get_joint("Left_Elbow")
        # if left_elbow:
        #     print(left_elbow.rot)


        pelvis_joint = new_skeleton.get_joint("Pelvis")
        if pelvis_joint:
            old_pelvis = pelvis_joint.pos
            for joint_name in all_joints:
                joint = new_skeleton.get_joint(joint_name)
                if joint and joint.pos and old_pelvis:
                    joint = self.offset_joint(joint, old_pelvis)
                    # joint = self.offset_joint(joint, (-0, -0, -1))
                    new_skeleton.set_joint(joint_name, joint)

        self.skeleton = new_skeleton
        if self.on_frame:
            self.on_frame(self.skeleton)

    def get_skeleton(self) -> Skeleton:
        """Get the current skeleton snapshot"""
        return_skeleton = Skeleton()
        for joint_name in return_joints:
            joint = self.skeleton.get_joint(joint_name)
            if joint:
                return_skeleton.set_joint(joint_name, joint)

        return return_skeleton

    def run(self):
        """Run the service loop"""
        try:
            while self.running:
                self.update()
                time.sleep(0.05)  # 20 Hz
        except KeyboardInterrupt:
            print("SkeletonService interrupted by user.")
            self.stop()
