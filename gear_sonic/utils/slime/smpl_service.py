import threading
import json
from typing import Tuple
from gear_sonic.utils.slime.joint_data import JointData, Skeleton
from gear_sonic.utils.slime.skeleton_service import SkeletonService
import numpy as np
from scipy.spatial.transform import Rotation

NUM_SMPL_JOINTS = 24
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SMPL_JOINT_LOCAL_OFFSETS = np.array([
    [0.0, 0.0, 0.0],  # Hips
    [-0.0572, 0.0, 0.0],  # LeftUpperLeg
    [0.0572, 0.0, 0.0],  # RightUpperLeg
    [0.0, 0.0489, 0.0],   # Spine
    [0.0, -0.3720, 0.0],  # LeftLowerLeg
    [0.0, -0.3720, 0.0],  # RightLowerLeg
    [0.0, 0.0489, 0.0],   # Chest
    [0.0, -0.3900, 0.0], # LeftFoot
    [0.0, -0.3900, 0.0], # RightFoot
    [0.0, 0.0489, 0.0],   # UpperChest
    [0.05, -0.07, 0.07],# LeftToes
    [0.05, -0.07, 0.07],# RightToes
    [0.00, 0.2219, 0.0], # Neck
    [-0.0523, 0.1907, 0.0], # LeftShoulder
    [0.0523, 0.1907, 0.0], # RightShoulder
    [0.00, 0.1219, 0.0],   # Head
    [-0.1574, 0.0, 0.0],# LeftUpperArm
    [0.1574, 0.0, 0.0],# RightUpperArm
    [0.0, -0.27, 0.0],# LeftLowerArm
    [0.0, -0.27, 0.0],# RightLowerArm
    [0.0, -0.26, 0.0],# LeftWrist
    [0.0, -0.26, 0.0],# RightWrist
    [0.0, -0.07, 0.0],# LeftHand
    [0.0, -0.07, 0.0],# RightHand
], dtype=np.float64)
VMC_TO_SMPL_JOINTS = {
    "Hips": 0,
    "LeftUpperLeg": 1,
    "RightUpperLeg": 2,
    "Spine": 3,
    "LeftLowerLeg": 4,
    "RightLowerLeg": 5,
    "Chest": 6,
    "LeftFoot": 7,
    "RightFoot": 8,
    "UpperChest": 9,
    "LeftToes": 10,
    "RightToes": 11,
    "Neck": 12,
    "LeftShoulder": 13,
    "RightShoulder": 14,
    "Head": 15,
    "LeftUpperArm": 16,
    "RightUpperArm": 17,
    "LeftLowerArm": 18,
    "RightLowerArm": 19,
    "LeftHand": 20,
    "RightHand": 21,
}

def unity_pos_to_smpl(x: float, y: float, z: float) -> np.ndarray:
    return np.array([-x, y, z], dtype=np.float64)

def unity_quat_to_smpl(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    q = np.array([-qx, qy, qz, -qw], dtype=np.float64)

    if q[3] < 0.0:
        q = -q

    norm = np.linalg.norm(q)
    if norm < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm

def quat_mul_np(x, y, scalar_first=True):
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

def convert_slimevr_to_mujoco(x: float, y: float, z: float, qx: float, qy: float, qz: float, qw: float) -> tuple[np.ndarray, np.ndarray]:
    rotation_quat = Rotation.from_quat([0.5, 0.5, 0.5, 0.5], scalar_first=True).as_quat(scalar_first=True)
    rotation_matrix = Rotation.from_quat(rotation_quat).as_matrix()
    orientation = quat_mul_np(rotation_quat, np.array([qw, qx, qy, qz]), scalar_first=True)
    position = np.array([x, y, z]) @ rotation_matrix.T
    position[1] *= -1
    orientation[1] *= -1
    orientation[3] *= -1
    return position.tolist(), orientation.tolist()

def forward_kinematics(root_pos: np.ndarray, quats: list[np.ndarray]) -> np.ndarray:
    world_pos = np.zeros((NUM_SMPL_JOINTS, 3), dtype=np.float64)
    world_rot = [None] * NUM_SMPL_JOINTS

    for i in range(NUM_SMPL_JOINTS):
        r = Rotation.from_quat(quats[i])
        p = SMPL_PARENTS[i]

        if p == -1:
            world_pos[i] = root_pos
            world_rot[i] = r
        else:
            local_offset = SMPL_JOINT_LOCAL_OFFSETS[i]
            world_pos[i] = world_pos[p] + world_rot[p].apply(local_offset)
            world_rot[i] = world_rot[p] * r

    return world_pos

def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    r = Rotation.from_quat(q)
    return r.as_rotvec()  # axis-angle representation (3D vector: axis * angle)


def slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two quaternions."""
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    dot = np.clip(np.dot(q1, q2), -1.0, 1.0)
    # Ensure shortest path
    if dot < 0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        return q1 + t * (q2 - q1)
    theta_0 = np.arccos(dot)
    theta = theta_0 * t
    sin_theta = np.sin(theta)
    sin_theta_0 = np.sin(theta_0)
    s1 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s2 = sin_theta / sin_theta_0
    return (s1 * q1 + s2 * q2)


def lerp(p1: np.ndarray, p2: np.ndarray, t: float) -> np.ndarray:
    return p1 + t * (p2 - p1)

def skeleton_to_pico_array(skeleton) -> np.ndarray:
    """
    Convert a Skeleton object to a PICO SDK body tracking array.

    Returns:
        np.ndarray of shape (24, 7): [x, y, z, qx, qy, qz, qw] per joint
        Joint order follows PICO BodyTrackerRole enum (0=Pelvis ... 23=R_Hand)
    """

    # PICO index -> (joint_name_in_skeleton, or None if must be estimated)
    # Format: index -> ("source_joint" | ("lerp", joint_a, joint_b, t))
    IDENTITY_ROT = np.array([0.0, 0.0, 0.0, 1.0])  # xyzw

    def get_pos_rot(skeleton, name) -> Tuple[np.ndarray, np.ndarray]:
        """Get pos [x,y,z] and rot [qx,qy,qz,qw] from skeleton joint."""
        j = skeleton.get_joint(name)
        if j is None or j.pos is None:
            return np.zeros(3), IDENTITY_ROT.copy()
        pos = np.array(j.pos, dtype=np.float32)
        rot = np.array(j.rot, dtype=np.float32) if j.rot is not None else IDENTITY_ROT.copy()
        return pos, rot

    def lerp_joint(skeleton, name_a, name_b, t=0.5):
        """Lerp pos, slerp rot between two known skeleton joints."""
        pa, ra = get_pos_rot(skeleton, name_a)
        pb, rb = get_pos_rot(skeleton, name_b)
        return lerp(pa, pb, t), slerp(ra, rb, t)

    # Build a lookup: pico_index -> (pos, rot)
    # PICO joint order (0-23):
    # 0:Pelvis, 1:L_Hip, 2:R_Hip, 3:Spine_01, 4:L_Knee, 5:R_Knee,
    # 6:Spine_02, 7:L_Ankle, 8:R_Ankle, 9:Spine_03, 10:L_Foot, 11:R_Foot,
    # 12:Neck, 13:L_Collar, 14:R_Collar, 15:Head,
    # 16:L_Shoulder, 17:R_Shoulder, 18:L_Elbow, 19:R_Elbow,
    # 20:L_Wrist, 21:R_Wrist, 22:L_Hand, 23:R_Hand

    result = np.zeros((24, 7), dtype=np.float32)
    result[:, 6] = 1.0  # Default to identity quaternion w=1

    def set_joint(idx, pos, rot):
        rot = rot / np.linalg.norm(rot)  # normalize
        result[idx, 0:3] = pos
        result[idx, 3:7] = rot  # qx, qy, qz, qw


    def set_from_skeleton(idx, name):
        pos, rot = get_pos_rot(skeleton, name)
        set_joint(idx, pos, rot)

    def set_lerped(idx, name_a, name_b, t=0.5):
        pos, rot = lerp_joint(skeleton, name_a, name_b, t)
        set_joint(idx, pos, rot)

    # ── Spine / torso ──────────────────────────────────────────────
    set_from_skeleton( 0, "Hips")           # Pelvis
    set_from_skeleton( 3, "Spine")          # Spine_01
    set_from_skeleton( 6, "Chest")          # Spine_02
    set_from_skeleton( 9, "UpperChest")     # Spine_03
    set_from_skeleton(12, "Neck")           # Neck
    set_from_skeleton(15, "Head")           # Head

    # ── Legs ───────────────────────────────────────────────────────
    set_from_skeleton( 1, "LeftUpperLeg")   # L_Hip
    set_from_skeleton( 2, "RightUpperLeg")  # R_Hip
    set_from_skeleton( 4, "LeftLowerLeg")   # L_Knee
    set_from_skeleton( 5, "RightLowerLeg")  # R_Knee
    set_from_skeleton( 7, "LeftFoot")       # L_Ankle
    set_from_skeleton( 8, "RightFoot")      # R_Ankle
    set_from_skeleton(10, "LeftToes")      # L_Foot
    set_from_skeleton(11, "RightToes")     # R_Foot

    # # L_Foot / R_Foot (toe tips) — estimated past the ankle
    # # Extrapolate: ankle + (ankle - knee) * 0.2
    # l_ankle_pos, l_ankle_rot = get_pos_rot(skeleton, "LeftFoot")
    # l_knee_pos,  _           = get_pos_rot(skeleton, "LeftLowerLeg")
    # r_ankle_pos, r_ankle_rot = get_pos_rot(skeleton, "RightFoot")
    # r_knee_pos,  _           = get_pos_rot(skeleton, "RightLowerLeg")
    # print(l_ankle_pos + (l_ankle_pos - l_knee_pos) * 0.2)
    # set_joint(10, l_ankle_pos + (l_ankle_pos - l_knee_pos) * 0.2, l_ankle_rot)  # L_Foot
    # set_joint(11, r_ankle_pos + (r_ankle_pos - r_knee_pos) * 0.2, r_ankle_rot)  # R_Foot

    # ── Shoulders & collar ─────────────────────────────────────────
    # L_Collar: between UpperChest and LeftShoulder
    set_lerped(13, "UpperChest", "LeftShoulder",  t=0.5)  # L_Collar
    set_lerped(14, "UpperChest", "RightShoulder", t=0.5)  # R_Collar
    set_from_skeleton(16, "LeftShoulder")   # L_Shoulder
    set_from_skeleton(17, "RightShoulder")  # R_Shoulder

    # ── Arms ───────────────────────────────────────────────────────
    # L_Elbow: lerp between LeftUpperArm and LeftLowerArm
    set_from_skeleton(18, "LeftElbow")  # L_Elbow
    set_from_skeleton(19, "RightElbow") # R_Elbow
    # set_lerped(18, "LeftUpperArm",  "LeftLowerArm",  t=0.5)  # L_Elbow
    # set_lerped(19, "RightUpperArm", "RightLowerArm", t=0.5)  # R_Elbow

    # # L_Wrist: lerp between LeftLowerArm and LeftHand
    set_from_skeleton(20, "LeftWrist")  # L_Wrist
    set_from_skeleton(21, "RightWrist") # R_Wrist
    # set_lerped(20, "LeftLowerArm",  "LeftHand",  t=0.5)  # L_Wrist
    # set_lerped(21, "RightLowerArm", "RightHand", t=0.5)  # R_Wrist

    set_from_skeleton(22, "LeftHand")   # L_Hand
    set_from_skeleton(23, "RightHand")  # R_Hand

    return result

class SMPLService:
    def __init__(self, on_frame=None, with_hand_vr=False):
        self.on_frame = on_frame
        self._lock = threading.Lock()
        self._cache = np.zeros((NUM_SMPL_JOINTS, 7), dtype=np.float32)  # [x, y, z, qx, qy, qz, qw]
        self._cache[:, 6] = 1.0  # Initialize quaternions to identity
        self._cache_valid = 0

        self._skeleton_service = SkeletonService(
            on_frame=self._on_skeleton_frame,
            with_hand_vr=with_hand_vr
        )

    def _on_skeleton_frame(self, skeleton: Skeleton):
        cache = np.zeros((NUM_SMPL_JOINTS, 7), dtype=np.float32)
        cache[:, 6] = 1.0  # default identity quaternion

        self.skeleton = skeleton
        pico_array = skeleton_to_pico_array(skeleton)
        cache[:] = pico_array

        with self._lock:
            self._cache = cache
            if self._cache_valid < 5:
                self._cache_valid += 1

        if self.on_frame:
            self.on_frame(cache)

    def has_pose(self) -> bool:
        with self._lock:
            return self._cache_valid == 5

    def get_body_joints_pose(self) -> np.ndarray:
        with self._lock:
            return self._cache.copy()

    def start(self):
        self._skeleton_service.start()

    def stop(self):
        self._skeleton_service.stop()