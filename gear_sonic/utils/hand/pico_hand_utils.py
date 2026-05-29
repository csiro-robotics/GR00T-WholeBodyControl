import numpy as np

# Indices into a 25-joint hand array (palm dropped, wrist=0).
# OpenXR layout: wrist=0, thumb=[1..4], index=[5..9], middle=[10..14], ...
# Use metacarpal as the anchor so the computed angles represent in-finger flexion
# (≈0° when straight, increases when curled).
PICO_FINGER_JOINTS = {
    "thumb":  [1, 2, 3, 4],     # meta, prox, dist, tip
    "index":  [5, 6, 7, 8],     # meta, prox, intermed, dist
    "middle": [10, 11, 12, 13], # meta, prox, intermed, dist
}

def joint_angle_from_positions(p0, p1, p2):
    ab = np.array(p1) - np.array(p0)
    bc = np.array(p2) - np.array(p1)
    ab /= np.linalg.norm(ab)
    bc /= np.linalg.norm(bc)

    return np.degrees(np.arccos(np.clip(np.dot(ab, bc), -1.0, 1.0)))


def quat_mutiply(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ])

def quat_inverse(q):
    x, y, z, w = q
    return np.array([-x, -y, -z, w])

def relative_roation(q1, q2):
    return quat_mutiply(quat_inverse(q1), q2)


def thumb_spread_angle(wrist_rot, thumb_meta_rot) -> float:
    """Angle (degrees) between wrist and thumb metacarpal in the palm plane.

    Uses the qx/qw components of the local quaternion so the result is
    independent of global hand orientation.  Returns a value in [0, 90].
    """
    import math
    local = relative_roation(wrist_rot, thumb_meta_rot)
    qx = local[0]
    qw = local[3]
    combined = math.sqrt(qx**2 + qw**2) / math.sqrt(2)
    return math.degrees(math.acos(max(-1.0, min(1.0, combined))))
