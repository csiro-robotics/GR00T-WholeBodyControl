from dataclasses import dataclass, field
import numpy as np

from gear_sonic.utils.hand.pico_hand_utils import PICO_FINGER_JOINTS, joint_angle_from_positions, thumb_spread_angle


@dataclass
class PicoJointCalibration:
    open_angle: float
    closed_angle: float

@dataclass
class PicoHandCalibration:
    ranges: dict[str, list[PicoJointCalibration]]
    thumb_spread: PicoJointCalibration


def calibrate_thumb_spread(hand_array) -> float:
    """Compute the spread angle from a reference (25, 7) hand pose."""
    rot = np.asarray(hand_array)[:, 3:]
    return thumb_spread_angle(rot[0], rot[PICO_FINGER_JOINTS["thumb"][0]])


def calibrate_pico_hand(positions, fingers=PICO_FINGER_JOINTS) -> dict[str, list[float]]:
    pos = np.asarray(positions)[:, :3]  # use xyz only; tolerates (N,3) or (N,7)
    snapshot = {}
    for name, indices in fingers.items():
        mcp = joint_angle_from_positions(pos[indices[0]], pos[indices[1]], pos[indices[2]])
        pip = joint_angle_from_positions(pos[indices[1]], pos[indices[2]], pos[indices[3]])
        snapshot[name] = [mcp, pip]
    return snapshot

def build_calibration_from_snapshots(
    os_thumb, cs_thumb, os_index, cs_index, os_middle, cs_middle,
    thumb_extend_array, thumb_flex_array,
):
    """Build a PicoHandCalibration from pre-computed angle snapshots.

    thumb_extend_array / thumb_flex_array: optional (25, 7) raw pose arrays
        for the thumb spread DOF.  When provided the spread angle is normalised
        so extend → 0 and flex → 1.
    """
    ranges = {}
    for finger in PICO_FINGER_JOINTS.keys():
        if finger == "thumb":
            open_angles = os_thumb[finger]
            closed_angles = cs_thumb[finger]
        elif finger == "index":
            open_angles = os_index[finger]
            closed_angles = cs_index[finger]
        elif finger == "middle":
            open_angles = os_middle[finger]
            closed_angles = cs_middle[finger]
        else:
            raise ValueError(f"Unexpected finger name: {finger}")

        print(f"Calibrating {finger}: open angles = {open_angles}, closed angles = {closed_angles}")
        ranges[finger] = [
            PicoJointCalibration(open_angle=open_angles[0], closed_angle=closed_angles[0]),
            PicoJointCalibration(open_angle=open_angles[1], closed_angle=closed_angles[1])
        ]

    extend_angle = calibrate_thumb_spread(thumb_extend_array)
    flex_angle   = calibrate_thumb_spread(thumb_flex_array)
    print(f"Calibrating thumb_spread: extend angle = {extend_angle:.2f}°, flex angle = {flex_angle:.2f}°")
    spread_cal = PicoJointCalibration(open_angle=extend_angle, closed_angle=flex_angle)

    return PicoHandCalibration(ranges=ranges, thumb_spread=spread_cal)
