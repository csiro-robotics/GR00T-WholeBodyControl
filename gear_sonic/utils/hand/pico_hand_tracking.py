from dataclasses import dataclass
import numpy as np

from gear_sonic.utils.hand.hand_tracking import HandTracking, FingerData
from gear_sonic.utils.hand.pico_hand_calibration import PicoHandCalibration
from gear_sonic.utils.hand.pico_hand_utils import joint_angle_from_positions, PICO_FINGER_JOINTS, relative_roation, thumb_spread_angle


def _map(angle, open_angle, closed_angle):
    span = closed_angle - open_angle
    if abs(span) < 1.0:
        return 0.0
    return (angle - open_angle) / span

class PicoHandTracking(HandTracking):
    def __init__(self, calibration: PicoHandCalibration | None = None):
        self.calibration = calibration

    def __call__(self, hand: np.ndarray) -> FingerData:
        pos = hand[:, :3]
        rot = hand[:, 3:]
        thumb_curl  = self.pico_finger_thumb(pos, "thumb", PICO_FINGER_JOINTS["thumb"])
        thumb_spread = self.pico_finger_spread(rot)
        index_curl  = self.pico_finger_curl(pos, "index", PICO_FINGER_JOINTS["index"])
        middle_curl = self.pico_finger_curl(pos, "middle", PICO_FINGER_JOINTS["middle"])
        return FingerData(thumb=thumb_curl, thumb_spread=thumb_spread, index=index_curl, middle=middle_curl)

    def pico_finger_spread(self, joints_rot) -> float:
        angle = thumb_spread_angle(joints_rot[0], joints_rot[PICO_FINGER_JOINTS["thumb"][0]])

        if self.calibration:
            cal = self.calibration.thumb_spread
            return float(np.clip(_map(angle, cal.open_angle, cal.closed_angle), 0.0, 1.0))
        return 0.0

    def pico_finger_thumb(self, joints, name, indices):
        positions = [joints[i] for i in indices]
        pip = joint_angle_from_positions(positions[1], positions[2], positions[3])

        if self.calibration:
            cal = self.calibration.ranges[name]
            pip_curl = _map(pip, cal[1].open_angle, cal[1].closed_angle)
        else:
            pip_curl = pip / 110.0

        return float(np.clip(pip_curl, 0.0, 1.0))

    def pico_finger_curl(self, joints, name, indices):
        positions = [joints[i] for i in indices]
        mcp = joint_angle_from_positions(positions[0], positions[1], positions[2])
        pip = joint_angle_from_positions(positions[1], positions[2], positions[3])

        if self.calibration:
            cal = self.calibration.ranges[name]
            mcp_curl = _map(mcp, cal[0].open_angle, cal[0].closed_angle)
            pip_curl = _map(pip, cal[1].open_angle, cal[1].closed_angle)
        else:
            mcp_curl = mcp / 90.0
            pip_curl = pip / 110.0

        return float(np.clip(0.4 * mcp_curl + 0.6 * pip_curl, 0.0, 1.0))