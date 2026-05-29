"""
Dex3 retargeting solver — calibrated curl & spread mapping.

Each finger's curl is computed as a position-based bend angle (no
quaternion noise), then normalised to [0, 1] using the open and
closed calibration poses from hand_calibration.py, and finally
mapped onto the Dex3 joint range.
"""
import numpy as np

from gear_sonic.utils.hand.hand_calibration import CALIBRATION as _CALIB
from gear_sonic.utils.hand.pico_hand_calibration import build_calibration_from_snapshots, calibrate_pico_hand
from gear_sonic.utils.hand.pico_hand_tracking import PicoHandTracking


# ============================================================
# Joint indices in the 25-joint solver input
# (XR joints 1..25; palm / joint-0 is dropped before calling)
# ============================================================

_W                       = 0          # Wrist
_TM, _TP, _TD, _TT      = 1, 2, 3, 4  # Thumb  Meta Prox Dist Tip
_IM, _IP, _IMD, _ID, _IT = 5, 6, 7, 8, 9  # Index  Meta Prox Mid  Dist Tip
_MM, _MP, _MMD, _MD, _MT = 10, 11, 12, 13, 14  # Middle Meta Prox Mid  Dist Tip

# Left-hand conventions (right hand is identical but negated, matching g1_gripper pattern).
# Thumb closes in the positive direction on the left hand.
# Fingers (index, middle) close in the negative direction on the left hand.
_THUMB_SPREAD = (1.04719755, -1.04719755)  # (extend/open, flex/closed) — left-hand convention
_THUMB_PROX  = (-0.61086524, 1.04719755)   # (open, closed)
_THUMB_DIST  = (0.0,         1.74532925)
_FINGER_PROX = (0.0,        -1.57079633)
_FINGER_DIST = (0.0,        -1.74532925)


def _clamp(value, min_value, max_value):
    return min(max(value, min_value), max_value)

# ============================================================
# Dex3 Retargeting Solver
# ============================================================

class Dex3RetargetingSolver:
    """
    Pico/OpenXR hand tracking  →  Dex3 7-DOF joint targets.

    Curl computation (DOFs 1-6)
    ───────────────────────────
    For each finger joint, the bend angle between consecutive bone
    segments is computed purely from joint *positions* — no quaternion
    processing, so it is robust to XR orientation noise.

    The raw angle is then normalised with the recorded open/closed
    calibration poses:

        t = (raw − ref_open) / (ref_closed − ref_open)   ∈ [0, 1]

    and mapped linearly onto the Dex3 joint range:

        q = t × (q_max − q_min) + q_min

    Thumb spread (DOF 0)
    ────────────────────
    Computed in the local palm coordinate frame so it is independent
    of global hand orientation. The calibration anchors the mapping:
    open pose → q_max (+spread), closed pose → q_min (−spread).

    Input:   hand  (25, 7)   — XR joints 1-25 (drop palm before passing)
                               each row = [x, y, z, qx, qy, qz, qw]
    Output:  q     (7,)      — Dex3 joint angles in degrees

    DOF layout:
        q[0]  thumb_spread   [-60 ..  60]
        q[1]  thumb_prox     [-35 ..  60]
        q[2]  thumb_dist     [  0 .. 100]
        q[3]  index_prox     [  0 ..  90]
        q[4]  index_dist     [  0 .. 100]
        q[5]  middle_prox    [  0 ..  90]
        q[6]  middle_dist    [  0 .. 100]
    """

    def __init__(self, side: str = "left"):
        self.side = side.lower()
        if self.side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        self._load_calibration()

    # --------------------------------------------------------
    def _load_calibration(self):
        """
        Pre-compute per-finger reference angles from the calibration poses.
        Can be called again at runtime to hot-reload new poses.

        Thumb (DOFs 0–2): bend-angle references from thumb open/closed poses.
        Index (DOFs 3–4): 2-link IK references from index open/closed poses.
        Middle (DOFs 5–6): 2-link IK references from middle open/closed poses.
        """
        s = self.side


        # Calibration arrays are (26,7) with palm at index 0.
        # Drop palm so indices match the 25-joint runtime format (wrist=0).
        thumb_open = _CALIB[f"{s}_thumb_open"][1:]
        thumb_closed = _CALIB[f"{s}_thumb_closed"][1:]
        thumb_flex   = _CALIB[f"{s}_thumb_flex"][1:]
        thumb_extend = _CALIB[f"{s}_thumb_extend"][1:]
        index_open   = _CALIB[f"{s}_index_open"][1:]
        index_closed = _CALIB[f"{s}_index_closed"][1:]
        middle_open  = _CALIB[f"{s}_middle_open"][1:]
        middle_closed = _CALIB[f"{s}_middle_closed"][1:]

        os_thumb  = calibrate_pico_hand(thumb_open)
        cs_thumb  = calibrate_pico_hand(thumb_closed)
        os_index  = calibrate_pico_hand(index_open)
        cs_index  = calibrate_pico_hand(index_closed)
        os_middle = calibrate_pico_hand(middle_open)
        cs_middle = calibrate_pico_hand(middle_closed)

        calibration = build_calibration_from_snapshots(
            os_thumb, cs_thumb, os_index, cs_index, os_middle, cs_middle,
            thumb_extend,
            thumb_flex,
        )
        self._tracking = PicoHandTracking(calibration=calibration)

    def _map_thumb(self, curl, spread=0.0) -> tuple[float, float, float]:
        curl   = max(0.0, min(1.0, curl))
        spread = max(0.0, min(1.0, spread))
        j0 = _THUMB_SPREAD[0] + spread * (_THUMB_SPREAD[1] - _THUMB_SPREAD[0])
        j1 = _THUMB_PROX[0]   + curl   * (_THUMB_PROX[1]   - _THUMB_PROX[0])
        j2 = _THUMB_DIST[0]   + curl   * (_THUMB_DIST[1]   - _THUMB_DIST[0])
        return j0, j1, j2

    def _map_long_finger(self, curl) -> tuple[float, float]:
        curl = max(0.0, min(1.0, curl))
        j0 = _FINGER_PROX[0] + curl * (_FINGER_PROX[1] - _FINGER_PROX[0])
        j1 = _FINGER_DIST[0] + curl * (_FINGER_DIST[1] - _FINGER_DIST[0])
        return j0, j1

    # --------------------------------------------------------
    def __call__(self, hand: np.ndarray) -> np.ndarray:
        hand = np.asarray(hand, dtype=np.float64)
        if hand.shape != (25, 7):
            raise ValueError(f"Expected (25, 7), got {hand.shape}")

        pos = hand[:, :3]
        w   = pos[_W]        # wrist anchor — express all finger joints palm-relative
        pos = pos - w        # (25, 3) wrist-relative joint positions

        finger_curls = self._tracking(hand)
        q = np.empty(7)

        q[0], q[1], q[2] = self._map_thumb(finger_curls.thumb, finger_curls.thumb_spread)
        q[5], q[6] = self._map_long_finger(finger_curls.index)
        q[3], q[4] = self._map_long_finger(finger_curls.middle)

        # Right hand has mirrored joint convention — negate all targets.
        return q if self.side == "left" else -q


# ============================================================
# Quick smoke-test
# ============================================================

if __name__ == "__main__":
    from gear_sonic.utils.hand.hand_calibration import LEFT_THUMB_OPEN, RIGHT_THUMB_OPEN

    solver_l = Dex3RetargetingSolver("left")
    solver_r = Dex3RetargetingSolver("right")

    # Open poses should produce values near the joint minima (straight)
    q_l = solver_l(LEFT_THUMB_OPEN[1:].astype(np.float64))
    q_r = solver_r(RIGHT_THUMB_OPEN[1:].astype(np.float64))

    dof_names = ["thumb_spread", "thumb_prox", "thumb_dist",
                 "index_prox", "index_dist", "middle_prox", "middle_dist"]
    print(f"{'DOF':<14}  {'LEFT (open)':>12}  {'RIGHT (open)':>12}")
    for name, l, r in zip(dof_names, q_l, q_r):
        print(f"{name:<14}  {l:>12.1f}  {r:>12.1f}")