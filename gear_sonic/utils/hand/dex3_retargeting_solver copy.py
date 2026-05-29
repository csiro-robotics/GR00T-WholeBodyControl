"""
Dex3 retargeting solver — calibrated curl & spread mapping.

Each finger's curl is computed as a position-based bend angle (no
quaternion noise), then normalised to [0, 1] using the open and
closed calibration poses from hand_calibration.py, and finally
mapped onto the Dex3 joint range.
"""
import numpy as np

from gear_sonic.utils.hand.hand_calibration import CALIBRATION as _CALIB


# ============================================================
# Joint indices in the 25-joint solver input
# (XR joints 1..25; palm / joint-0 is dropped before calling)
# ============================================================

_W                       = 0          # Wrist
_TM, _TP, _TD, _TT      = 1, 2, 3, 4  # Thumb  Meta Prox Dist Tip
_IM, _IP, _IMD, _ID, _IT = 5, 6, 7, 8, 9  # Index  Meta Prox Mid  Dist Tip
_MM, _MP, _MMD, _MD, _MT = 10, 11, 12, 13, 14  # Middle Meta Prox Mid  Dist Tip


# ============================================================
# Position-based geometry
# ============================================================

def _bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Bending angle (degrees) at joint B in the chain A → B → C.
    Returns 0° when straight; increases as the joint flexes.
    """
    v1 = b - a
    v2 = c - b
    n1 = v1 / (np.linalg.norm(v1) + 1e-9)
    n2 = v2 / (np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(np.dot(n1, n2), -1.0, 1.0))))


def _spread(pos: np.ndarray, side: str) -> float:
    """
    Thumb abduction angle (degrees) measured in the local palm frame.

    We use the wrist→Thumb_Prox vector as the thumb direction because
    the metacarpal base barely moves during fist closure; the proximal
    phalanx captures the full spread + coarse curl signal cleanly.

    Positive  → thumb abducted (spread away from fingers).
    Negative  → thumb adducted (tucked toward fingers).
    """
    wrist      = pos[_W]
    index_meta = pos[_IM]
    mid_meta   = pos[_MM]
    thumb_prox = pos[_TP]   # distal enough to give a useful spread signal

    # Palm coordinate frame ---------------------------------
    # pf : down the middle finger
    # ps : across the knuckles (wrist → index_meta)
    # pn : out of the palm (normal = cross(pf, ps))
    pf_raw = mid_meta   - wrist
    ps_raw = index_meta - wrist
    pn     = np.cross(pf_raw, ps_raw)
    pn     = pn / (np.linalg.norm(pn) + 1e-9)
    ps     = ps_raw / (np.linalg.norm(ps_raw) + 1e-9)
    pf     = np.cross(ps, pn)   # true "down fingers" axis in the palm plane

    thumb_dir = thumb_prox - wrist

    # Signed angle in the palm plane:
    #   arctan2(out-of-plane / abduction,  along-fingers)
    angle = float(np.degrees(np.arctan2(
        np.dot(thumb_dir, pn),   # abduction out of palm plane
        np.dot(thumb_dir, pf),   # flexion along fingers
    )))
    # Mirror convention for right hand so positive = spread for both sides
    return -angle if side == "right" else angle


def _raw_angles(pos: np.ndarray, side: str) -> np.ndarray:
    """
    Compute thumb angles (DOFs 0–2) from joint positions.

    i   DOF              Measure
    ─   ──────────────  ─────────────────────────────────────────────
    0   thumb_spread    palm-frame abduction angle of thumb
    1   thumb_prox      bend angle at Thumb_Prox  (Meta→Prox→Dist)
    2   thumb_dist      bend angle at Thumb_Dist  (Prox→Dist→Tip)
    3–6 (index & middle) — filled by _finger_ik inside the solver
    """
    a = np.empty(7)
    a[0] = _spread(pos, side)
    a[1] = _bend(pos[_TM], pos[_TP], pos[_TD])
    a[2] = _bend(pos[_TP], pos[_TD], pos[_TT])
    a[3:] = 0.0   # overridden by _finger_ik in the solver
    return a


def _finger_ik(
    meta: np.ndarray,
    prox: np.ndarray,
    mid:  np.ndarray,
    tip:  np.ndarray,
    L1: float,
    L2: float,
) -> tuple:
    """
    2-link planar IK for a single finger.

    Recovers (q_prox, q_dist) in degrees from the observed XR joint
    positions.  The finger's bending plane is re-estimated each frame
    from the current (meta, prox, mid) triangle so the result is
    independent of overall hand orientation.

    Parameters
    ----------
    meta : (3,)  metacarpal base          (e.g. pos[_IM])
    prox : (3,)  proximal joint / MCP     (e.g. pos[_IP])
    mid  : (3,)  middle joint  / PIP      (e.g. pos[_IMD])
    tip  : (3,)  fingertip                (e.g. pos[_IT])
    L1   : proximal phalanx length  prox→mid  from the open-pose (m)
    L2   : distal segment length    mid→tip   from the open-pose (m)

    Returns
    -------
    (q_prox_deg, q_dist_deg) — both ≥ 0 (degrees).
    """
    if L1 < 1e-6 or L2 < 1e-6:
        return 0.0, 0.0

    # ── Finger local 2-D frame ───────────────────────────────────────
    # x-axis: extension direction (meta → prox, normalised)
    x_ax = prox - meta
    x_ax = x_ax / (np.linalg.norm(x_ax) + 1e-9)

    # Bending-plane normal: perpendicular to x_ax, in the meta–prox–mid plane
    mid_dir = mid - prox
    n_plane  = np.cross(x_ax, mid_dir)
    n_norm   = np.linalg.norm(n_plane)
    if n_norm < 1e-9:
        return 0.0, 0.0      # degenerate: all joints collinear → no curl
    n_plane = n_plane / n_norm

    # y-axis: in-plane curl direction (positive = finger curls)
    y_ax = np.cross(n_plane, x_ax)
    if np.dot(y_ax, mid_dir) < 0:
        y_ax = -y_ax

    # ── Project fingertip into 2-D (x, y) ────────────────────────────
    tip_rel = tip - prox
    px = float(np.dot(tip_rel, x_ax))   # extension component
    py = float(np.dot(tip_rel, y_ax))   # curl component (≥ 0 when bent)

    # ── 2-link planar IK ─────────────────────────────────────────────
    # Clamp reach to the reachable annulus [|L1-L2|, L1+L2]
    d2 = px * px + py * py
    d  = float(np.sqrt(d2))
    d  = np.clip(d, abs(L1 - L2) + 1e-6, L1 + L2 - 1e-6)
    d2 = d * d

    # q2 (dist joint) via the law of cosines:
    #   d² = L1² + L2² + 2·L1·L2·cos(q2)
    cos_q2 = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    q2 = float(np.arccos(np.clip(cos_q2, -1.0, 1.0)))   # rad, ≥ 0

    # q1 (prox joint) via the standard atan2 formula
    q1 = float(
        np.arctan2(py, px)
        - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    )

    return np.degrees(max(q1, 0.0)), np.degrees(q2)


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

    # Dex3 joint limits  [[q_min, q_max], ...]  (degrees)
    _LIMITS = np.array([
        [-60.0,  60.0],   # thumb_spread
        [-35.0,  60.0],   # thumb_prox
        [  0.0, 100.0],   # thumb_dist
        [  0.0,  90.0],   # index_prox
        [  0.0, 100.0],   # index_dist
        [  0.0,  90.0],   # middle_prox
        [  0.0, 100.0],   # middle_dist
    ])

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

        def _pos(key: str) -> np.ndarray:
            """Return (25, 3) position array for calibration key."""
            return _CALIB[f"{s}_{key}"][1:, :3].astype(np.float64)

        # ── Thumb references (bend-angle based) ──────────────────────
        raw_thumb_open   = _raw_angles(_pos("thumb_open"),   s)
        raw_thumb_closed = _raw_angles(_pos("thumb_closed"), s)

        # ── Segment lengths from open pose (fixed anatomical lengths) ─
        idx_open = _pos("index_open")
        mid_open = _pos("middle_open")
        self._idx_L1 = float(np.linalg.norm(idx_open[_IMD] - idx_open[_IP]))
        self._idx_L2 = float(np.linalg.norm(idx_open[_IT]  - idx_open[_IMD]))
        self._mid_L1 = float(np.linalg.norm(mid_open[_MMD] - mid_open[_MP]))
        self._mid_L2 = float(np.linalg.norm(mid_open[_MT]  - mid_open[_MMD]))

        # ── Index references (IK-based, wrist-relative) ──────────────
        idx_closed = _pos("index_closed")
        idx_ow = idx_open[_W]
        idx_cw = idx_closed[_W]
        iq1_o, iq2_o = _finger_ik(
            idx_open[_IM]   - idx_ow, idx_open[_IP]   - idx_ow,
            idx_open[_IMD]  - idx_ow, idx_open[_IT]   - idx_ow,
            self._idx_L1, self._idx_L2,
        )
        iq1_c, iq2_c = _finger_ik(
            idx_closed[_IM]  - idx_cw, idx_closed[_IP]  - idx_cw,
            idx_closed[_IMD] - idx_cw, idx_closed[_IT]  - idx_cw,
            self._idx_L1, self._idx_L2,
        )

        # ── Middle references (IK-based, wrist-relative) ─────────────
        mid_closed = _pos("middle_closed")
        mid_ow = mid_open[_W]
        mid_cw = mid_closed[_W]
        mq1_o, mq2_o = _finger_ik(
            mid_open[_MM]   - mid_ow, mid_open[_MP]   - mid_ow,
            mid_open[_MMD]  - mid_ow, mid_open[_MT]   - mid_ow,
            self._mid_L1, self._mid_L2,
        )
        mq1_c, mq2_c = _finger_ik(
            mid_closed[_MM]  - mid_cw, mid_closed[_MP]  - mid_cw,
            mid_closed[_MMD] - mid_cw, mid_closed[_MT]  - mid_cw,
            self._mid_L1, self._mid_L2,
        )

        self._ref_open = np.array([
            raw_thumb_open[0], raw_thumb_open[1], raw_thumb_open[2],
            iq1_o, iq2_o,
            mq1_o, mq2_o,
        ])
        self._ref_closed = np.array([
            raw_thumb_closed[0], raw_thumb_closed[1], raw_thumb_closed[2],
            iq1_c, iq2_c,
            mq1_c, mq2_c,
        ])

    # --------------------------------------------------------
    def __call__(self, hand: np.ndarray) -> np.ndarray:
        hand = np.asarray(hand, dtype=np.float64)
        if hand.shape != (25, 7):
            raise ValueError(f"Expected (25, 7), got {hand.shape}")

        pos = hand[:, :3]
        w   = pos[_W]        # wrist anchor — express all finger joints palm-relative
        raw = _raw_angles(pos, self.side)   # fills DOFs 0-2 (thumb)
        raw[3], raw[4] = _finger_ik(        # DOFs 3-4 (index)
            pos[_IM] - w, pos[_IP] - w, pos[_IMD] - w, pos[_IT] - w,
            self._idx_L1, self._idx_L2,
        )
        raw[5], raw[6] = _finger_ik(        # DOFs 5-6 (middle)
            pos[_MM] - w, pos[_MP] - w, pos[_MMD] - w, pos[_MT] - w,
            self._mid_L1, self._mid_L2,
        )

        q = np.empty(7)
        for i in range(7):
            ref_lo = self._ref_open[i]
            ref_hi = self._ref_closed[i]

            # DOF 0 (spread): open pose = fully spread = q_max;
            #                 closed pose = tucked      = q_min.
            # DOFs 1-6 (curl): open pose = straight     = q_min;
            #                  closed pose = curled      = q_max.
            if i == 0:
                ref_lo, ref_hi = ref_hi, ref_lo   # invert for spread

            span = ref_hi - ref_lo
            t    = (raw[i] - ref_lo) / span if abs(span) > 1e-4 else 0.5
            t    = float(np.clip(t, 0.0, 1.0))

            lo, hi = self._LIMITS[i]
            q[i] = t * (hi - lo) + lo

        return q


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