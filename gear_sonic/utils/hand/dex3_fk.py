"""
Schematic forward kinematics for the Unitree Dex3 7-DOF hand.

Joint layout matches the Dex3RetargetingSolver exactly:
    q[0]  thumb_spread   [-60 ..  60] deg  CMC abduction
    q[1]  thumb_prox     [-35 ..  60] deg  MCP flexion
    q[2]  thumb_dist     [  0 .. 100] deg  IP  flexion
    q[3]  index_prox     [  0 ..  90] deg  MCP flexion
    q[4]  index_dist     [  0 .. 100] deg  combined PIP+DIP flexion
    q[5]  middle_prox    [  0 ..  90] deg  MCP flexion
    q[6]  middle_dist    [  0 .. 100] deg  combined PIP+DIP flexion

Only thumb, index and middle are present — the Dex3 has no active
ring or pinky joints.

Reference frame (from wrist):
    +X  forward  (wrist → fingertips, hand flat)
    +Y  radial   (toward thumb for left / toward pinky for right)
    +Z  dorsal   (back of hand)
"""

import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Approximate link lengths (metres)
# ──────────────────────────────────────────────────────────────────────────────

_PL   = 0.055   # palm length   (wrist → MCP row)
_PW   = 0.030   # palm width    (index MCP ↔ middle MCP lateral span)

_TM   = 0.032   # thumb metacarpal
_TP_  = 0.028   # thumb proximal phalanx
_TD_  = 0.022   # thumb distal phalanx

_IP   = 0.036   # index  proximal phalanx (MCP → PIP)
_ID   = 0.044   # index  distal  segment  (PIP → tip, covers PIP+DIP)

_MP   = 0.038   # middle proximal phalanx
_MD   = 0.046   # middle distal  segment


# ──────────────────────────────────────────────────────────────────────────────
# Rotation helpers
# ──────────────────────────────────────────────────────────────────────────────

def _Ry(a: float) -> np.ndarray:
    """Rotation about Y: positive angle rotates +X toward -Z (finger flexion)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _Rz(a: float) -> np.ndarray:
    """Rotation about Z: positive angle rotates +X toward +Y (thumb spread)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


# ──────────────────────────────────────────────────────────────────────────────
# Forward kinematics
# ──────────────────────────────────────────────────────────────────────────────

def dex3_fk(q, side: str = "left") -> dict:
    """
    Schematic FK for the Dex3 3-finger hand.

    Parameters
    ----------
    q    : (7,) array-like, degrees
           [thumb_spread, thumb_prox, thumb_dist,
            index_prox, index_dist, middle_prox, middle_dist]
    side : "left" or "right"

    Returns
    -------
    dict[str, ndarray(3,)] — named joint positions in metres:
        wrist
        t_cmc, t_meta, t_prox, t_tip        (thumb  — 3 DOF)
        i_mcp, i_pip,  i_tip                (index  — 2 DOF)
        m_mcp, m_pip,  m_tip                (middle — 2 DOF)
    """
    q   = np.asarray(q, dtype=float)
    sp, tp, td, ip, id_, mp, md = np.radians(q)

    # Right hand is mirrored across Y = 0
    sgn = 1.0 if side == "left" else -1.0

    # ── Palm attachment points ────────────────────────────────────────────────
    wrist = np.zeros(3)

    i_mcp = np.array([_PL,  sgn * _PW * 0.50, 0.0])   # index  MCP
    m_mcp = np.array([_PL, -sgn * _PW * 0.50, 0.0])   # middle MCP

    # Thumb CMC at wrist level, on the radial side
    t_cmc = np.array([0.005, sgn * _PW * 1.20, 0.0])

    # ── Thumb (3 DOF: spread → prox → dist) ───────────────────────────────────
    # At spread=0 the metacarpal sits at ~70° from +X in the XY plane.
    _T_BASE = np.radians(70.0)
    R_sp   = _Rz(sgn * (_T_BASE + sp))
    t_meta = t_cmc   + R_sp @ np.array([_TM,  0.0, 0.0])

    R_tp   = R_sp  @ _Ry(tp)
    t_prox = t_meta  + R_tp @ np.array([_TP_, 0.0, 0.0])

    R_td   = R_tp  @ _Ry(td)
    t_tip  = t_prox  + R_td @ np.array([_TD_, 0.0, 0.0])

    # ── Index (2 DOF: prox → dist) ─────────────────────────────────────────────
    # index_dist in the solver is the *mean* of PIP+DIP bends, so one bone covers both.
    R_ip   = _Ry(ip)
    i_pip  = i_mcp   + R_ip @ np.array([_IP, 0.0, 0.0])
    R_id   = R_ip   @ _Ry(id_)
    i_tip  = i_pip   + R_id @ np.array([_ID, 0.0, 0.0])

    # ── Middle (2 DOF: prox → dist) ────────────────────────────────────────────
    R_mp   = _Ry(mp)
    m_pip  = m_mcp   + R_mp @ np.array([_MP, 0.0, 0.0])
    R_md   = R_mp   @ _Ry(md)
    m_tip  = m_pip   + R_md @ np.array([_MD, 0.0, 0.0])

    return dict(
        wrist=wrist,
        t_cmc=t_cmc,  t_meta=t_meta, t_prox=t_prox, t_tip=t_tip,
        i_mcp=i_mcp,  i_pip=i_pip,                  i_tip=i_tip,
        m_mcp=m_mcp,  m_pip=m_pip,                  m_tip=m_tip,
    )
