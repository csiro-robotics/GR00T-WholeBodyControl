# Copyright 2024 Commonwealth Scientific and Industrial Research Organisation (CSIRO)
# ABN 41 687 119 230
#
# All Rights Reserved
"""Shared pure-Python utilities for StretchSense glove scripts (no ROS imports)."""

import math

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
TOTAL_JOINTS = 26

SEG_LABELS = ['Meta', 'Prox', 'Mid', 'Dist', 'Tip']

FINGER_DEFS = {
    'Thumb':  [2, 3, 4, 5],
    'Index':  [6, 7, 8, 9, 10],
    'Middle': [11, 12, 13, 14, 15],
    'Ring':   [16, 17, 18, 19, 20],
    'Pinky':  [21, 22, 23, 24, 25],
}

FINGER_INDICES = {
    'thumb':  [2, 3, 4, 5],
    'index':  [6, 7, 8, 9, 10],
    'middle': [11, 12, 13, 14, 15],
    'ring':   [16, 17, 18, 19, 20],
    'pinky':  [21, 22, 23, 24, 25],
}

FINGER_COLORS = {
    'Thumb':  '#e05c5c',
    'Index':  '#5ce07a',
    'Middle': '#e0d45c',
    'Ring':   '#a05ce0',
    'Pinky':  '#5cd4e0',
}

SPLAY_PAIRS = [
    ('Thumb-Index',  2,  6, '#e18e6f'),
    ('Index-Middle', 6, 11, '#7acf7b'),
    ('Middle-Ring', 11, 16, '#d9c76a'),
    ('Ring-Pinky',  16, 21, '#73c7d8'),
]
SPLAY_PAIR_NAMES = [name for name, _, _, _ in SPLAY_PAIRS]

# OSC address for the raw slider stream (kept for glove_host.py dispatcher).
SLIDERS_OSC_ADDRESS = '/v1/animation/sliders/all'

# ---------------------------------------------------------------------------
# Per-joint calibration fallback.
# Preferred source is rwi_mobile_manipulator.config.kvn_config:KvnConfig.glove_hand_config.
# Format: joint_index -> (closed_deg, open_deg)
# ---------------------------------------------------------------------------
DEFAULT_JOINT_RANGES = {
    # Thumb
    2 : ( 85.7, 86.1), # Thumb Meta
    3 : ( 47.5, 0.0), # Thumb Prox
    4 : ( 68.1, 12.1), # Thumb Mid
    5 : ( 0.0, 0.0), # Thumb Dist
    # Index
    6 : ( 5.0, 5.0), # Index Meta
    7 : ( 89.2, 6.0), # Index Prox
    8 : ( 89.1, 0.0), # Index Mid
    9 : ( 42.6, 0.0), # Index Dist
    10 : ( 0.0, 0.0), # Index Tip
    # Middle
    11 : ( 0.0, 0.0), # Middle Meta
    12 : ( 88.8, 0.3), # Middle Prox
    13 : ( 98.7, 0.0), # Middle Mid
    14 : ( 39.5, 0.0), # Middle Dist
    15 : ( 0.0, 0.0), # Middle Tip
    # Ring
    16 : ( 10.0, 10.0), # Ring Meta
    17 : ( 89.3, 8.6), # Ring Prox
    18 : ( 99.0, 0.0), # Ring Mid
    19 : ( 49.5, 0.0), # Ring Dist
    20 : ( 0.0, 0.0), # Ring Tip
    # Pinky
    21 : ( 15.0, 15.0), # Pinky Meta
    22 : ( 94.9, 8.7), # Pinky Prox
    23 : ( 90.0, 0.0), # Pinky Mid
    24 : ( 65.3, 0.0), # Pinky Dist
    25 : ( 0.0, 0.0), # Pinky Tip
}

DEFAULT_SPLAY_PITCH_SCALES = {
'Thumb-Index': 0.1044,
'Index-Middle': 0.1000,
'Middle-Ring': 0.1000,
'Ring-Pinky': 0.3468,
}
# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def clamp(val, lo, hi):
    return min(max(val, lo), hi)


def joint_angle_deg(qw):
    return math.degrees(2 * math.acos(max(-1.0, min(1.0, abs(float(qw))))))


def quat_to_curl(idx, qw, joint_ranges=None):
    if joint_ranges is None:
        joint_ranges = DEFAULT_JOINT_RANGES
    angle_deg = joint_angle_deg(qw)
    if idx not in joint_ranges:
        return clamp(angle_deg / 90.0, 0.0, 1.0)
    closed, open_ = joint_ranges[idx]
    span = closed - open_
    if abs(span) < 1.0:
        return 0.0
    return clamp((angle_deg - open_) / span, 0.0, 1.0)


def quat_to_calibrated_curl(idx, qw, joint_ranges=None):
    """Alias for quat_to_curl; used by bridge scripts."""
    return quat_to_curl(idx, qw, joint_ranges=joint_ranges)


def has_movement_range(idx, joint_ranges=None):
    if joint_ranges is None:
        joint_ranges = DEFAULT_JOINT_RANGES
    if idx not in joint_ranges:
        return True
    closed_deg, open_deg = joint_ranges[idx]
    return abs(closed_deg - open_deg) >= 1.0


# ---------------------------------------------------------------------------
# GUI visualiser helpers
# All draw_* functions accept tkinter Canvas/Font objects; no module-level
# tkinter import so glove_utils remains importable in headless ROS nodes.
# ---------------------------------------------------------------------------

# Shared colour palette.
VIS_BG         = '#080c0c'
VIS_TRACK_FILL = '#0e1a1a'
VIS_TRACK_LINE = '#162222'
VIS_GRID_LINE  = '#1a2e2e'
VIS_TITLE_COL  = '#2a5a50'
VIS_SEG_COL    = '#1e3a34'
VIS_STATUS_BG  = '#0d1515'
VIS_STATUS_FG  = '#3a7a6a'

GRID_LINES = [0.25, 0.5, 0.75, 1.0]


def make_fonts(root):
    """Create and return (FONT_TITLE, FONT_LABEL, FONT_TINY) for a Tk root window."""
    from tkinter import font as tkfont
    return (
        tkfont.Font(root=root, family='Courier', size=11, weight='bold'),
        tkfont.Font(root=root, family='Courier', size=8,  weight='bold'),
        tkfont.Font(root=root, family='Courier', size=7),
    )


def make_glove_window(title, w, h, status_left='', status_right_text=None):
    """Create the standard glove visualiser Tk window.

    Parameters
    ----------
    title : str
        Window title bar text.
    w : int
        Canvas width in pixels.
    h : int
        Canvas height in pixels.
    status_left : str
        Initial text for the left status label.
    status_right_text : str or None
        If given, a right-side status label is added with this initial text.

    Returns
    -------
    tuple
        (root, canvas, left_var, right_var, font_title, font_label, font_tiny)
        right_var is None when status_right_text is not provided.
    """
    import tkinter as tk
    root = tk.Tk()
    root.title(title)
    root.configure(bg=VIS_BG)
    root.resizable(False, False)
    font_title, font_label, font_tiny = make_fonts(root)
    canvas = tk.Canvas(root, width=w, height=h, bg=VIS_BG, highlightthickness=0)
    canvas.pack()
    status_frame = tk.Frame(root, bg=VIS_STATUS_BG, height=28)
    status_frame.pack(fill='x')
    left_var = tk.StringVar(value=status_left)
    tk.Label(status_frame, textvariable=left_var, font=font_tiny,
             fg=VIS_STATUS_FG, bg=VIS_STATUS_BG, anchor='w', padx=8).pack(side='left')
    right_var = None
    if status_right_text is not None:
        right_var = tk.StringVar(value=status_right_text)
        tk.Label(status_frame, textvariable=right_var, font=font_tiny,
                 fg='#5ce07a', bg=VIS_STATUS_BG, padx=8).pack(side='right')
    return root, canvas, left_var, right_var, font_title, font_label, font_tiny


def draw_glove_header(canvas, w, title_text, subtitle, subtitle_colour, margin_l,
                      font_title, font_tiny):
    """Draw the standard glove visualiser header: title, subtitle, divider line.

    Parameters
    ----------
    canvas : tkinter.Canvas
    w : int
        Canvas width in pixels.
    title_text : str
        Primary title shown at y=18.
    subtitle : str
        Secondary line shown at y=34 (e.g. glove name or connection status).
    subtitle_colour : str
        Hex colour string for the subtitle text.
    margin_l : int
        Horizontal inset in pixels for the divider line endpoints.
    font_title : tkinter.font.Font
    font_tiny : tkinter.font.Font
    """
    canvas.create_text(w // 2, 18, text=title_text, fill=VIS_TITLE_COL,
                       font=font_title, anchor='center')
    canvas.create_text(w // 2, 34, text=subtitle, fill=subtitle_colour,
                       font=font_tiny, anchor='center')
    canvas.create_line(margin_l, 46, w - margin_l, 46, fill='#0e2020', width=1)


def build_seg_rects(finger_defs, margin_l, finger_w, finger_gap, seg_h, seg_gap, base_y,
                    max_rows=None):
    """Build the (finger_idx, segment_idx) -> (x1, y1, x2, y2) rect dict.

    Parameters
    ----------
    finger_defs : dict
        Ordered dict of finger name -> list of joint indices (e.g. FINGER_DEFS).
    margin_l : int
        Left margin in pixels.
    finger_w : int
        Width of each finger column in pixels.
    finger_gap : int
        Gap between finger columns in pixels.
    seg_h : int
        Height of each segment bar in pixels.
    seg_gap : int
        Gap between segment bars in pixels.
    base_y : int
        Y coordinate of the bottom of the lowest segment bar.
    max_rows : int or None
        If given, every finger gets this many rows (uniform grid).
        If None, each finger gets only as many rows as it has joints.

    Returns
    -------
    dict
        Maps (finger_idx, segment_idx) to (x1, y1, x2, y2) pixel tuples.
    """
    rects = {}
    for fi, (fname, indices) in enumerate(finger_defs.items()):
        bx = margin_l + fi * (finger_w + finger_gap)
        rows = max_rows if max_rows is not None else len(indices)
        for ji in range(rows):
            y2 = base_y - ji * (seg_h + seg_gap)
            y1 = y2 - seg_h
            rects[(fi, ji)] = (bx, y1, bx + finger_w, y2)
    return rects


def draw_finger_grid(canvas, seg_rects, finger_defs, max_rows=None, grid_lines=None):
    """Draw background track rectangles and horizontal grid lines for all finger segments.

    Parameters
    ----------
    canvas : tkinter.Canvas
        Canvas to draw on.
    seg_rects : dict
        Rect dict from build_seg_rects.
    finger_defs : dict
        FINGER_DEFS (ordered finger name -> index list).
    max_rows : int or None
        If given, draw this many rows per finger (uniform). Otherwise per-finger count.
    grid_lines : list or None
        Fractional heights at which to draw horizontal grid lines. Defaults to GRID_LINES.
    """
    if grid_lines is None:
        grid_lines = GRID_LINES
    for fi, (fname, indices) in enumerate(finger_defs.items()):
        rows = max_rows if max_rows is not None else len(indices)
        for ji in range(rows):
            if (fi, ji) not in seg_rects:
                continue
            x1, y1, x2, y2 = seg_rects[(fi, ji)]
            canvas.create_rectangle(x1, y1, x2, y2,
                                    fill=VIS_TRACK_FILL, outline=VIS_TRACK_LINE, width=1)
            for g in grid_lines:
                gy = y2 - int((y2 - y1) * g)
                canvas.create_line(x1, gy, x2, gy, fill=VIS_GRID_LINE, width=1)


def draw_finger_bars(canvas, seg_rects, finger_defs, joints, joint_ranges,
                     finger_colors, font_tiny, max_rows=None):
    """Draw filled curl bars and degree labels for all finger segments.

    Parameters
    ----------
    canvas : tkinter.Canvas
    seg_rects : dict
    finger_defs : dict
    joints : dict
        Live joint data keyed by glove joint index.
    joint_ranges : dict
        Per-joint calibration ranges (closed_deg, open_deg).
    finger_colors : dict
        Finger name -> hex colour string.
    font_tiny : tkinter.font.Font
    max_rows : int or None
        If given, draw this many rows per finger; rows beyond the actual finger
        joint count are rendered as inactive placeholders ('--').
    """
    for fi, (fname, indices) in enumerate(finger_defs.items()):
        color = finger_colors[fname]
        rows = max_rows if max_rows is not None else len(indices)
        for ji in range(rows):
            if (fi, ji) not in seg_rects:
                continue
            x1, y1, x2, y2 = seg_rects[(fi, ji)]
            if ji >= len(indices):
                canvas.create_text((x1 + x2) // 2, (y1 + y2) // 2,
                                   text='--', fill='#22413c', font=font_tiny)
                continue
            idx = indices[ji]
            if idx not in joints:
                continue
            qw = joints[idx][6]
            curl = quat_to_curl(idx, qw, joint_ranges)
            deg = joint_angle_deg(qw)
            closed, open_ = joint_ranges.get(idx, (0.0, 0.0))
            no_movement = abs(closed - open_) < 1.0
            fill_y = y2 - int((y2 - y1) * curl)
            if curl > 0.02 and not no_movement:
                canvas.create_rectangle(x1 + 1, fill_y, x2 - 1, y2,
                                        fill=color, outline='', width=0)
                canvas.create_line(x1 + 1, fill_y, x2 - 1, fill_y,
                                   fill='#ffffff', width=1)
            label_color = VIS_TITLE_COL if no_movement else (
                '#ffffff' if curl > 0.3 else VIS_STATUS_FG)
            canvas.create_text((x1 + x2) // 2, (y1 + y2) // 2,
                               text='--' if no_movement else f'{deg:.0f}\u00b0',
                               fill=label_color, font=font_tiny)


def draw_finger_labels(canvas, finger_defs, finger_colors, margin_l, finger_w,
                       finger_gap, label_y, font_label):
    """Draw the finger name labels below the bar columns.

    Parameters
    ----------
    canvas : tkinter.Canvas
    finger_defs : dict
    finger_colors : dict
    margin_l : int
    finger_w : int
    finger_gap : int
    label_y : int
        Y coordinate of the label text.
    font_label : tkinter.font.Font
    """
    for fi, fname in enumerate(finger_defs):
        bx = margin_l + fi * (finger_w + finger_gap)
        canvas.create_text(bx + finger_w // 2, label_y, text=fname.upper(),
                           fill=finger_colors[fname], font=font_label, anchor='center')


def draw_seg_labels(canvas, seg_rects, seg_labels, margin_l, font_tiny, x_offset=4):
    """Draw segment labels on the left side of the visualiser.

    Parameters
    ----------
    canvas : tkinter.Canvas
    seg_rects : dict
    seg_labels : list[str]
        Labels per segment row (e.g. SEG_LABELS).
    margin_l : int
    font_tiny : tkinter.font.Font
    x_offset : int
        Pixels to the left of margin_l to place the label. Default 4.
    """
    for ji, seg_name in enumerate(seg_labels):
        if (0, ji) not in seg_rects:
            continue
        x1, y1, x2, y2 = seg_rects[(0, ji)]
        canvas.create_text(margin_l - x_offset, (y1 + y2) // 2,
                           text=seg_name, fill=VIS_SEG_COL, font=font_tiny, anchor='e')


def draw_splay_summary(canvas, rect, splay_pairs, splay_levels, splay_values,
                       font_label, font_tiny):
    """Draw the splay (finger spread) summary panel.

    Parameters
    ----------
    canvas : tkinter.Canvas
    rect : tuple
        (x1, y1, x2, y2) bounding box for the panel.
    splay_pairs : list
        SPLAY_PAIRS list of (name, left_idx, right_idx, colour).
    splay_levels : dict
        name -> normalised splay level [0, 1] for bar fill.
    splay_values : dict
        name -> raw splay angle in radians for degree display.
    font_label : tkinter.font.Font
    font_tiny : tkinter.font.Font
    """
    x1, y1, x2, y2 = rect
    canvas.create_rectangle(x1, y1, x2, y2, fill='#0b1212', outline='#183030', width=1)
    canvas.create_text(x1 + 18, y1 + 16, text='Finger Spread',
                       fill='#88b8aa', font=font_label, anchor='w')
    gap_w = (x2 - x1 - 20 - 12 * (len(splay_pairs) - 1)) / len(splay_pairs)
    for column, (name, _left, _right, color) in enumerate(splay_pairs):
        gx1 = x1 + 10 + column * (gap_w + 12)
        gx2 = gx1 + gap_w
        canvas.create_rectangle(gx1, y1 + 22, gx2, y2 - 10,
                                 fill='#101818', outline='#172a2a', width=1)
        canvas.create_text(gx1 + 10, y1 + 36, text=name.upper(),
                           fill=color, font=font_tiny, anchor='w')
        bx1 = gx1 + 10
        bx2 = gx2 - 58
        by1 = y1 + 48
        by2 = y2 - 16
        canvas.create_rectangle(bx1, by1, bx2, by2,
                                 fill='#0c1414', outline='#152323', width=1)
        level = splay_levels.get(name, 0.0)
        fill_x = bx1 + (bx2 - bx1) * level
        canvas.create_rectangle(bx1 + 1, by1 + 1, fill_x, by2 - 1,
                                 fill=color, outline='')
        gap_value = splay_values.get(name, 0.0)
        canvas.create_text(gx2 - 10, (by1 + by2) / 2,
                           text=f'{gap_value * 100:.0f}%',
                           fill='#c7d7d1', font=font_tiny, anchor='e')


def parse_ssjt_packet(data: bytes) -> dict:
    """Parse a SSJT UDP packet from glove_host.py into a joint dict.

    Parameters
    ----------
    data : bytes
        Raw UDP packet bytes.

    Returns
    -------
    dict
        Maps joint index (int) to (x, y, z, qx, qy, qz, qw) float tuples.
        Returns an empty dict if the packet is invalid.
        Quaternion and position values are unpacked as 32-bit floats (IEEE 754
        single precision), matching the SSJT wire format.
    """
    import struct
    if len(data) < 6:
        return {}
    try:
        magic, num = struct.unpack_from('!4sH', data, 0)
    except struct.error:
        return {}
    if magic != b'SSJT':
        return {}
    joints = {}
    offset = 6
    for _ in range(num):
        if offset + 29 > len(data):
            break
        try:
            idx, x, y, z, qx, qy, qz, qw = struct.unpack_from('!B7f', data, offset)
        except struct.error:
            break
        joints[idx] = (x, y, z, qx, qy, qz, qw)
        offset += 29
    return joints


def parse_sssp_section(data: bytes) -> dict:
    """Parse the SSSP splay section appended after SSJT joint data.

    glove_host.py appends a pre-computed, normalised splay block after the
    SSJT joint records.  The visualiser uses this as its primary splay source.

    Parameters
    ----------
    data : bytes
        Raw UDP packet bytes (same buffer as parse_ssjt_packet).

    Returns
    -------
    dict
        Maps splay pair name (e.g. ``'Thumb-Index'``) to a normalised float
        in [0, 1].  Returns an empty dict if no SSSP section is present.
    """
    import struct
    if len(data) < 6:
        return {}
    try:
        magic, num = struct.unpack_from('!4sH', data, 0)
    except struct.error:
        return {}
    if magic != b'SSJT':
        return {}

    sssp_offset = 6 + num * 29
    if sssp_offset + 5 > len(data):
        return {}
    if data[sssp_offset:sssp_offset + 4] != b'SSSP':
        return {}

    pair_count = data[sssp_offset + 4]
    offset = sssp_offset + 5
    splay = {}
    for _ in range(pair_count):
        if offset + 5 > len(data):
            break
        try:
            pair_id, pair_val = struct.unpack_from('!Bf', data, offset)
        except struct.error:
            break
        offset += 5
        if pair_id < len(SPLAY_PAIR_NAMES):
            splay[SPLAY_PAIR_NAMES[pair_id]] = float(pair_val)
    return splay


# ---------------------------------------------------------------------------
# MCP-pitch splay — preferred approach for StretchSense Reality Glove.
#
# StretchSense metacarpal quaternions (joints 6, 11, 16, 21) are set to
# identity for index–pinky by the StretchSense solver.  Finger splay
# (abduction/adduction) is encoded as Y-axis rotation (pitch) at the MCP
# (proximal phalanx) joints in OpenXR convention (+Z toward fingertip,
# +Y dorsal).
# ---------------------------------------------------------------------------

# Proximal phalanx (MCP) joint indices — OpenXR joint numbering.
MCP_JOINTS = [3, 7, 12, 17, 22]  # thumb, index, middle, ring, pinky MCP

# Full-spread pitch difference (radians) per adjacent pair — 100% splay level.
# Run glove_calibrate.py to obtain hardware-specific values.
DEFAULT_SPLAY_PITCH_SCALES = {
    'Thumb-Index': 0.1928,
    'Index-Middle': 0.1106,
    'Middle-Ring': 0.1000,
    'Ring-Pinky': 0.4291,
}


def mcp_pitch(joints, idx):
    """Y-axis rotation (radians) of a joint's quaternion — encodes abduction."""
    if idx not in joints:
        return 0.0
    qx, qy, qz, qw = joints[idx][3:7]
    return math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))


def splay_value(joints, left_idx, right_idx):
    """Signed pitch difference (radians) between two adjacent MCP joints.

    Parameters
    ----------
    joints : dict
        Joint data keyed by index, values (x, y, z, qx, qy, qz, qw).
    left_idx : int
        Glove joint index for the left (lower-numbered) finger.
    right_idx : int
        Glove joint index for the right (higher-numbered) finger.

    Returns
    -------
    float
        Signed Y-axis pitch difference in radians (right pitch minus left pitch).
    """
    return mcp_pitch(joints, right_idx) - mcp_pitch(joints, left_idx)


def splay_value_from_position(joints, left_idx, right_idx,
                               ref_idx=None,
                               closed_dist=None, open_dist=None):
    """Splay (abduction) from MCP joint positions — robust when quaternions are unreliable.

    Uses the angle subtended at a palm reference point by the two MCP joints.
    Falls back to raw x-axis difference when no reference is available.

    Parameters
    ----------
    joints : dict
        Joint data keyed by index, values (x, y, z, qx, qy, qz, qw).
    left_idx : int
        Glove joint index for the left (lower-numbered) finger MCP.
    right_idx : int
        Glove joint index for the right (higher-numbered) finger MCP.
    ref_idx : int or None
        Optional palm/wrist joint index to use as angle vertex.
        Defaults to joint 0 (wrist) if available.
    closed_dist : float or None
        Expected MCP-MCP distance (mm) when hand is closed (fingers together).
        Auto-calibrated on first packet if None.
    open_dist : float or None
        Expected MCP-MCP distance (mm) when hand is fully spread.
        Defaults to 60 mm if None.

    Returns
    -------
    float
        Signed splay value in radians (positive = spread apart).
    """
    if left_idx not in joints or right_idx not in joints:
        return 0.0

    lx, ly, lz = joints[left_idx][0], joints[left_idx][1], joints[left_idx][2]
    rx, ry, rz = joints[right_idx][0], joints[right_idx][1], joints[right_idx][2]

    # Signed x-axis difference (thumb is typically to the "left" in glove coords)
    dx = rx - lx
    dy = ry - ly

    if ref_idx is None:
        # Try wrist (joint 0) as reference for angle calculation
        ref_idx = 0 if 0 in joints else None

    if ref_idx is not None and ref_idx in joints:
        rfx, rfy, _ = joints[ref_idx][0], joints[ref_idx][1], joints[ref_idx][2]
        # Vectors from reference to each MCP
        vlx, vly = lx - rfx, ly - rfy
        vr_x, vr_y = rx - rfx, ry - rfy
        # Signed angle between the two vectors (2D cross product / dot product)
        cross = vlx * vr_y - vly * vr_x
        dot = vlx * vr_x + vly * vr_y
        if abs(dot) < 1e-6 and abs(cross) < 1e-6:
            return 0.0
        return math.atan2(cross, dot)
    else:
        # Fallback: raw x-axis difference, scaled to approximate radians
        # Typical glove MCP spread is ~20-80 mm, mapped to ~0-1 rad
        return dx / 80.0


def splay_from_mcp_pitch(joints, scales=None):
    """Derive splay levels from pitch difference between adjacent MCP joints.

    Parameters
    ----------
    joints : dict
        Joint data keyed by index, values (x, y, z, qx, qy, qz, qw).
    scales : dict or None
        Per-pair full-spread pitch difference in radians.
        Defaults to DEFAULT_SPLAY_PITCH_SCALES.

    Returns
    -------
    dict
        Pair name -> normalised splay level [0, 1].
    """
    if scales is None:
        scales = DEFAULT_SPLAY_PITCH_SCALES
    pitches = [mcp_pitch(joints, idx) for idx in MCP_JOINTS]
    levels = {}
    for k, (name, *_) in enumerate(SPLAY_PAIRS):
        diff = abs(pitches[k + 1] - pitches[k])
        levels[name] = min(1.0, diff / max(1e-6, scales.get(name, 0.5)))
    return levels


def mix_colour(base_hex, ratio):
    ratio = max(0.0, min(1.0, ratio))
    red = int(base_hex[1:3], 16)
    green = int(base_hex[3:5], 16)
    blue = int(base_hex[5:7], 16)
    red = int(20 + red * ratio)
    green = int(20 + green * ratio)
    blue = int(20 + blue * ratio)
    return f'#{red:02x}{green:02x}{blue:02x}'


def mean_curl(joints, indices, joint_ranges=None):
    if joint_ranges is None:
        joint_ranges = DEFAULT_JOINT_RANGES
    vals = []
    for idx in indices:
        if not has_movement_range(idx, joint_ranges):
            continue
        if idx in joints:
            vals.append(quat_to_calibrated_curl(idx, joints[idx][6], joint_ranges))
    if not vals:
        return 0.0
    return sum(vals) / float(len(vals))


def tip_curl(joints, indices, joint_ranges=None):
    if joint_ranges is None:
        joint_ranges = DEFAULT_JOINT_RANGES
    for idx in reversed(indices):
        if not has_movement_range(idx, joint_ranges):
            continue
        if idx in joints:
            return quat_to_calibrated_curl(idx, joints[idx][6], joint_ranges)
    return 0.0


def fused_curl(joints, indices, joint_ranges=None):
    return max(mean_curl(joints, indices, joint_ranges),
               tip_curl(joints, indices, joint_ranges))
