#!/usr/bin/env python3
# Copyright 2024 Commonwealth Scientific and Industrial Research Organisation (CSIRO)
# ABN 41 687 119 230
#
# All Rights Reserved
"""
glove_client.py -- StretchSense glove remote viewer.

Runs on any machine (e.g. Ubuntu) on the same network.
Receives forwarded joint data from glove_host.py.

Usage:
    python glove_client.py --host-ip 192.168.1.100
    python glove_client.py --host-ip 192.168.1.100 --port 9500

To recalibrate range of motion, run calibrate_range.py on the Windows machine
and paste the JOINT_RANGES dict output directly over the one below.
"""

import argparse
import socket
import struct
import threading
import time

from glove_utils import (
    DEFAULT_JOINT_RANGES,
    FINGER_DEFS,
    FINGER_COLORS,
    SEG_LABELS,
    SPLAY_PAIRS,
    SPLAY_PAIR_NAMES,
    splay_from_mcp_pitch,
    make_glove_window,
    build_seg_rects,
    draw_glove_header,
    draw_finger_grid,
    draw_finger_bars,
    draw_finger_labels,
    draw_seg_labels,
    draw_splay_summary,
    parse_ssjt_packet,
)

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description='StretchSense glove remote viewer')
parser.add_argument('--port',    type=int, default=9500)
parser.add_argument('--host-ip', type=str, default=None,
                    help='Only accept packets from this IP (optional)')
parser.add_argument('--hand-type', type=str, default=None,
                    choices=['kvn', 'dex3', 'wuji'],
                    help='Hand type for calibration lookup '
                    '(kvn, dex3, wuji). Auto-detects from env if omitted.')
args = parser.parse_args()

# Load hand-specific glove calibration when available.
# Falls back to KvnConfig (historical default), then to built-in defaults.
_HAND_CONFIG_MAP = {
    'kvn':  ('rwi_mobile_manipulator.config.kvn_config',  'KvnConfig'),
    'dex3': ('rwi_mobile_manipulator.config.dex3_config', 'Dex3Config'),
    'wuji': ('rwi_mobile_manipulator.config.wuji_config', 'WujiConfig'),
}

_hand_type = args.hand_type
if _hand_type is None:
    # Auto-detect from ROBOT_NAME environment variable set by launch files.
    import os
    _env_robot = os.environ.get('ROBOT_NAME', '').lower().strip()
    _hand_type = 'dex3' if _env_robot == 'dex3' else \
                 'wuji' if _env_robot == 'wuji' else 'kvn'

JOINT_RANGES = DEFAULT_JOINT_RANGES
for _candidate in ([_hand_type] if _hand_type != 'kvn' else []) + ['kvn']:
    if _candidate in _HAND_CONFIG_MAP:
        _mod_name, _cls_name = _HAND_CONFIG_MAP[_candidate]
        try:
            _mod = __import__(_mod_name, fromlist=[_cls_name])
            _cfg = getattr(_mod, _cls_name)().glove_hand_config
            _ranges = _cfg.get('joint_ranges')
            if _ranges:
                JOINT_RANGES = dict(_ranges)
                break
        except Exception:
            continue
# Allows glove_client.py to run on non-ROS remote machines — DEFAULT_JOINT_RANGES
# is already the fallback when no config module is available.


# ---------------------------------------------------------------------------
# Hand layout
# OpenSDK emits 26 hand joints in the standard palm-wrist-finger chain order.
# ---------------------------------------------------------------------------
TOTAL_JOINTS = 26

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
latest_joints = {}
latest_splay = {}
state_lock = threading.Lock()
last_packet = [0.0]
frame_counter = [0]
fps_val = [0.0]
source_ip = ['--']

# ---------------------------------------------------------------------------
# UDP receiver
# ---------------------------------------------------------------------------


def receive_loop():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('0.0.0.0', args.port))
    sock.settimeout(1.0)
    print(f'[glove_client] Listening on :{args.port}')
    while True:
        try:
            data, addr = sock.recvfrom(4096)
            if args.host_ip and addr[0] != args.host_ip:
                continue
            if len(data) < 6:
                continue
            magic, num = struct.unpack_from('!4sH', data, 0)
            if magic != b'SSJT':
                continue
            joints = parse_ssjt_packet(data)

            sssp_offset = 6 + num * 29
            splay_from_host = {}
            if sssp_offset + 5 <= len(data) and data[sssp_offset:sssp_offset+4] == b'SSSP':
                pair_count = data[sssp_offset + 4]
                offset = sssp_offset + 5
                for _ in range(pair_count):
                    if offset + 5 > len(data):
                        break
                    pair_id, pair_val = struct.unpack_from('!Bf', data, offset)
                    offset += 5
                    if pair_id < len(SPLAY_PAIR_NAMES):
                        splay_from_host[SPLAY_PAIR_NAMES[pair_id]] = float(pair_val)

            with state_lock:
                latest_joints.clear()
                latest_joints.update(joints)
                latest_splay.clear()
                latest_splay.update(splay_from_host)
            last_packet[0] = time.time()
            frame_counter[0] += 1
            source_ip[0] = addr[0]
        except socket.timeout:
            pass
        except Exception:
            pass


threading.Thread(target=receive_loop, daemon=True).start()

# ---------------------------------------------------------------------------
# Visualiser
# ---------------------------------------------------------------------------
W, H = 660, 760
root, canvas, status_var, conn_var, FONT_TITLE, FONT_LABEL, FONT_TINY = make_glove_window(
    'StretchSense Glove Client', W, H,
    status_left=f'waiting on :{args.port}...',
    status_right_text='NO SIGNAL',
)

MARGIN_L = 48
FINGER_W = 104
FINGER_GAP = 14
SEG_H = 66
SEG_GAP = 8
BASE_Y = 525
LABEL_Y = 548

SPLAY_RECT = (44, 575, W - 44, 718)
MAX_ROWS = 5

seg_rects = build_seg_rects(FINGER_DEFS, MARGIN_L, FINGER_W, FINGER_GAP, SEG_H, SEG_GAP, BASE_Y, max_rows=MAX_ROWS)

last_fps_time = [time.time()]


def draw():
    canvas.delete('all')
    with state_lock:
        joints = dict(latest_joints)
        splay_host = dict(latest_splay)
    if splay_host:
        # Host sends pre-normalised MCP-pitch splay values (0-1); use directly.
        splay_levels = {
            name: max(0.0, min(1.0, splay_host.get(name, 0.0)))
            for name in SPLAY_PAIR_NAMES
        }
    else:
        # Fallback: derive locally from MCP proximal phalanx quaternion pitch.
        splay_levels = splay_from_mcp_pitch(joints)

    draw_finger_grid(canvas, seg_rects, FINGER_DEFS, max_rows=MAX_ROWS)

    # Connection indicator
    age = time.time() - last_packet[0]
    if last_packet[0] == 0:
        conn_text = f'WAITING  :{args.port}'
        conn_color = '#3a4a3a'
    elif age < 1.0:
        conn_text = f'LIVE  {source_ip[0]}'
        conn_color = '#5ce07a'
    else:
        conn_text = f'STALE  {age:.0f}s'
        conn_color = '#e0a05c'

    draw_glove_header(canvas, W, 'STRETCHSENSE REALITY GLOVE',
                      conn_text, conn_color, MARGIN_L, FONT_TITLE, FONT_TINY)
    conn_var.set(conn_text)

    if not joints:
        fwd = f'--forward-ip <this ip> --forward-port {args.port}'
        canvas.create_text(W // 2, H // 2,
                           text=(f'NO SIGNAL\n\non Windows run:\n'
                                 f'python glove_host.py {fwd}'),
                           fill='#1a3a34', font=FONT_TINY, justify='center')
        root.after(16, draw)
        return

    draw_finger_bars(canvas, seg_rects, FINGER_DEFS, joints, JOINT_RANGES, FINGER_COLORS, FONT_TINY, max_rows=MAX_ROWS)
    draw_finger_labels(canvas, FINGER_DEFS, FINGER_COLORS, MARGIN_L, FINGER_W, FINGER_GAP, LABEL_Y, FONT_LABEL)

    draw_seg_labels(canvas, seg_rects, SEG_LABELS, MARGIN_L, FONT_TINY, x_offset=6)

    draw_splay_summary(canvas, SPLAY_RECT, SPLAY_PAIRS, splay_levels, splay_levels, FONT_LABEL, FONT_TINY)

    now = time.time()
    elapsed = now - last_fps_time[0]
    if elapsed >= 1.0:
        fps_val[0] = frame_counter[0] / elapsed
        frame_counter[0] = 0
        last_fps_time[0] = now

    status_var.set(
        f'joints: {len(joints)}/{TOTAL_JOINTS}   '
        f'fps: {fps_val[0]:.0f}   port: {args.port}'
    )

    root.after(16, draw)


root.after(300, draw)
root.mainloop()
