#!/usr/bin/env python3
# Copyright 2024 Commonwealth Scientific and Industrial Research Organisation (CSIRO)
# ABN 41 687 119 230
#
# All Rights Reserved
"""
glove_host.py -- StretchSense Reality Glove host bridge.

Runs on the Windows machine with XR Train in OpenXR mode.

Usage:
    python glove_host.py
    python glove_host.py --viz
    python glove_host.py --forward-ip 192.168.1.50
    python glove_host.py --viz --forward-ip 192.168.1.50 --forward-port 9500

To recalibrate range of motion, run glove_calibrate.py and paste the
printed block directly over DEFAULT_JOINT_RANGES and DEFAULT_SPLAY_PITCH_SCALES
in glove_utils.py.
"""

import argparse
import socket
import struct
import threading
import time

from pythonosc import dispatcher, osc_server, udp_client

from glove_utils import (
    FINGER_DEFS, FINGER_COLORS, SEG_LABELS,
    DEFAULT_JOINT_RANGES as JOINT_RANGES,
    SPLAY_PAIRS, SPLAY_PAIR_NAMES,
    SLIDERS_OSC_ADDRESS,
    splay_from_mcp_pitch,
    VIS_SEG_COL,
    make_glove_window, build_seg_rects, draw_glove_header,
    draw_finger_grid, draw_finger_bars, draw_finger_labels, draw_seg_labels,
    draw_splay_summary,
)

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='StretchSense glove host bridge')
parser.add_argument('--listen-port',  type=int, default=9002,
                    help='OSC port XR Train sends to (9002=OpenXR default)')
parser.add_argument('--xrtrain-port', type=int, default=9003)
parser.add_argument('--viz',          action='store_true')
parser.add_argument('--forward-ip',   type=str, default=None)
parser.add_argument('--forward-port', type=int, default=9500)
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Finger / joint layout and per-joint calibration are imported from glove_utils.

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
latest_joints = {}
latest_sliders = []
state_lock = threading.Lock()
glove_name = ['--']
frame_counter = [0]
fps_val = [0.0]

# ---------------------------------------------------------------------------
# UDP forwarding
# ---------------------------------------------------------------------------
fwd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def forward_joints(joints):
    """Forward OpenXR joint data as SSJT packet with appended SSSP splay section.

    The SSSP section carries pre-computed normalised splay values (0-1) for
    each adjacent finger pair, matching what the visualiser displays.  Bridge
    nodes (e.g. glove_to_dex3_hand) use this for thumb abduction instead of
    attempting to derive splay from raw MCP quaternions, which are unreliable
    on StretchSense gloves.
    """
    if not args.forward_ip:
        return
    try:
        buf = struct.pack('!4sH', b'SSJT', len(joints))
        for idx, vals in sorted(joints.items()):
            buf += struct.pack('!B7f', idx, *vals)

        # Append SSSP splay section so downstream bridge nodes can read it.
        splay = splay_from_mcp_pitch(joints)
        if splay:
            pairs = [(i, splay[name])
                     for i, name in enumerate(SPLAY_PAIR_NAMES)
                     if name in splay]
            buf += struct.pack('!4sB', b'SSSP', len(pairs))
            for pair_id, val in pairs:
                buf += struct.pack('!Bf', pair_id, val)

        fwd_sock.sendto(buf, (args.forward_ip, args.forward_port))
    except Exception:
        pass

# ---------------------------------------------------------------------------
# OSC handler
# ---------------------------------------------------------------------------


def on_kinematic(address, *osc_args):
    if len(osc_args) > 4 and isinstance(osc_args[4], str):
        glove_name[0] = osc_args[4]
    floats = [a for a in osc_args[5:] if isinstance(a, (int, float))]
    joints = {}
    for i in range(len(floats) // 7):
        b = i * 7
        joints[i] = tuple(floats[b:b+7])
    with state_lock:
        latest_joints.clear()
        latest_joints.update(joints)
    frame_counter[0] += 1
    forward_joints(joints)


def on_sliders(address, *osc_args):
    floats = [a for a in osc_args[5:] if isinstance(a, (int, float))]
    with state_lock:
        latest_sliders.clear()
        latest_sliders.extend(floats)


def start_osc():
    d = dispatcher.Dispatcher()
    d.map('/v1/animation/kinematic/all', on_kinematic)
    d.map(SLIDERS_OSC_ADDRESS, on_sliders)
    d.set_default_handler(lambda *a: None)
    srv = osc_server.ThreadingOSCUDPServer(('0.0.0.0', args.listen_port), d)
    srv.serve_forever()


threading.Thread(target=start_osc, daemon=True).start()


def trigger_loop():
    time.sleep(0.4)
    c = udp_client.SimpleUDPClient('127.0.0.1', args.xrtrain_port)
    while True:
        for addr in ['/subscribe', '/connect', '/start', '/stretchsense/start']:
            c.send_message(addr, args.listen_port)
        time.sleep(5)


threading.Thread(target=trigger_loop, daemon=True).start()

print(f'[glove_host] OSC listening on :{args.listen_port}')
if args.forward_ip:
    print(f'[glove_host] Forwarding -> {args.forward_ip}:{args.forward_port}')

if not args.viz:
    print('[glove_host] Headless mode. Ctrl+C to stop.')
    while True:
        time.sleep(2)
        with state_lock:
            n = len(latest_joints)
        print(
            f'  joints:{n}  frames:{frame_counter[0]}  glove:{glove_name[0]}')
        frame_counter[0] = 0

# ---------------------------------------------------------------------------
# Visualiser
# ---------------------------------------------------------------------------

W, H = 620, 760
root, canvas, status_var, _, FONT_TITLE, FONT_LABEL, FONT_TINY = make_glove_window(
    'StretchSense Glove Monitor', W, H,
    status_left='waiting for glove data...',
    status_right_text=(
        f'FWD -> {args.forward_ip}:{args.forward_port}' if args.forward_ip else None),
)

MARGIN_L = 50
FINGER_W = 84
FINGER_GAP = 14
SEG_H = 72
SEG_GAP = 8
BASE_Y = 500
LABEL_Y = 522
SPLAY_RECT = (44, 538, W - 44, 710)

seg_rects = build_seg_rects(FINGER_DEFS, MARGIN_L, FINGER_W, FINGER_GAP, SEG_H, SEG_GAP, BASE_Y)

last_fps_time = [time.time()]


def draw():
    canvas.delete('all')
    with state_lock:
        joints = dict(latest_joints)

    draw_finger_grid(canvas, seg_rects, FINGER_DEFS)
    draw_glove_header(canvas, W, 'STRETCHSENSE REALITY GLOVE',
                      glove_name[0], VIS_SEG_COL, MARGIN_L, FONT_TITLE, FONT_TINY)

    if not joints:
        canvas.create_text(W // 2, H // 2,
                           text='NO SIGNAL\nstart XR Train in OpenSDK mode',
                           fill='#1a3a34', font=FONT_LABEL, justify='center')
        root.after(16, draw)
        return

    draw_finger_bars(canvas, seg_rects, FINGER_DEFS, joints, JOINT_RANGES, FINGER_COLORS, FONT_TINY)
    draw_finger_labels(canvas, FINGER_DEFS, FINGER_COLORS, MARGIN_L, FINGER_W, FINGER_GAP, LABEL_Y, FONT_LABEL)

    draw_seg_labels(canvas, seg_rects, SEG_LABELS, MARGIN_L, FONT_TINY)

    splay_levels = splay_from_mcp_pitch(joints)
    draw_splay_summary(canvas, SPLAY_RECT, SPLAY_PAIRS, splay_levels, splay_levels,
                       FONT_LABEL, FONT_TINY)

    now = time.time()
    elapsed = now - last_fps_time[0]
    if elapsed >= 1.0:
        fps_val[0] = frame_counter[0] / elapsed
        frame_counter[0] = 0
        last_fps_time[0] = now

    status_var.set(
        f'joints: {len(joints)}/26   fps: {fps_val[0]:.0f}   '
        f'glove: {glove_name[0]}'
        + (f'   fwd -> {args.forward_ip}:{args.forward_port}'
           if args.forward_ip else '')
    )

    root.after(16, draw)


root.after(600, draw)
root.mainloop()
