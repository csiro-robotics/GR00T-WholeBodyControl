#!/usr/bin/env python3
# Copyright 2024 Commonwealth Scientific and Industrial Research Organisation (CSIRO)
# ABN 41 687 119 230
#
# All Rights Reserved
"""
calibrate_range.py -- find per-joint min/max angles for each finger.

Run this on the Windows machine with XR Train in OpenXR mode.

Instructions:
  1. Make a FIST (fully closed) -- press ENTER
  2. Open to FLAT PALM (fully open) -- press ENTER
  3. Spread fingers WIDE (maximum splay) -- press ENTER
  4. Copy the printed dicts into glove_utils.py
"""

import math
import threading
import time

from pythonosc import dispatcher, osc_server, udp_client

from glove_utils import FINGER_DEFS, SEG_LABELS, MCP_JOINTS, SPLAY_PAIRS, mcp_pitch

latest_joints = {}
state_lock = threading.Lock()


def on_kinematic(address, *osc_args):
    floats = [a for a in osc_args[5:] if isinstance(a, (int, float))]
    joints = {}
    for i in range(len(floats) // 7):
        b = i * 7
        joints[i] = tuple(floats[b:b+7])
    with state_lock:
        latest_joints.clear()
        latest_joints.update(joints)


def start_osc():
    d = dispatcher.Dispatcher()
    d.map('/v1/animation/kinematic/all', on_kinematic)
    d.set_default_handler(lambda *a: None)
    srv = osc_server.ThreadingOSCUDPServer(('0.0.0.0', 9002), d)
    srv.serve_forever()


threading.Thread(target=start_osc, daemon=True).start()
time.sleep(0.3)
c = udp_client.SimpleUDPClient('127.0.0.1', 9003)
c.send_message('/start', 9002)
time.sleep(0.5)


def snapshot(n=20):
    """Average n frames for a stable reading (qw only)."""
    readings = []
    for _ in range(n):
        with state_lock:
            j = dict(latest_joints)
        readings.append(j)
        time.sleep(0.05)
    avg = {}
    for idx in readings[0]:
        qws = [r[idx][6] for r in readings if idx in r]
        avg[idx] = sum(qws) / len(qws)
    return avg


def snapshot_full(n=20):
    """Average n frames for a stable reading, returning full 7-tuple per joint."""
    readings = []
    for _ in range(n):
        with state_lock:
            j = dict(latest_joints)
        readings.append(j)
        time.sleep(0.05)
    avg = {}
    for idx in readings[0]:
        frames = [r[idx] for r in readings if idx in r]
        avg[idx] = tuple(sum(f[k] for f in frames) / len(frames) for k in range(7))
    return avg


def to_degrees(snap):
    return {idx: math.degrees(2 * math.acos(max(-1.0, min(1.0, abs(float(qw))))))
            for idx, qw in snap.items()}


print('\n=== StretchSense Range of Motion Calibration ===\n')
print('Make sure XR Train is running in OpenXR mode (port 9002).\n')

input('Make a FIST (fully closed), hold it, then press ENTER...')
closed_deg = to_degrees(snapshot())
print('  Closed position recorded.\n')

input('Open to FLAT PALM (fully open), hold it, then press ENTER...')
open_deg = to_degrees(snapshot())
print('  Open position recorded.\n')

# Print human-readable curl table
print(f'\n{"Finger":<8} {"Joint":<5} {"Closed":>8} {"Open":>8}')
print('-' * 35)
for fname, indices in FINGER_DEFS.items():
    for ji, idx in enumerate(indices):
        cd = closed_deg.get(idx, 0.0)
        od = open_deg.get(idx, 0.0)
        print(f'{fname:<8} {SEG_LABELS[ji]:<5} {cd:>7.1f}° {od:>7.1f}°')
    print()

# ---------------------------------------------------------------------------
# Splay calibration — MCP proximal phalanx pitch (Y-axis rotation)
# ---------------------------------------------------------------------------
print('=== Splay Calibration ===')
print('Uses MCP joint pitch (Y-rotation) to measure abduction/adduction.\n')

input('Hold fingers TOGETHER (no spread), then press ENTER...')
together_joints = snapshot_full()
print('  Together position recorded.\n')

input('Spread fingers WIDE (maximum splay), then press ENTER...')
spread_joints = snapshot_full()
print('  Spread position recorded.\n')

print(f'{"Pair":<16} {"Together":>10} {"Spread":>10} {"Scale (rad)":>12}')
print('-' * 54)
splay_scales = {}
for k, (name, *_) in enumerate(SPLAY_PAIRS):
    p_tog = abs(
        mcp_pitch(together_joints, MCP_JOINTS[k + 1])
        - mcp_pitch(together_joints, MCP_JOINTS[k])
    )
    p_spr = abs(
        mcp_pitch(spread_joints, MCP_JOINTS[k + 1])
        - mcp_pitch(spread_joints, MCP_JOINTS[k])
    )
    # Scale = max spread angle; floor at 0.1 rad to avoid divide-by-zero.
    scale = max(p_spr, 0.10)
    splay_scales[name] = scale
    print(f'{name:<16} {math.degrees(p_tog):>9.1f}°  {math.degrees(p_spr):>9.1f}°  {scale:>11.4f}')

# ---------------------------------------------------------------------------
# Combined paste block — copy everything below into glove_utils.py
# ---------------------------------------------------------------------------
print('\n\n=== Paste this block into glove_utils.py ===\n')
print('DEFAULT_JOINT_RANGES = {')
for fname, indices in FINGER_DEFS.items():
    print(f'    # {fname}')
    for ji, idx in enumerate(indices):
        cd = closed_deg.get(idx, 0.0)
        od = open_deg.get(idx, 0.0)
        print(f'    {idx:<3}: ({cd:>6.1f}, {od:>6.1f}),  # {fname} {SEG_LABELS[ji]}')
print('}\n')

print('DEFAULT_SPLAY_PITCH_SCALES = {')
for name, scale in splay_scales.items():
    print(f'    {name!r}: {scale:.4f},')
print('}')
