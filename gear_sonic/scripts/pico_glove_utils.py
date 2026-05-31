"""
pico_glove_utils.py

Utilities for integrating StretchSense glove data and visualization into the main server.
Extracted from pico_manager_thread_server.py for clarity and modularity.
"""

import threading
import time
import numpy as np

# These will be imported from glove_utils.py at runtime
# (do not import here to avoid circular import if used in main script)

def launch_glove_visualizer(glove_joint_data, glove_lock):
    from glove_utils import (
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
        DEFAULT_JOINT_RANGES,
    )

    W, H = 660, 760
    root, canvas, status_var, conn_var, FONT_TITLE, FONT_LABEL, FONT_TINY = make_glove_window(
        'StretchSense Glove (Integrated)', W, H,
        status_left=f'waiting for glove data...',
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
    frame_counter = [0]
    fps_val = [0.0]

    def draw():
        canvas.delete('all')
        with glove_lock:
            joints_np = glove_joint_data['joints']
        if joints_np is not None:
            joints = {i: joints_np[i] for i in range(joints_np.shape[0])}
        else:
            joints = {}
        splay_levels = {name: 0.0 for name in SPLAY_PAIR_NAMES}
        if joints:
            splay_levels = splay_from_mcp_pitch(joints)

        draw_finger_grid(canvas, seg_rects, FINGER_DEFS, max_rows=MAX_ROWS)

        if joints_np is not None:
            conn_text = f'LIVE'
            conn_color = '#5ce07a'
        else:
            conn_text = f'WAITING'
            conn_color = '#3a4a3a'

        draw_glove_header(canvas, W, 'STRETCHSENSE GLOVE (INTEGRATED)',
                          conn_text, conn_color, MARGIN_L, FONT_TITLE, FONT_TINY)
        conn_var.set(conn_text)

        if not joints:
            canvas.create_text(W // 2, H // 2,
                               text='NO GLOVE DATA',
                               fill='#1a3a34', font=FONT_TINY, justify='center')
            root.after(16, draw)
            return

        draw_finger_bars(canvas, seg_rects, FINGER_DEFS, joints, DEFAULT_JOINT_RANGES, FINGER_COLORS, FONT_TINY, max_rows=MAX_ROWS)
        draw_finger_labels(canvas, FINGER_DEFS, FINGER_COLORS, MARGIN_L, FINGER_W, FINGER_GAP, LABEL_Y, FONT_LABEL)
        draw_seg_labels(canvas, seg_rects, SEG_LABELS, MARGIN_L, FONT_TINY, x_offset=6)
        draw_splay_summary(canvas, SPLAY_RECT, SPLAY_PAIRS, splay_levels, splay_levels, FONT_LABEL, FONT_TINY)

        now = time.time()
        elapsed = now - last_fps_time[0]
        if elapsed >= 1.0:
            fps_val[0] = frame_counter[0] / elapsed
            frame_counter[0] = 0
            last_fps_time[0] = now
        frame_counter[0] += 1

        status_var.set(
            f'joints: {len(joints)}/26   fps: {fps_val[0]:.0f}'
        )
        root.after(16, draw)

    def _start_vis():
        root.after(300, draw)
        root.mainloop()
    threading.Thread(target=_start_vis, daemon=True).start()


def start_glove_udp_receiver(ip, port, glove_joint_data, glove_lock):
    import socket
    import struct
    def glove_udp_receiver():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((ip, port))
        sock.settimeout(1.0)
        print(f'[glove_receiver] Listening for glove data on {ip}:{port}')
        while True:
            try:
                data, addr = sock.recvfrom(4096)
                if len(data) == 26*7*4:
                    joints = struct.unpack('!182f', data)
                    joints_np = np.array(joints, dtype=np.float32).reshape((26,7))
                    with glove_lock:
                        glove_joint_data['joints'] = joints_np
                        glove_joint_data['timestamp'] = time.time()
            except socket.timeout:
                continue
            except Exception as e:
                print(f'[glove_receiver] Error: {e}')
                continue
    threading.Thread(target=glove_udp_receiver, daemon=True).start()
