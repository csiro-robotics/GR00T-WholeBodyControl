"""
Interactive Dex3 hand controller for the MuJoCo simulator.

Opens a matplotlib window with sliders for every hand joint (7 per hand).
Moving a slider immediately publishes a HandCmd_ message over DDS to the
running simulator.

Usage
-----
  # Both hands (default):
  python gear_sonic/scripts/control_hand_sim.py

  # Left hand only:
  python gear_sonic/scripts/control_hand_sim.py --left-only

  # Right hand only:
  python gear_sonic/scripts/control_hand_sim.py --right-only

  # Real robot (provide network interface):
  python gear_sonic/scripts/control_hand_sim.py --interface enp36s0f1

Prerequisites
-------------
  - The simulator must already be running:
      python gear_sonic/scripts/run_sim_loop.py
  - DDS domain 0 is used (matches the default sim config).
"""

import argparse
import threading
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_ as HandCmd_default
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MOTOR_NUM = 7

DOF_NAMES = [
    "thumb_spread",   # 0
    "thumb_prox",     # 1
    "thumb_dist",     # 2
    "index_prox",     # 3
    "index_dist",     # 4
    "middle_prox",    # 5
    "middle_dist",    # 6
]

# Joint limits [min, max] in radians, per side.
# Source: unitree_sdk2_python/example/g1/low_level/g1_move_hands_example.py
LIMITS = {
    "left": np.array([
        [-1.05,  1.05],   # thumb_spread
        [-0.72,  1.05],   # thumb_prox
        [ 0.00,  1.75],   # thumb_dist
        [-1.57,  0.00],   # index_prox
        [-1.75,  0.00],   # index_dist
        [-1.57,  0.00],   # middle_prox
        [-1.75,  0.00],   # middle_dist
    ]),
    "right": np.array([
        [-1.05,  1.05],   # thumb_spread
        [-1.05,  0.74],   # thumb_prox
        [-1.75,  0.00],   # thumb_dist
        [ 0.00,  1.57],   # index_prox
        [ 0.00,  1.75],   # index_dist
        [ 0.00,  1.57],   # middle_prox
        [ 0.00,  1.75],   # middle_dist
    ]),
}

# PD gains (kp per joint, kd per joint)
KP = [2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
KD = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]

# Publish rate
PUBLISH_HZ = 50


# ---------------------------------------------------------------------------
# Mode bitfield  (mirrored from HandCommandSender in command_sender.py)
# ---------------------------------------------------------------------------

def _make_mode(motor_index: int) -> int:
    """Pack motor index, status=1, timeout=1 into the mode byte."""
    status  = 0x01
    timeout = 0x01
    mode = motor_index & 0x0F
    mode |= status  << 4
    mode |= timeout << 7
    return mode


# ---------------------------------------------------------------------------
# Hand publisher helper
# ---------------------------------------------------------------------------

class HandPublisher:
    """Publishes HandCmd_ messages for one hand."""

    def __init__(self, side: str):
        self.side = side
        topic = f"rt/dex3/{side}/cmd"
        self._pub = ChannelPublisher(topic, HandCmd_)
        self._pub.Init()
        self._cmd = HandCmd_default()
        self._q = np.zeros(MOTOR_NUM)
        self._lock = threading.Lock()

    def set_q(self, q: np.ndarray):
        with self._lock:
            self._q[:] = q

    def publish(self):
        with self._lock:
            q = self._q.copy()
        for i in range(MOTOR_NUM):
            self._cmd.motor_cmd[i].mode = _make_mode(i)
            self._cmd.motor_cmd[i].q    = float(q[i])
            self._cmd.motor_cmd[i].dq   = 0.0
            self._cmd.motor_cmd[i].tau  = 0.0
            self._cmd.motor_cmd[i].kp   = KP[i]
            self._cmd.motor_cmd[i].kd   = KD[i]
        self._pub.Write(self._cmd)


# ---------------------------------------------------------------------------
# Background publish thread
# ---------------------------------------------------------------------------

class PublishLoop(threading.Thread):
    def __init__(self, publishers: list):
        super().__init__(daemon=True)
        self._pubs = publishers
        self._stop_event = threading.Event()

    def run(self):
        dt = 1.0 / PUBLISH_HZ
        while not self._stop_event.is_set():
            for p in self._pubs:
                p.publish()
            time.sleep(dt)

    def stop(self):
        self._stop_event.set()


# ---------------------------------------------------------------------------
# Matplotlib GUI
# ---------------------------------------------------------------------------

class HandControlGUI:
    # Layout constants
    _SLIDER_HEIGHT = 0.03
    _SLIDER_PAD    = 0.005
    _COL_WIDTH     = 0.38
    _COL_L_X       = 0.07
    _COL_R_X       = 0.57
    _BOTTOM_MARGIN = 0.05

    _BTN_HEIGHT    = 0.04
    _BTN_WIDTH     = 0.12

    def __init__(self, publishers: dict):
        """
        publishers : dict with keys from {'left', 'right'} → HandPublisher
        """
        self._pubs   = publishers
        self._sliders: dict[str, list[Slider]] = {}
        self._q:       dict[str, np.ndarray]   = {}

        sides = sorted(publishers.keys())  # consistent order

        # Figure height scales with number of sliders
        n_rows = MOTOR_NUM
        fig_h  = max(6, n_rows * 0.55 + 2.5)
        n_cols = len(sides)
        fig_w  = 6.0 * n_cols

        self._fig = plt.figure(figsize=(fig_w, fig_h))
        self._fig.suptitle("Dex3 Hand Sim Controller", fontsize=11, y=0.99)

        # Per-column x positions
        col_xs = {
            1: [0.15],
            2: [self._COL_L_X, self._COL_R_X],
        }[n_cols]

        for col_idx, side in enumerate(sides):
            lims = LIMITS[side]
            col_x = col_xs[col_idx]
            self._q[side] = np.zeros(MOTOR_NUM)
            self._sliders[side] = []

            # Column title
            self._fig.text(
                col_x + self._COL_WIDTH / 2, 0.96,
                f"{side.upper()} HAND",
                ha="center", va="top", fontsize=13, fontweight="bold",
            )

            # Sliders (bottom-up)
            total_h = MOTOR_NUM * (self._SLIDER_HEIGHT + self._SLIDER_PAD)
            start_y = self._BOTTOM_MARGIN + 0.06  # leave room for buttons

            for j in range(MOTOR_NUM):
                row = MOTOR_NUM - 1 - j
                y = start_y + row * (self._SLIDER_HEIGHT + self._SLIDER_PAD)
                ax_s = self._fig.add_axes(
                    [col_x, y, self._COL_WIDTH, self._SLIDER_HEIGHT]
                )
                lo, hi = float(lims[j, 0]), float(lims[j, 1])
                init    = 0.0 if lo <= 0.0 <= hi else (lo + hi) / 2.0
                slider  = Slider(
                    ax=ax_s,
                    label=f"q[{j}]  {DOF_NAMES[j]}",
                    valmin=lo,
                    valmax=hi,
                    valinit=init,
                    valfmt="%.3f rad",
                )
                slider.on_changed(self._make_callback(side, j))
                self._sliders[side].append(slider)
                # initialise publisher with zero (or mid) value
                self._q[side][j] = init

            publishers[side].set_q(self._q[side])

            # "Zero" button
            btn_x = col_x
            btn_y = self._BOTTOM_MARGIN - 0.01
            ax_btn_zero = self._fig.add_axes(
                [btn_x, btn_y, self._BTN_WIDTH, self._BTN_HEIGHT]
            )
            btn_zero = Button(ax_btn_zero, "Zero all")
            btn_zero.on_clicked(self._make_zero_cb(side))

            # "Open" button
            ax_btn_open = self._fig.add_axes(
                [btn_x + self._BTN_WIDTH + 0.01, btn_y,
                 self._BTN_WIDTH, self._BTN_HEIGHT]
            )
            btn_open = Button(ax_btn_open, "Open hand")
            btn_open.on_clicked(self._make_open_cb(side))

            # "Close" button
            ax_btn_close = self._fig.add_axes(
                [btn_x + 2 * (self._BTN_WIDTH + 0.01), btn_y,
                 self._BTN_WIDTH, self._BTN_HEIGHT]
            )
            btn_close = Button(ax_btn_close, "Close hand")
            btn_close.on_clicked(self._make_close_cb(side))

        plt.subplots_adjust(left=0.05, right=0.97, top=0.92, bottom=0.12)

    # ------------------------------------------------------------------
    # Slider / button callbacks
    # ------------------------------------------------------------------

    def _make_callback(self, side: str, j: int):
        def _cb(val):
            self._q[side][j] = val
            self._pubs[side].set_q(self._q[side])
        return _cb

    def _make_zero_cb(self, side: str):
        def _cb(event):
            lims = LIMITS[side]
            for j, slider in enumerate(self._sliders[side]):
                lo, hi = lims[j]
                v = 0.0 if lo <= 0.0 <= hi else (lo + hi) / 2.0
                slider.set_val(v)
        return _cb

    def _make_open_cb(self, side: str):
        """Move all finger joints to the 'open' extreme (min curl)."""
        def _cb(event):
            lims = LIMITS[side]
            for j, slider in enumerate(self._sliders[side]):
                # For finger joints (1-6) 'open' is the extent away from fist
                # For left hand fingers: max (0), for right: min (0)
                # For thumb spread (0): go to max (spread out)
                if j == 0:
                    slider.set_val(float(lims[j, 1]))   # spread
                else:
                    # pick the limit closest to zero (most-open position)
                    lo, hi = float(lims[j, 0]), float(lims[j, 1])
                    v = lo if abs(lo) < abs(hi) else hi
                    slider.set_val(v)
        return _cb

    def _make_close_cb(self, side: str):
        """Move all finger joints to the 'close' extreme (max curl)."""
        def _cb(event):
            lims = LIMITS[side]
            for j, slider in enumerate(self._sliders[side]):
                if j == 0:
                    slider.set_val(float(lims[j, 0]))   # adduct thumb
                else:
                    # pick the limit furthest from zero (most-closed position)
                    lo, hi = float(lims[j, 0]), float(lims[j, 1])
                    v = lo if abs(lo) > abs(hi) else hi
                    slider.set_val(v)
        return _cb

    def show(self):
        plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Interactive Dex3 hand controller for the MuJoCo sim."
    )
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(
        "--left-only", action="store_true",
        help="Control left hand only."
    )
    grp.add_argument(
        "--right-only", action="store_true",
        help="Control right hand only."
    )
    parser.add_argument(
        "--interface", default="",
        help="Network interface for DDS (empty = loopback / sim).",
    )
    args = parser.parse_args()

    if args.left_only:
        sides = ["left"]
    elif args.right_only:
        sides = ["right"]
    else:
        sides = ["left", "right"]

    # Initialise DDS
    if args.interface:
        ChannelFactoryInitialize(0, args.interface)
    else:
        ChannelFactoryInitialize(0)

    # Create publishers
    publishers = {side: HandPublisher(side) for side in sides}

    # Start background publish loop
    pub_loop = PublishLoop(list(publishers.values()))
    pub_loop.start()

    # Build and show GUI
    matplotlib.use("TkAgg")  # use interactive backend
    gui = HandControlGUI(publishers)

    try:
        gui.show()
    finally:
        pub_loop.stop()


if __name__ == "__main__":
    main()
