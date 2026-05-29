import csv
import os
import subprocess
import time
import threading
from typing import Dict, Optional, Tuple

from .joint_data import JointData, Skeleton

try:
    import xrobotoolkit_sdk as xrt
except ImportError:
    xrt = None


if xrt is None:
    raise ImportError(
        "XRoboToolkit SDK not available. Install xrobotoolkit_sdk to use live visualizer."
    )


_SAVE_JOINTS = ["Quest_Head", "Quest_LeftHand", "Quest_RightHand"]
_SAVE_INTERVAL_SECONDS = 5  # 5 minutes


class XRTQuestService:
    def __init__(self):
        self.skeleton = Skeleton()

        self.save_path = "xrt_joint_positions.csv"

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._save_thread: Optional[threading.Thread] = None
        self._save_counter: int = 0

        self.skeleton.set_joint("Quest_Head", JointData(pos=(0.116412319, 0.07872267, 0.8149817), rot=(-0.09749, 0.05391677, -0.0109146349, 0.993715048), timestamp=0))
        self.skeleton.set_joint("Quest_LeftHand", JointData(pos=(-0.128466651, -0.09292573, 0.36955893), rot=(0.1342469, 0.050884217, 0.6724291, 0.7261045), timestamp=0))
        self.skeleton.set_joint("Quest_RightHand", JointData(pos=(0.170501113, -0.108218953, 0.3048807), rot=(0.01938802, 0.114160627, -0.674694657, 0.7289572), timestamp=0))

    # -------------------------
    # XRT Polling Loop
    # -------------------------

    def _poll_xrt(self):
        if xrt is None:
            print("XRT SDK not available. Polling loop cannot start.")
            return

        print("Waiting for body tracking data...")

        while not self._stop_event.is_set():
            if xrt.get_left_hand_is_active() or xrt.get_right_hand_is_active():
                break
            print("waiting for body data...")
            time.sleep(1)

        print("Body data available! Starting capture...")

        while not self._stop_event.is_set():
            try:
                timestamp = time.time()

                # Head
                headset_pose = xrt.get_headset_pose()
                if headset_pose:
                    pos = tuple(headset_pose[:3])
                    rot = tuple(headset_pose[3:])
                    self._update_joint("Quest_Head", pos, rot, timestamp)

                # Left Hand
                if xrt.get_left_hand_is_active():
                    left_pose = xrt.get_left_hand_tracking_state()
                    if left_pose:
                        wrist = left_pose[0]
                        pos = tuple(wrist[:3])
                        rot = tuple(wrist[3:])
                        self._update_joint("Quest_LeftHand", pos, rot, timestamp)

                # Right Hand
                if xrt.get_right_hand_is_active():
                    right_pose = xrt.get_right_hand_tracking_state()
                    if right_pose:
                        wrist = right_pose[0]
                        pos = tuple(wrist[:3])
                        rot = tuple(wrist[3:])
                        self._update_joint("Quest_RightHand", pos, rot, timestamp)

                time.sleep(0.01)  # ~100Hz

            except Exception as e:
                print("XRT polling error:", e)

    def _update_joint(self, name, pos, rot, timestamp):
        with self._lock:
            self.skeleton.set_joint(
                name,
                JointData(
                    pos=pos,
                    rot=rot,
                    timestamp=timestamp,
                ),
            )

    # -------------------------
    # Lifecycle
    # -------------------------

    def start(self):
        subprocess.Popen(["bash", "/opt/apps/roboticsservice/runService.sh"])
        if xrt is None:
            print("XRT SDK not available. Service cannot start.")
            return
        xrt.init()

        self._poll_thread = threading.Thread(
            target=self._poll_xrt,
            daemon=True,
        )
        self._poll_thread.start()

        # self._save_thread = threading.Thread(
        #     target=self._save_loop,
        #     daemon=True,
        # )
        # self._save_thread.start()

        print("XRTQuestService started")
        print(f"Saving joint positions every {_SAVE_INTERVAL_SECONDS // 60} minutes to '{self.save_path}'")

    def _save_loop(self):
        write_header = not os.path.exists(self.save_path)
        while not self._stop_event.wait(timeout=_SAVE_INTERVAL_SECONDS):
            self._save_counter += 1
            with self._lock:
                snapshot = {name: self.skeleton.get_joint(name) for name in _SAVE_JOINTS}
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(self.save_path, "a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(["counter", "timestamp", "copy_string"])
                    write_header = False
                for joint_name, joint in snapshot.items():
                    if joint is not None and joint.pos is not None and joint.rot is not None:
                        copy_str = (
                            f'self.skeleton.set_joint("{joint_name}", '
                            f"JointData(pos={joint.pos}, rot={joint.rot}, timestamp=0))"
                        )
                        writer.writerow([self._save_counter, ts, copy_str])
                    else:
                        writer.writerow([self._save_counter, ts, joint_name, None, None, None, None, None, None, None])
            print(f"[Save #{self._save_counter}] {ts} — joint positions written to '{self.save_path}'")

    def stop(self):
        self._stop_event.set()
        if self._poll_thread:
            self._poll_thread.join()

    # -------------------------
    # Query API (UNCHANGED)
    # -------------------------

    def get_joint(self, name: str) -> Optional[JointData]:
        with self._lock:
            return self.skeleton.get_joint(name)

    def get_joint_position(
        self, name: str
    ) -> Optional[Tuple[float, float, float]]:
        with self._lock:
            joint = self.skeleton.get_joint(name)
            return joint.pos if joint else None

    def get_joint_rotation(
        self, name: str
    ) -> Optional[Tuple[float, float, float, float]]:
        with self._lock:
            joint = self.skeleton.get_joint(name)
            return joint.rot if joint else None

    def get_all_joints(self) -> Dict[str, JointData]:
        with self._lock:
            return dict(self.skeleton.joints)

    def get_snapshot(self) -> Skeleton:
        snap = Skeleton()
        with self._lock:
            snap.joints = dict(self.skeleton.joints)
        return snap


# =========================
# Example Usage
# =========================

if __name__ == "__main__":
    svc = XRTQuestService()
    svc.start()

    try:
        while True:
            time.sleep(1)
            snapshot = svc.get_snapshot()
            print("--- Joint Snapshot ---")
            for joint_name in snapshot.joints.keys():
                joint = svc.get_joint(joint_name)
                if joint is None:
                    continue

                pos = joint.pos
                rot = joint.rot

                pos_str = f"pos: {pos}" if pos else "pos: None"
                rot_str = f"rot: {rot}" if rot else "rot: None"
                print(f"{joint_name}: {pos_str}, {rot_str}")
            print("----------------------\n")

    except KeyboardInterrupt:
        svc.stop()