import csv
import os
import threading
from pythonosc import dispatcher, osc_server
import time
from typing import Dict, Optional, Tuple, TypedDict

from .joint_data import JointData, Skeleton

joints_vmq = {
    "Head": "Quest_Head",
    "RightHand": "Quest_RightHand",
    "LeftHand": "Quest_LeftHand"
}


_SAVE_JOINTS = ["Quest_Head", "Quest_LeftHand", "Quest_RightHand"]
_SAVE_INTERVAL_SECONDS = 5  # 5 minutes


class VMCQuestService:
    def __init__(self, ip: str = "127.0.0.1", port: int = 39541):
        self.ip = ip
        self.port = port
        self.save_path = "vmc_joint_positions.csv"

        self.skeleton = Skeleton()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._server_thread: Optional[threading.Thread] = None
        self._server: Optional[osc_server.ThreadingOSCUDPServer] = None
        self._save_thread: Optional[threading.Thread] = None
        self._save_counter: int = 0

        # Forward
        # self.skeleton.set_joint("Quest_Head", JointData(pos=(0.04428872838616371, 1.681512475013733, -0.17592769861221313), rot=(0.1030939519405365, -0.23411868512630463, -0.009439199231564999, 0.9666804075241089), timestamp=0))
        # self.skeleton.set_joint("Quest_LeftHand", JointData(pos=(-0.18586839735507965, 1.5382676124572754, -0.6673387289047241), rot=(0.17799778282642365, -0.18761736154556274, 0.13302737474441528, -0.95677250623703), timestamp=0))
        # self.skeleton.set_joint("Quest_RightHand", JointData(pos=(0.0212883148342371, 1.5419065952301025, -0.7203296422958374), rot=(-0.11591698229312897, 0.0394170880317688, 0.017276909202337265, 0.9923275709152222), timestamp=0))


        # down
        self.skeleton.set_joint("Quest_Head", JointData(pos=(0.044296808540821075, 1.6974304914474487, -0.2708927094936371), rot=(0.0569220669567585, -0.30351200699806213, 0.006475301459431648, 0.951103925704956), timestamp=0))
        self.skeleton.set_joint("Quest_LeftHand", JointData(pos=(-0.1540171205997467, 0.8609210848808289, -0.16472269594669342), rot=(-0.11210322380065918, 0.44061142206192017, -0.6052031517028809, -0.6534655094146729), timestamp=0))
        self.skeleton.set_joint("Quest_RightHand", JointData(pos=(0.30247873067855835, 0.8592365384101868, -0.29057034850120544), rot=(0.5099658966064453, 0.5303552150726318, -0.3662479519844055, 0.5696695446968079), timestamp=0))

        # Forward XRT
        self.skeleton.set_joint("Quest_Head", JointData(pos=(0.116412319, 0.07872267, 0.8149817), rot=(-0.09749, 0.05391677, -0.0109146349, 0.993715048), timestamp=0))
        self.skeleton.set_joint("Quest_LeftHand", JointData(pos=(-0.128466651, -0.09292573, 0.36955893), rot=(0.1342469, 0.050884217, 0.6724291, 0.7261045), timestamp=0))
        self.skeleton.set_joint("Quest_RightHand", JointData(pos=(0.170501113, -0.108218953, 0.3048807), rot=(0.01938802, 0.114160627, -0.674694657, 0.7289572), timestamp=0))


    # -------------------------
    # OSC Handler
    # -------------------------

    def _handle_vmc(self, address: str, *args):
        """
        Expected:
        address = /VMC/Ext/Bone/Pos
        args = (bone_name, x, y, z, qx, qy, qz, qw)
        """
        try:
            parts = address.strip("/").split("/")
            if len(parts) < 4:
                return

            _, _, category, kind = parts
            if category != "Bone" or kind != "Pos":
                return

            if len(args) != 8:
                return

            bone_name = args[0]
            pos = (float(args[1]), float(args[2]), float(args[3]))
            rot = (
                float(args[4]),
                float(args[5]),
                float(args[6]),
                float(args[7]),
            )
            
            mapped_name = joints_vmq.get(bone_name)
            if mapped_name is None:
                print(f"Unknown bone name '{bone_name}' received, ignoring.")
                return

            with self._lock:
                self.skeleton.set_joint(mapped_name, JointData(
                    pos=pos,
                    rot=rot,
                    timestamp=time.time(),
                ))

        except Exception as e:
            print("VMC parse error:", e)

    # -------------------------
    # Server Control
    # -------------------------

    def start(self):
        disp = dispatcher.Dispatcher()
        disp.map("/VMC/Ext/*/*", self._handle_vmc)

        self._server = osc_server.ThreadingOSCUDPServer(
            (self.ip, self.port), disp
        )

        self._server_thread = threading.Thread(
            target=self._serve_forever,
            daemon=True,
        )
        self._server_thread.start()

        # self._save_thread = threading.Thread(
        #     target=self._save_loop,
        #     daemon=True,
        # )
        # self._save_thread.start()

        print(f"VMCQuestService listening on {self.ip}:{self.port}")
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

    def _serve_forever(self):
        assert self._server is not None
        while not self._stop_event.is_set():
            self._server.handle_request()

    def stop(self):
        self._stop_event.set()
        if self._server_thread:
            self._server_thread.join()

    # -------------------------
    # Query API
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
        """
        Returns a deep-ish copy safe for iteration.
        """
        snap = Skeleton()
        with self._lock:
            snap.joints = dict(self.skeleton.joints)
        return snap


# =========================
# Example Usage
# =========================

if __name__ == "__main__":
    svc = VMCQuestService()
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