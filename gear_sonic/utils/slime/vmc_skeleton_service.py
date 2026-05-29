import time
import threading
from typing import Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R
from pythonosc.dispatcher import Dispatcher
from pythonosc import osc_server
from .joint_data import JointData, Skeleton

# -------------------------------------------------
# VMC Skeleton Service
# -------------------------------------------------

class VMCSkeletonService:
    """
    Receives VMC OSC bone rotations,
    computes global skeleton,
    outputs Skeleton objects.
    """

    def __init__(
        self,
        skeleton_definition: Dict[str, Dict],
        ip="127.0.0.1", 
        port=39539
    ):
        self.ip = ip
        self.port = port
        self._skeleton_def = skeleton_definition
        self._local_rotations = {
            bone: R.identity() for bone in skeleton_definition
        }
        self._root_position = np.zeros(3)

        self._lock = threading.Lock()
        self._latest_skeleton: Optional[Skeleton] = None
        self.server_thread = None
        self._stop_event = threading.Event()
    
    def _handle_vmc(self, address, *args):
        if len(args) < 8:
            return

        name = args[0]
        if name not in self._skeleton_def:
            return  # Remove print statement to avoid I/O overhead

        # Avoid creating numpy arrays for simple slicing
        pos = args[1:4]
        quat_xyzw = args[4:8]

        # Update rotations without lock (each write is atomic)
        self._local_rotations[name] = R.from_quat(quat_xyzw)

        if name == "Hips":
            self._root_position = np.array(pos, dtype=np.float64)
            skeleton = self._build_skeleton_locked()
            
            # Only lock when updating the shared skeleton
            with self._lock:
                self._latest_skeleton = skeleton


    def start(self):
        disp = Dispatcher()
        disp.map("/VMC/Ext/Bone/Pos", self._handle_vmc)
        server = osc_server.ThreadingOSCUDPServer((self.ip, self.port), disp)
        self.server_thread = threading.Thread(target=self._serve_forever, args=(server,), daemon=True)
        self.server_thread.start()
        print(f"VMC Skeleton Service listening on {self.ip}:{self.port}...")

    def _serve_forever(self, server):
        while not self._stop_event.is_set():
            server.handle_request()

    def stop(self):
        self._stop_event.set()
        if self.server_thread:
            self.server_thread.join()


    # -------------------------------------------------
    # Public API
    # -------------------------------------------------

    def get_latest(self) -> Optional[Skeleton]:
        with self._lock:
            return self._latest_skeleton

    # -------------------------------------------------
    # Forward Kinematics
    # -------------------------------------------------

    def _build_skeleton_locked(self) -> Skeleton:
        world_positions = {}
        world_rotations = {}

        def compute(bone: str):
            if bone in world_positions:
                return

            parent = self._skeleton_def[bone]["parent"]
            offset = self._skeleton_def[bone]["offset"]
            local_rot = self._local_rotations.get(bone, R.identity())

            if parent is None:
                world_rot = local_rot
                world_pos = self._root_position.copy()
            else:
                compute(parent)
                parent_pos = world_positions[parent]
                parent_rot = world_rotations[parent]
                world_rot = parent_rot * local_rot
                if bone == "RightUpperArm":
                    r = R.from_euler('z', 15, degrees=True)
                    world_rot = world_rot * r
                if bone == "LeftUpperArm":
                    r = R.from_euler('z', -15, degrees=True)
                    world_rot = world_rot * r
                world_pos = parent_pos + parent_rot.apply(offset)

            world_positions[bone] = world_pos
            world_rotations[bone] = world_rot

        for bone in self._skeleton_def:
            compute(bone)

        skeleton = Skeleton()
        timestamp = time.time()

        for bone in world_positions:
            pos = world_positions[bone]
            quat_xyzw = world_rotations[bone].as_quat()

            joint = JointData(
                pos=tuple(pos.tolist()),
                rot=tuple(quat_xyzw.tolist()),
                timestamp=timestamp,
            )
            skeleton.set_joint(bone, joint)

        return skeleton
