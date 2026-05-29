from dataclasses import dataclass
from typing import Tuple, Dict, Optional

@dataclass
class JointData:
    pos: Optional[Tuple[float, float, float]]  # x, y, z
    rot: Optional[Tuple[float, float, float, float]]  # quaternion x, y, z, w
    timestamp: float

    def __str__(self) -> str:
        return f"JointData(pos={self.pos}, rot={self.rot}, timestamp={self.timestamp})"

class Skeleton:
    def __init__(self):
        self.joints: Dict[str, JointData] = {}
    
    def __str__(self) -> str:
        return f"Skeleton(joints={self.joints})"
    
    def get_joint(self, joint_name: str) -> JointData | None:
        joint = self.joints.get(joint_name, None)
        if joint is None:
            return None
        
        if joint.pos is None and joint.rot is None:
            return None
        return joint
    
    def set_joint(self, joint_name: str, joint_data: JointData):
        self.joints[joint_name] = joint_data

    def remove_joint(self, joint_name: str):
        if joint_name in self.joints:
            del self.joints[joint_name]

    def to_json(self) -> Dict:
        json_dict = {}
        for name, joint in self.joints.items():
            json_dict[name] = {
                "pos": joint.pos,
                "rot": joint.rot,
                "timestamp": joint.timestamp
            }
        return json_dict
    
    @staticmethod
    def from_json(json_dict: Dict) -> 'Skeleton':
        skeleton = Skeleton()
        for name, joint_info in json_dict.items():
            joint_data = JointData(
                pos=tuple(joint_info["pos"]) if joint_info.get("pos") is not None else None,
                rot=tuple(joint_info["rot"]) if joint_info.get("rot") is not None else None,
                timestamp=joint_info["timestamp"]
            )
            skeleton.set_joint(name, joint_data)
        return skeleton
    
    def to_twist_dict(self) -> Dict[str, Dict[str, list]]:
        human_data = {
            name: {
                "pos": list(j.pos) if j.pos is not None else [0, 0, 0],
                "rot": list(j.rot) if j.rot is not None else [1, 0, 0, 0],
            }
            for name, j in self.joints.items()
        }

        return human_data
    