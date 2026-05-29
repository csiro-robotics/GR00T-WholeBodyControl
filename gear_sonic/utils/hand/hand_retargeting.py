from dex_retargeting import RetargetingConfig
from pathlib import Path
import yaml
from enum import Enum

class HandType(Enum):
    INSPIRE_HAND = "./assets/inspire_hand/inspire_hand.yml"
    UNITREE_DEX3 = "./assets/unitree_hand/unitree_dex3.yml"

class HandRetargeting:
    def __init__(self, hand_type: HandType):
        RetargetingConfig.set_default_urdf_dir(str(Path(__file__).parent / 'assets'))

        config_file_path = Path(__file__).parent / hand_type.value

        try:
            with config_file_path.open('r') as f:
                self.cfg = yaml.safe_load(f)
                
            if 'left' not in self.cfg or 'right' not in self.cfg:
                raise ValueError("Configuration file must contain 'left' and 'right' keys.")

            left_retargeting_config = RetargetingConfig.from_dict(self.cfg['left'])
            right_retargeting_config = RetargetingConfig.from_dict(self.cfg['right'])
            self.left_retargeting = left_retargeting_config.build()
            self.right_retargeting = right_retargeting_config.build()

            self.left_retargeting_joint_names = self.left_retargeting.joint_names
            self.right_retargeting_joint_names = self.right_retargeting.joint_names
            self.left_indices = self.left_retargeting.optimizer.target_link_human_indices
            self.right_indices = self.right_retargeting.optimizer.target_link_human_indices
            # In section "Sort by message structure" of https://support.unitree.com/home/en/G1_developer/dexterous_hand
            self.left_dex3_api_joint_names  = [ 'left_hand_thumb_0_joint', 'left_hand_thumb_1_joint', 'left_hand_thumb_2_joint',
                                                'left_hand_middle_0_joint', 'left_hand_middle_1_joint', 
                                                'left_hand_index_0_joint', 'left_hand_index_1_joint' ]
            self.right_dex3_api_joint_names = [ 'right_hand_thumb_0_joint', 'right_hand_thumb_1_joint', 'right_hand_thumb_2_joint',
                                                'right_hand_middle_0_joint', 'right_hand_middle_1_joint',
                                                'right_hand_index_0_joint', 'right_hand_index_1_joint' ]
            self.left_dex_retargeting_to_hardware = [ self.left_retargeting_joint_names.index(name) for name in self.left_dex3_api_joint_names]
            self.right_dex_retargeting_to_hardware = [ self.right_retargeting_joint_names.index(name) for name in self.right_dex3_api_joint_names]

        
        except FileNotFoundError:
            print(f"Configuration file not found: {config_file_path}")
            raise
        except yaml.YAMLError as e:
            print(f"YAML error while reading {config_file_path}: {e}")
            raise
        except Exception as e:
            print(f"An error occurred: {e}")
            raise