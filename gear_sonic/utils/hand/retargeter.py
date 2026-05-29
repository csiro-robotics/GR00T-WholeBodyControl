import numpy as np
from gear_sonic.utils.hand.hand_retargeting import HandRetargeting

Dex3_Num_Motors = 7

T_ROBOT_OPENXR = np.array([[ 0, 0,-1, 0],
                           [-1, 0, 0, 0],
                           [ 0, 1, 0, 0],
                           [ 0, 0, 0, 1]])

T_TO_UNITREE_HAND = np.array([[0,  0, 1, 0],
                              [-1, 0, 0, 0],
                              [0, -1, 0, 0],
                              [0,  0, 0, 1]])

class Retargeter:
    def __init__(self):
        self.hand_retargeting = HandRetargeting()


    def control_process(self, left_hand_data, right_hand_data):
        if left_hand_data is None or right_hand_data is None:
            print("Waiting for hand data...")
            return np.empty(7), np.empty(7)

        if left_hand_data.shape == (26, 7) and right_hand_data.shape == (26, 7):
            left_hand_data = left_hand_data[:, :3]
            right_hand_data = right_hand_data[:, :3]

            left_hand_data = left_hand_data[1:]  # Remove wrist (index 0)
            right_hand_data = right_hand_data[1:]  # Remove wrist (index 0

        if left_hand_data.shape != (25, 3) or right_hand_data.shape != (25, 3):
            print(f"Invalid hand data shape: left {left_hand_data.shape}, right {right_hand_data.shape}")
            raise ValueError("Expected hand data shape (25, 3)")
        
        left_hand_data = left_hand_data - left_hand_data[0]  # Wrist-relative positions
        right_hand_data = right_hand_data - right_hand_data[0]  # Wrist-relative

        left_IPxr_Bxr_world_hand_pos  = np.concatenate([left_hand_data.T, np.ones((1, left_hand_data.shape[0]))])
        right_IPxr_Bxr_world_hand_pos = np.concatenate([right_hand_data.T, np.ones((1, right_hand_data.shape[0]))])

        left_IPxr_Brobot_world_hand_pos  = T_ROBOT_OPENXR @ left_IPxr_Bxr_world_hand_pos
        right_IPxr_Brobot_world_hand_pos = T_ROBOT_OPENXR @ right_IPxr_Bxr_world_hand_pos

        left_IPunitree_Brobot_arm_hand_pos  = (T_TO_UNITREE_HAND @ left_IPxr_Brobot_world_hand_pos)[0:3, :].T
        right_IPunitree_Brobot_arm_hand_pos = (T_TO_UNITREE_HAND @ right_IPxr_Brobot_world_hand_pos)[0:3, :].T

        ref_left_value = left_IPunitree_Brobot_arm_hand_pos[self.hand_retargeting.left_indices[1,:]] - left_IPunitree_Brobot_arm_hand_pos[self.hand_retargeting.left_indices[0,:]]
        ref_right_value = right_IPunitree_Brobot_arm_hand_pos[self.hand_retargeting.right_indices[1,:]] - right_IPunitree_Brobot_arm_hand_pos[self.hand_retargeting.right_indices[0,:]]

        left_q_target  = self.hand_retargeting.left_retargeting.retarget(ref_left_value)[self.hand_retargeting.left_dex_retargeting_to_hardware]
        right_q_target = self.hand_retargeting.right_retargeting.retarget(ref_right_value)[self.hand_retargeting.right_dex_retargeting_to_hardware]

        print(f"Left hand target: {left_q_target}")
        print(f"Right hand target: {right_q_target}")

        return left_q_target, right_q_target