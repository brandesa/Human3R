#!/usr/bin/env python3
"""
Production-ready ZMQ Publisher for streaming SMPL motion data to GR00T-WholeBodyControl.
Utilizes Protocol Version 2 serialization specifications.
"""

import numpy as np
import smplx
import torch
import rerun as rr
from scipy.spatial.transform import Rotation as R



def load_smplx_file(smplx_file, smplx_body_model_path, frame_idx):
    smplx_data = np.load(smplx_file, allow_pickle=True)
    body_model = smplx.create(
        smplx_body_model_path,
        "smplx",
        gender=str(smplx_data["gender"]),
        use_pca=False,
    )

    # print(smplx_data["pose_body"].shape)
    # print(smplx_data["betas"].shape)
    # print(smplx_data["root_orient"].shape)
    # print(smplx_data["trans"].shape)
    
    num_frames = smplx_data["pose_body"].shape[0]
    smplx_output = body_model(
        betas=torch.zeros(num_frames, 10).float(), #torch.tensor(smplx_data["betas"][0:10]).float().view(1, -1), # (16,)
        global_orient=torch.tensor(smplx_data["root_orient"]).float(), # (N, 3)
        body_pose=torch.tensor(smplx_data["pose_body"]).float(), # (N, 63)
        transl=torch.tensor(smplx_data["trans"]).float(), # (N, 3)
        left_hand_pose=torch.zeros(num_frames, 45).float(),
        right_hand_pose=torch.zeros(num_frames, 45).float(),
        jaw_pose=torch.zeros(num_frames, 3).float(),
        leye_pose=torch.zeros(num_frames, 3).float(),
        reye_pose=torch.zeros(num_frames, 3).float(),
        expression=torch.zeros(num_frames, 10).float(),
        return_full_pose=True,
    )

    smpl_joints = smplx_output.joints[:, 0:24].detach().cpu().numpy() # (N, 24, 3)
    smpl_pose = smplx_data["pose_body"].reshape(-1, 21, 3)# (N, 21, 3)
    body_pos = smplx_data["trans"] # (N, 3)
    body_pose_rot = smplx_data["root_orient"] # (N, 3)
    
    # Convert root orientation from axis-angle to quaternion, using a library like scipy or transforms3d
    body_quat = R.from_rotvec(body_pose_rot).as_quat(scalar_first=True) # (N, 4)

    # --- NEW: Generate dummy robot joint data (replace with real data as needed) ---
    joint_pos = np.zeros((num_frames, 29), dtype=np.float32)
    joint_vel = np.zeros((num_frames, 29), dtype=np.float32)

    return smpl_joints, smpl_pose, body_pos, body_quat, joint_pos, joint_vel, frame_idx

def main():

    smplx_file_path = 'logs/runs/office_moving_cam_easy/smpl_no.npz'  # <-- Update this path to your actual SMPLX data file
    smplx_body_model_path = 'src/models'
    frame_idx = 0  
    joints, pose, root_pos, root_quat, joint_pos, joint_vel, idx = load_smplx_file(smplx_file_path, smplx_body_model_path, frame_idx)
    

    rr.init("smpl_stream", spawn=True)
    rr.log("world", rr.ViewCoordinates.LEFT_HAND_Z_UP, static=True)
    rr.log(
                "world/xyz",
                rr.Arrows3D(
                    vectors=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                ),
                static=True,
            )
    for i in range(joints.shape[0]):
        rr.set_time("smpl_stream", duration=i)
        rr.log(
            "smpl_joints", 
            rr.Points3D(joints[i:i+1]))
        rr.log(
            "world/smpl_joints", 
            rr.Points3D(joints[i:i+1]))


if __name__ == "__main__":
    main()