import numpy as np
from scipy.spatial.transform import Rotation as R
import human_body_prior
from human_body_prior.body_model.body_model import BodyModel
# (No longer need: aa2matrot, matrot2aa, local2global_pose)
import torch
# import hard_coded_variables
import argparse
import os
import numpy as np
import cv2

import tqdm

from scipy.spatial.transform import Rotation as RT

def forward_smplx(smplx_params, bm):
    """
    Computes the SMPLX joints in world coordinates.
    Expects smplx_params to have keys "poses" and "trans", and uses the first 165 values:
      - First 3: global orientation (axis-angle)
      - Next 63: body pose (indices 3:66)
      - Indices 75:165: hand pose
    """
    poses = smplx_params["poses"]
    root_orient = poses[:, :3]
    pose_body = poses[:, 3:66]
    hand_pose = poses[:, 75:165]
    body_parms = {
        'root_orient': torch.tensor(root_orient).float(),
        'pose_body': torch.tensor(pose_body).float(),
        'pose_hand': torch.tensor(hand_pose).float(),
        'trans': torch.tensor(smplx_params["trans"]).float(),
    }
    body_pose_world = bm(**body_parms)
    return body_pose_world.Jtr  # return joints

# 250517
def calc_calibrate_offset(body_mesh_model, betas, transl, pose):
    '''
    The factors to influence this offset is not clear. Maybe it is shape and pose dependent.
    Therefore, we calculate such delta_T for each individual body mesh.
    It takes a batch of body parameters
    input:
        body_params: dict, basically the input to the smplx model
        smplx_model: the model to generate smplx mesh, given body_params
    Output:
        the offset for params transform
    '''
    n_batches = transl.shape[0]
    bodyconfig = {}
    bodyconfig['pose'] = torch.FloatTensor(pose[:,3:])
    # bodyconfig['betas'] = torch.FloatTensor(betas).unsqueeze(0).repeat(n_batches,1)
    bodyconfig['trans'] = torch.zeros([n_batches,3], dtype=torch.float32)
    bodyconfig['root_orient'] = torch.zeros([n_batches,3], dtype=torch.float32)
    smplx_out = body_mesh_model(return_verts=True, **bodyconfig)
    delta_T = smplx_out.Jtr[:,0,:] # we output all pelvis locations
    delta_T = delta_T.numpy() #[t, 3]

    return delta_T

def get_new_coordinate(body_mesh_model, betas, transl, pose):
    '''
    this function produces transform from body local coordinate to the world coordinate.
    it takes only a single frame.
    local coodinate:
        - located at the pelvis
        - x axis: from left hip to the right hip
        - z axis: point up (negative gravity direction)
        - y axis: pointing forward, following right-hand rule
    '''
    bodyconfig = {}
    bodyconfig['trans'] = torch.FloatTensor(transl)
    bodyconfig['root_orient'] = torch.FloatTensor(pose[:,:3])
    bodyconfig['pose'] = torch.FloatTensor(pose[:,3:])
    print('bodyconfig["pose"].shape', bodyconfig["pose"].shape)
    print('bodyconfig["root_orient"].shape', bodyconfig["root_orient"].shape)
    print('bodyconfig["trans"].shape', bodyconfig["trans"].shape)
    # bodyconfig['betas'] = torch.FloatTensor(betas).unsqueeze(0)
    smplxout = body_mesh_model(**bodyconfig)
    joints = smplxout.Jtr.squeeze().numpy()
    print("joints", joints.shape)
    x_axis = joints[1,:] - joints[2,:]
    x_axis[-1] = 0
    x_axis = x_axis / np.linalg.norm(x_axis)
    z_axis = np.array([0,0,1])
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis/np.linalg.norm(y_axis)
    print("x_axis", x_axis.shape)
    print("y_axis", y_axis.shape)
    print("z_axis", z_axis.shape)
    global_ori_new = np.stack([x_axis, y_axis, z_axis], axis=1)
    transl_new = joints[:1,:] # put the local origin to pelvis

    return global_ori_new, transl_new

def canonicalize_sequence(smplx_params, bm):
    pelvis_idx = 0
    left_hip_idx = 1
    right_hip_idx = 2
    
    print('smplx_params keys:', smplx_params.keys())
    # print('smplx_params["root_orient"] shape:', smplx_params["root_orient"])
    
    T = len(smplx_params["poses"])

    # Forward pass: compute joints for all frames.
    joints_all = forward_smplx(smplx_params, bm)
    joints_all = np.array(joints_all)  # shape: (T, num_joints, 3)
    
    print('smplx_params["trans"]', smplx_params["trans"].shape)
    print('smplx_params["poses"]', smplx_params["poses"].shape)
    
    # 250517
    delta_T = calc_calibrate_offset(
        body_mesh_model=bm,
        betas=smplx_params["betas"],
        transl=np.array(smplx_params["trans"]),
        pose=np.array(smplx_params["poses"])[:,:66],
    )
    # delta_T = joints_all[:,0,:]
    transf_rotmat, transf_transl = get_new_coordinate(
        body_mesh_model=bm,
        betas=smplx_params["betas"],
        transl=np.array(smplx_params["trans"])[:1, :],
        pose=np.array(smplx_params["poses"])[:1,:66]
    )
    # transf_transl = np.squeeze(transf_transl)     # (3,)
    # transf_transl[2] = 0
    print("transf_transl", transf_transl.shape)
    
    # --- Step 1: Center the translations ---
    # Subtract the xy components of the first frame's translation.
    # origin_xy = np.array([smplx_params["trans"][0][0], smplx_params["trans"][0][1], 0])
    origin_xy = np.array([joints_all[0][0][0], joints_all[0][0][1], 0], dtype=float)
    print("origin_xy", origin_xy)
    # print("smplx_params['trans']", smplx_params["trans"])
    # Create a copy of the parameters and update the translation array.
    smplx_params = dict(smplx_params).copy()
    smplx_params["trans"] = np.array(smplx_params["trans"]) - origin_xy
    # Ensure that "trans" becomes a numpy array and subtract the first frame's xy values.

    # new_joints = forward_smplx(smplx_params, bm)
    # print("pelvis world pos after centering:", new_joints[0, pelvis_idx])

    # --- Step 2: Compute the canonical rotation ---
    # Get the first frame's joints.
    first_joints = joints_all[0]
    pelvis = first_joints[pelvis_idx]
    left_hip = first_joints[left_hip_idx]
    right_hip = first_joints[right_hip_idx]
    
    # Compute the hip vector on the horizontal plane.
    # hip_vec = np.array([
    #     right_hip[0] - left_hip[0],
    #     right_hip[1] - left_hip[1],
    #     0
    # ])
    hip_vec = np.array([
        left_hip[0] - right_hip[0],
        left_hip[1] - right_hip[1],
        0
    ])
    print("hip_vec", hip_vec)
    # Define the target vector as the positive x-axis.
    target_vec = np.array([1, 0, 0])
    
    # Compute the angle of the hip vector relative to the x-axis.
    # arctan2 gives the angle between hip_vec and the x-axis.
    angle = np.arctan2(hip_vec[1], hip_vec[0])
    # To align hip_vec with target_vec, we rotate by -angle.
    theta = -angle
    # theta = angle
    print("theta", theta)
    
    # Build the 3x3 rotation matrix (rotating in the xy-plane).
    R = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta),  np.cos(theta), 0],
        [0,              0,             1]
    ])
    
    # --- Step 3: Rotate translations ---
    # Apply the rotation to all translation vectors.
    # Note: Using R.T so that every trans vector (shape: (3,)) is correctly rotated.
    # smplx_params["trans"] = np.dot(smplx_params["trans"], R.T)
    
    # 250517
    orig_trans = np.array(smplx_params["trans"])  # (T,3)
    global_ori = RT.from_rotvec(np.array(smplx_params["poses"])[:,:3]).as_matrix() # to [t,3,3] rotation mat
    print("global_ori", global_ori.shape)
    print("transf_rotmat", transf_rotmat.shape)
    global_ori_new = np.einsum('ij,tjk->tik', transf_rotmat.T, global_ori)
    pose = np.array(smplx_params["poses"])[:,:]
    pose[:,:3] = RT.from_matrix(global_ori_new).as_rotvec()
    print("pose", pose.shape)
    # (T,3) : 로테이션 적용 이전에 offset 보정용으로 pelvis평면 성분만 뺀 뒤
    # trans_rot = np.einsum(
    #     'ij,tj->ti',
    #     R.T,
    #     orig_trans + delta_T - origin_xy
    # ) - delta_T
    # smplx_params["trans"] = trans_rot
    transf_transl[0,2] = 0
    new_trans = np.einsum('ij,tj->ti', transf_rotmat.T, np.array(smplx_params["trans"])+delta_T-transf_transl)-delta_T
    print('new_trans', new_trans.shape)
    smplx_params["trans"] = new_trans
    
    # --- Step 4: Adjust the global rotation in the poses ---
    # Assume that each pose is represented as a flat array and that its first 3
    # entries encode the global orientation as an axis-angle vector.
    # poses = np.array(smplx_params["poses"])
    # for i in range(T):
    #     # Extract the global orientation (axis-angle form) from the first 3 entries.
    #     global_orient = poses[i][:3]
    #     # Convert the axis-angle to a rotation matrix.
    #     R_orig, _ = cv2.Rodrigues(global_orient)
    #     # Compose the current orientation with our canonical rotation.
    #     R_new = np.dot(R, R_orig)
    #     # Convert back to axis-angle representation.
    #     new_global_orient, _ = cv2.Rodrigues(R_new)
    #     # Update the first 3 entries of the pose.
    #     poses[i][:3] = new_global_orient.flatten()
    
    # Save the updated poses back to the parameters.
    smplx_params["poses"] = pose
    
    return smplx_params


if __name__ == "__main__":
    
    smplx_dir = "/scratch2/whwjdqls99/humanml3d_smplx/humanml3d"
    target_dir = "/scratch2/whwjdqls99/humanml3d_smplx/humanml3d_canonical"
    os.makedirs(target_dir, exist_ok=True)
    
    bm_fname = "/scratch2/whwjdqls99/smpl_models/smplx/SMPLX_MALE.npz"
    bm = BodyModel(bm_fname=bm_fname, model_type="smplx")
    
    names = os.listdir(smplx_dir)
    total_frame_num = 0
    for name in tqdm.tqdm(names):
        if name.endswith(".npz"):
            smplx_params = np.load(os.path.join(smplx_dir, name), allow_pickle=True)
            total_frame_num += smplx_params["poses"].shape[0]
            canonical_smplx_params = canonicalize_sequence(smplx_params, bm)
            out_path = os.path.join(target_dir, name)
            np.savez(out_path, **canonical_smplx_params)
            
    print("Total frames:", total_frame_num)
            
    