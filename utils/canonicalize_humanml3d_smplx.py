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
# from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
from pytorch3d import transforms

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

def orthonormalize(R: torch.Tensor) -> torch.Tensor:
    """
    SVD-based orthonormalization to enforce R @ R^T = I and det = 1
    R: [..., 3, 3]
    """
    orig_shape = R.shape
    R_flat = R.reshape(-1, 3, 3)
    U, _, V = torch.svd(R_flat)
    Rn = U @ V.transpose(-2, -1)
    return Rn.reshape(orig_shape)
        
def get_new_coordinate(jts: torch.Tensor):
    x_axis = jts[:, 1, :] - jts[:, 2, :]  # [b,3]
    x_axis[:, -1] = 0
    x_axis = x_axis / torch.norm(x_axis, dim=-1, keepdim=True)
    z_axis = torch.FloatTensor([[0, 0, 1]]).to(jts.device).repeat(x_axis.shape[0], 1)
    y_axis = torch.cross(z_axis, x_axis, dim=-1)
    y_axis = y_axis / torch.norm(y_axis, dim=-1, keepdim=True)
    new_rotmat = torch.stack([x_axis, y_axis, z_axis], dim=-1)  # [b,3,3]
    new_transl = jts[:, :1]  # [b,1,3]
    return new_rotmat, new_transl

def calc_calibrate_offset(bm, trans, poses, betas=None):  
    # trans: [B, T, 3]
    # poses: [B, T, 165] (axis-angle)  
    bodyconfig = {}
    bodyconfig['pose_body'] = poses[:, 0, 3:66]
    bodyconfig['trans'] = trans[:, 0, :]
    bodyconfig['root_orient'] = poses[:, 0, :3]
    # print(f"[DEBUG] poses shape: {poses.shape}")
    if betas is not None:
        print(f"[DEBUG] betas shape: {betas.shape}") # [B, 16]
        # print(f"[DEBUG] betas in canon : {betas[:3]}")
    else:
        shape_dim = 16
        betas = torch.randn(poses.shape[0], shape_dim)
    bodyconfig['betas'] = betas.to(poses.device)

    smplx_out = bm(return_verts=True, **bodyconfig)
    joints = smplx_out.Jtr[:, :22, :]  # [B,55, 3]
    delta_T = joints[:, 0, :] - trans[:, 0, :]  # [B, 3]
    # root_trans와 pelvis위치의 차이
    
    # debug
    # print(f"[DEBUG] pelvis position: {joints[:, 0, :]}")  # [B, 3]
    # print(f"[DEBUG] translation : {trans[:, 0, :]}")  # [B, 3]

    return joints, delta_T

def canonicalize(trans, poses, body_mesh_model, betas=None):
    """
    In-place canonicalization of primitive_dict:
    - Compute pelvis offset delta_T
    - Compute new coordinate frame from first frame joints
    - Transform 'transl', 'global_orient', and optional 'joints'
    - Update primitive_dict in-place and record transf_rotmat/transf_transl

    Returns:
        transf_rotmat: [B,3,3]
        transf_transl: [B,1,3]
        primitive_dict (modified)
    """
    B, T, _ = trans.shape
    
    # Pelvis offset
    if betas is None:
        joints, delta_T = calc_calibrate_offset(body_mesh_model, trans, poses) # 0 frame을 넣었을 때의 joints # [B, 55, 3] [B, 3]
    else:
        joints, delta_T = calc_calibrate_offset(body_mesh_model, trans, poses, betas)
    
    # Compute new frame transform
    transf_rotmat, transf_transl = get_new_coordinate(joints) # [B,3,3], [B,1,3]
    transf_transl = trans[:, :1, :].clone()
    transf_rotmat = orthonormalize(transf_rotmat)
    transf_transl[:, :, 2] = 0

    new_trans = torch.einsum('bij,btj->bti', transf_rotmat.permute(0, 2, 1),
                            trans - transf_transl)
    # print(f"[DEBUG] new_trans shape : {new_trans.shape}")  # [B, T, 3] [5, 1, 3]
    
    # poses
    root_orient = poses[:, :, :3]  # [B, T, 3]
    matrix_ori = transforms.axis_angle_to_matrix(root_orient.reshape(-1, 3)).reshape(B, T, 3, 3)  # [B, T, 3, 3]
    # matrix_ori = orthonormalize(matrix_ori)
    # print(f"[DEBUG] matrix_poses shape: {matrix_ori.shape}")
    new_matrix_ori = torch.einsum('bij,btjk->btik', transf_rotmat.permute(0, 2, 1), matrix_ori)

    
    # new_matrix_ori = orthonormalize(new_matrix_ori)
    new_rotvecs = transforms.matrix_to_axis_angle(new_matrix_ori.reshape(-1, 3, 3)).reshape(B, T, 3)
    # print(f"[DEBUG] new_rotvecs shape: {new_rotvecs.shape}")  # [B, T, 3] [5, 1, 3]
    new_poses = poses.clone()
    new_poses[..., :3] = new_rotvecs  # Update root orientation

    return new_trans, new_poses, transf_rotmat, transf_transl, delta_T
        
def decanonicalize(
    transf_rotmat: torch.Tensor,   # [B,3,3]
    transf_transl: torch.Tensor,   # [B,1,3]
    can_trans: torch.Tensor,       # [B,T,3]    # canonicalize 후 transl
    can_poses: torch.Tensor,       # [B,T,D]    # canonicalize 후 poses (축각), D>=3
):
    """
    canonicalize() 의 역연산: 
    transf_rotmat, transf_transl, delta_T 와 canonical화된
    transl/poses 를 받아 원래 world‐frame motion 으로 복원.
    """

    B, T, _ = can_trans.shape

    # R = orthonormalize(transf_rotmat)
    R = transf_rotmat  # [B,3,3]
    tmp = can_trans   # [B,T,3]
    orig_trans = torch.einsum('bij,btj->bti', R, tmp)  # [B,T,3]
    orig_trans = orig_trans + transf_transl

    # 2) Root‐orientation 복원 (can_poses[..., :3] 이 axis‐angle)
    aa_can = can_poses[..., :3].reshape(-1, 3)            # [B*T,3]
    R_can = transforms.axis_angle_to_matrix(aa_can)                 # [B*T,3,3]
    R_can = R_can.reshape(B, T, 3, 3)                     # [B,T,3,3]
    # R_can = orthonormalize(R_can)
    orig_R = torch.einsum('bij,btjk->btik', R, R_can)  # [B,T,3,3]
    # orig_R = orthonormalize(orig_R)
    aa_orig = transforms.matrix_to_axis_angle(orig_R.reshape(-1,3,3)).reshape(B, T, 3)

    orig_poses = can_poses.clone()
    orig_poses[..., :3] = aa_orig

    return orig_trans, orig_poses

def canonicalize_joints(
    orig_joints: torch.Tensor,       # [B, T, 66] = [5, 1, 66], world coords
    transf_rotmat: torch.Tensor,     # [B, 3, 3]
    transf_transl: torch.Tensor      # [B, 1, 3]
) -> torch.Tensor:
    """
    orig_joints을 canonical 좌표계로 변환합니다.
    1) (옵션) delta_T를 사용했다면 먼저 pelvis offset 제거
    2) transf_transl(translation) 제거
    3) transf_rotmat의 전치(R^T)로 회전 적용

    Returns:
        can_joints: [B, T, J, 3]
    """
    
    # 2) translation 제거
    B, T, _ = orig_joints.shape
    # local = orig_joints.reshape(B, T, -1, 3) - transf_transl.unsqueeze(1) # [B, T, 22, 3]
    local = orig_joints.reshape(B, -1, 3) - transf_transl

    # 3) 회전 제거: R^T @ local
    # transf_rotmat.transpose: [B,3,3]
    # can_joints = torch.einsum('bij,btkj->btki',
    #                           transf_rotmat.permute(0, 2, 1),
    #                           local)
    
    can_joints = torch.matmul(local, transf_rotmat.transpose(1, 2))
    
    can_joints = can_joints.reshape(B, T, -1)
    # print(f"[DEBUG] can_joints shape: {can_joints.shape}")  # [B, T, J*3]
    return can_joints


def canonicalize_velocities(
    orig_vel: torch.Tensor,          # [B, T, 66] = [5, 1, 66], world velocities
    transf_rotmat: torch.Tensor      # [B, 3, 3]
) -> torch.Tensor:
    """
    orig_vel을 canonical 좌표계로 변환합니다.
    속도는 translation에 영향을 받지 않으므로, 회전만 제거합니다.

    Returns:
        can_vel: [B, T, J, 3]
    """
    B, T, _ = orig_vel.shape
    # R^T @ orig_vel
    # can_vel = torch.einsum('bij,btkj->btki',
    #                        transf_rotmat.permute(0, 2, 1),
    #                        orig_vel.reshape(B, T, -1, 3))
    orig_vel = orig_vel.reshape(B, -1, 3)
    can_vel = torch.matmul(orig_vel, transf_rotmat)
    can_vel = can_vel.reshape(B, T, -1)  # [B, T, J, 3]
    # print(f"[DEBUG] can_vel shape: {can_vel.shape}")  # [B, T, J, 3]
    return can_vel

def canonicalize_acceleration(
    orig_acc: torch.Tensor,       # [B, T, 66]
    transf_rotmat: torch.Tensor, # [B, 3, 3]
) -> torch.Tensor:
    """
    orig_acc를 canonical 좌표계로 변환합니다.
    """
    B, T, _ = orig_acc.shape
    orig_acc = orig_acc.reshape(B, -1, 3)
    can_acc = torch.matmul(orig_acc, transf_rotmat.transpose(1, 2))
    can_acc = can_acc.reshape(B, T, -1)
    return can_acc

def decanonicalize_joints(
    can_joints: torch.Tensor,       # [B, T, J, 3]
    transf_rotmat: torch.Tensor,    # [B, 3, 3]
    transf_transl: torch.Tensor     # [B, 1, 3]
):
    """
    can_joints를 원래 월드 좌표로 복원합니다.
    delta_T를 사용했다면 아래 주석 처리된 부분을 켜세요.
    """
    # print(f"[DEBUG] can_joints shape: {can_joints.shape}")  # [B, T, J, 3]
    
    B, T, J, _ = can_joints.shape

    # 1) 회전 복원: R @ can_joints
    #    einsum 식: 'bij,btkj->btki' 
    # orig_joints = torch.einsum('bij,btkj->btki', transf_rotmat, can_joints)

    local = can_joints.reshape(B, -1, 3)
    orig_joints = torch.matmul(local, transf_rotmat)

    # 3) 이동 복원
    # orig_joints = orig_joints + transf_transl.unsqueeze(1)  # [B, 1, 3] -> [B, T, 1, 3] 브로드캐스트

    orig_joints = orig_joints + transf_transl
    orig_joints = orig_joints.reshape(B, T, -1, 3)

    return orig_joints  # [B, T, J, 3]

def decanonicalize_velocities(
    can_vel: torch.Tensor,      # [B, T, J, 3]
    transf_rotmat: torch.Tensor # [B, 3, 3]
):
    """
    can_vel: canonical 좌표계에서 계산된 joint velocity
    transf_rotmat: canonicalize 시 사용한 회전 행렬
    """
    # print(f"[DEBUG] can_vel shape: {can_vel.shape}")  # [B, T, J, 3]
    B, T, J, _ = can_vel.shape
    
    # 1) 회전 복원: R @ can_vel
    #    einsum 식: 'bij,btkj->btki'
    # orig_vel = torch.einsum('bij,btkj->btki', transf_rotmat, can_vel)
    orig_vel = torch.matmul(can_vel.reshape(B, -1, 3), transf_rotmat).reshape(B, T, -1, 3)
    return orig_vel           # [B, T, J, 3]

def decanonicalize_acceleration(
    can_acc: torch.Tensor,      # [B, T, J, 3]
    transf_rotmat: torch.Tensor # [B, 3, 3]
):
    """
    can_acc: canonical 좌표계에서 계산된 joint acceleration
    transf_rotmat: canonicalize 시 사용한 회전 행렬
    """
    B, T, J, _ = can_acc.shape
    orig_acc = torch.matmul(can_acc.reshape(B, -1, 3), transf_rotmat).reshape(B, T, -1, 3)
    return orig_acc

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
            
    