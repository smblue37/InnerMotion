from utils.canonicalize_humanml3d_smplx import canonicalize_sequence_for_sampler, get_new_coordinate_batch, calc_calibrate_offset_batch, decanonicalize_sequence_for_sampler, canonicalize, decanonicalize
import numpy as np
import torch
from human_body_prior.body_model.body_model import BodyModel
from utils.rotation_conversions import rotation_6d_to_matrix, matrix_to_rotation_6d, matrix_to_axis_angle, axis_angle_to_matrix

"""
- trans: [B, T, 3]
- poses: [B, T, 165]
- returns (new_trans, new_poses) same shapes
"""

def test_previous_canonicalization():
    """
    Test the canonicalization and decanonicalization functions with pseudo data.
    """
    # Example pseudo data

    body_models_by_gender = {
        'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx'),
        'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx'),
    }

    bm = body_models_by_gender['female']

    pseudo_trans = torch.zeros((1, 10, 3), dtype=torch.float32)
    pseudo_poses = torch.zeros((1, 10, 165), dtype=torch.float32)

    can_pseudo_trans, can_pseudo_poses, transf_rotmat, transf_transl, delta_T = canonicalize_sequence_for_sampler(
        pseudo_trans, pseudo_poses, bm
    )

    decan_pseudo_trans, decan_pseudo_poses = decanonicalize_sequence_for_sampler(
        can_pseudo_trans, can_pseudo_poses, transf_rotmat, transf_transl, delta_T
    )

    print('successfully canonicalized and decanonicalized pseudo data')
        
    trans_ok = torch.allclose(decan_pseudo_trans, pseudo_trans, atol=1e-6)
    poses_ok = torch.allclose(decan_pseudo_poses, pseudo_poses, atol=1e-6)

    print("trans decanonicalization:", "OK" if trans_ok else "FAILED")
    print("poses decanonicalization:", "OK" if poses_ok else "FAILED")

    if not poses_ok:
        diff = (decan_pseudo_poses - pseudo_poses).abs().max()
        print(f"  max pose error: {diff.item():.3e}")
    
def test_new_canonicalization():
    """
    Test the new canonicalization and decanonicalization functions with pseudo data.
    """
    # Example pseudo data
    
    # (1) Pseudo data: 모두 0
    B, T = 1, 10
    pseudo_trans = torch.zeros((B, T, 3), dtype=torch.float32)
    pseudo_poses = torch.zeros((B, T, 165), dtype=torch.float32)

    # (2) Canonicalize
    can_trans, can_poses = simple_canonicalize(pseudo_trans, pseudo_poses)

    # (3) 첫 프레임 기준 파라미터
    T0   = pseudo_trans[:, 0]       # [B,3]
    rot0 = pseudo_poses[:, 0, :3]   # [B,3]

    # (4) Decanonicalize
    dec_trans, dec_poses = simple_decanonicalize(can_trans, can_poses, T0, rot0)
    
    # (5) allclose로 비교 (허용 오차 atol=1e-6)
    trans_ok = torch.allclose(dec_trans, pseudo_trans, atol=1e-6)
    poses_ok = torch.allclose(dec_poses, pseudo_poses, atol=1e-6)

    print("trans decanonicalization:", "OK" if trans_ok else "FAILED")
    print("poses decanonicalization:", "OK" if poses_ok else "FAILED")

    if not poses_ok:
        # 차이를 좀 찍어 봅시다
        diff = (dec_poses - pseudo_poses).abs().max()
        print(f"  max pose error: {diff.item():.3e}")
        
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

def calc_calibrate_offset(bm, trans, poses):    
    bodyconfig = {}
    bodyconfig['pose'] = poses[:, 0, 3:]
    bodyconfig['trans'] = trans[:, 0, :]
    bodyconfig['root_orient'] = poses[:, 0, :3]
    smplx_out = bm(return_verts=True, **bodyconfig)
    joints = smplx_out.Jtr[:, :, :]  # [B,3]
    print(f"[DEBUG] joints shape: {joints.shape}")  # [B, T, 3]
    return joints, joints[:, 0, :]

# def canonicalize(trans, poses):
#     """
#     In-place canonicalization of primitive_dict:
#     - Compute pelvis offset delta_T
#     - Compute new coordinate frame from first frame joints
#     - Transform 'transl', 'global_orient', and optional 'joints'
#     - Update primitive_dict in-place and record transf_rotmat/transf_transl

#     Returns:
#         transf_rotmat: [B,3,3]
#         transf_transl: [B,1,3]
#         primitive_dict (modified)
#     """
#     B, T, _ = trans.shape
    
#     body_models_by_gender = {
#         'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx'),
#         'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx'),
#     }
#     bm = body_models_by_gender['female']

#     # Pelvis offset
#     joints, delta_T = calc_calibrate_offset(bm, trans, poses) # 0 frame을 넣었을 때의 joints
#     print(f"[DEBUG] joints shape: {joints.shape}")  # [B, 55, 3]
#     print(f"[DEBUG] delta_T shape: {delta_T.shape}")  # [B, 3]

#     # Compute new frame transform
#     transf_rotmat, transf_transl = get_new_coordinate(joints) # [B*T,3,3], [B*T,1,3]
#     transf_rotmat = orthonormalize(transf_rotmat)
#     print(f"[DEBUG] transf_rotmat shape: {transf_rotmat.shape}, transf_transl shape: {transf_transl.shape}")

#     new_trans = torch.einsum('bij,btj->bti', transf_rotmat.permute(0, 2, 1),
#                             trans + delta_T.unsqueeze(1) - transf_transl) - delta_T.unsqueeze(1)
#     print(f"[DEBUG] new_trans shape: {new_trans.shape}")
    
    
#     # poses
#     print(f"[DEBUG] poses shape: {poses.shape}")  # [B, T, 165]
#     root_orient = poses[:, :, :3]  # [B, T, 3]
#     matrix_ori = axis_angle_to_matrix(root_orient.reshape(-1, 3)).reshape(B, T, 3, 3)  # [B, T, 3, 3]
#     matrix_ori = orthonormalize(matrix_ori)
#     print(f"[DEBUG] matrix_poses shape: {matrix_ori.shape}")
#     new_matrix_ori = torch.einsum('bij,btjk->btik', transf_rotmat.permute(0, 2, 1), matrix_ori)
#     new_matrix_ori = orthonormalize(new_matrix_ori)
#     new_rotvecs = matrix_to_axis_angle(new_matrix_ori.reshape(-1, 3, 3)).reshape(B, T, 3)
#     new_poses = poses.clone()
#     new_poses[..., :3] = new_rotvecs  # Update root orientation

#     return new_trans, new_poses, transf_rotmat, transf_transl, delta_T
        
# def decanonicalize(
#     transf_rotmat: torch.Tensor,   # [B,3,3]
#     transf_transl: torch.Tensor,   # [B,1,3]
#     can_trans: torch.Tensor,       # [B,T,3]    # canonicalize 후 transl
#     can_poses: torch.Tensor,       # [B,T,D]    # canonicalize 후 poses (축각), D>=3
#     delta_T: torch.Tensor          # [B,3]      # 첫 프레임 pelvis 위치
# ):
#     """
#     canonicalize() 의 역연산: 
#     transf_rotmat, transf_transl, delta_T 와 canonical화된
#     transl/poses 를 받아 원래 world‐frame motion 으로 복원.
#     """

#     B, T, _ = can_trans.shape

#     # 1) Translation 복원
#     #   can_trans = R^T @ (orig_trans + ΔT - t_new) - ΔT
#     # → orig_trans = R @ (can_trans + ΔT) + t_new - ΔT
#     # R = transf_rotmat                        # [B,3,3]
#     print(f"[DEBUG] transf_rotmat shape: {transf_rotmat.shape}, transf_transl shape: {transf_transl.shape}")
#     R = orthonormalize(transf_rotmat)
#     tmp = can_trans + delta_T.unsqueeze(1)   # [B,T,3]
#     orig_trans = torch.einsum('bij,btj->bti', R, tmp)  # [B,T,3]
#     orig_trans = orig_trans + transf_transl - delta_T.unsqueeze(1)

#     # 2) Root‐orientation 복원 (can_poses[..., :3] 이 axis‐angle)
#     # a) 축각→회전행렬
#     aa_can = can_poses[..., :3].reshape(-1, 3)            # [B*T,3]
#     R_can = axis_angle_to_matrix(aa_can)                 # [B*T,3,3]
#     R_can = R_can.reshape(B, T, 3, 3)                     # [B,T,3,3]
#     R_can = orthonormalize(R_can)

#     # b) local→world 회전 = transf_rotmat @ R_can
#     orig_R = torch.einsum('bij,btjk->btik', R, R_can)  # [B,T,3,3]
#     orig_R = orthonormalize(orig_R)
#     print(f"[DEBUG] orig_R shape: {orig_R.shape}")  # [B,T,3,3]

#     # c) 다시 축각
#     aa_orig = matrix_to_axis_angle(orig_R.reshape(-1,3,3)).reshape(B, T, 3)
#     print(f"[DEBUG] aa_orig shape: {aa_orig.shape}")  # [B,T,3]

#     # d) poses 텐서에 덮어쓰기
#     orig_poses = can_poses.clone()
#     orig_poses[..., :3] = aa_orig

#     return orig_trans, orig_poses
        
def main():
    # print("Testing previous canonicalization functions...")
    # test_previous_canonicalization()
    
    # print("Testing new canonicalization functions...")
    # test_new_canonicalization()
    
    body_models_by_gender = {
        'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx'),
        'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx'),
    }
    bm = body_models_by_gender['female']
    
    # print("Testing new canonicalization functions with pseudo data...")
    # B, T = 2, 10
    # torch.manual_seed(42)
    # pseudo_trans = torch.rand((B, T, 3))
    # pseudo_poses = torch.rand((B, T, 165))
    
    input_file = '/scratch2/smsm0307/AMASS_30fps/SMPLX-G/SFU/0018/0018_TraditionalChineseDance001_stageii.npz'
    data = np.load(input_file, allow_pickle=True)
    poses = torch.from_numpy(data['poses'][10:20, :]).unsqueeze(0).float()
    trans = torch.from_numpy(data['trans'][10:20, :]).unsqueeze(0).float()
    betas = data['betas']
    gender = data['gender'].item() if isinstance(data['gender'], np.ndarray) else data['gender']

    print(f"[DEBUG] poses shape: {poses.shape}")  # [B, T, 165]
    print(f"[DEBUG] trans shape: {trans.shape}")  # [B, T, 3]

    can_trans, can_poses, transf_rotmat, transf_transl, delta_T = canonicalize(trans, poses, bm)
    orig_trans, orig_poses = decanonicalize(transf_rotmat, transf_transl, can_trans, can_poses, delta_T)
    
    print('successfully canonicalized and decanonicalized pseudo data')

    trans_ok = torch.allclose(orig_trans, trans, atol=1e-6)
    poses_ok = torch.allclose(orig_poses, poses, atol=1e-6)

    print("trans decanonicalization:", "OK" if trans_ok else "FAILED")
    print("poses decanonicalization:", "OK" if poses_ok else "FAILED")

    if not poses_ok:
        diff = (orig_poses - poses).abs().max()
        print(f"  max pose error: {diff.item():.3e}")
    
if __name__ == "__main__":
    main()