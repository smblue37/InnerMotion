# This code is based on https://github.com/Mathux/ACTOR.git
import torch
import numpy as np
import utils.rotation_conversions as geometry
from utils.canonicalize_humanml3d_smplx import canonicalize_sequence
from utils.plot_3d_motion import plot_3d_motion_smplx
from model.smpl import SMPL, JOINTSTYPE_ROOT, SMPLX
from human_body_prior.body_model.body_model import BodyModel
from pytorch3d.transforms import axis_angle_to_matrix
# from .get_model import JOINTSTYPES
JOINTSTYPES = ["a2m", "a2mpl", "smpl", "vibe", "vertices"]

# 잘 rendering 되는 것 확인함!
# 대신, rotation이 axis-angle에서 matrix로 변환되어야 함

with open('/scratch2/smsm0307/datasets/AMASS_30fps/sample/op2_stageii.npz', 'rb') as f:
    raw = np.load(f, allow_pickle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    smpl_model = SMPLX().eval().to(device)
    print(smpl_model.num_betas)
    print('here')
    # default_betas = smplx_model.betas
    # default_expression = smplx_model.expression
    # betas_batch = default_betas.expand(16, -1)
    # expr_batch = default_expression.expand(16, -1)
    body_models_by_gender = {
        'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx'),
        'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx'),
    }
    gender = str(raw['gender'].item())
    bm = body_models_by_gender[gender]
    T = raw['poses'].shape[0]
    raw_poses = raw['poses']
    raw_trans = raw['trans']
    print(f"raw_poses shape: {raw_poses.shape}")
    print(f"raw_trans shape: {raw_trans.shape}")
    trans, poses, betas = canonicalize_sequence(raw, raw_trans, raw_poses, bm)
    print(betas.shape)
    # trans = torch.from_numpy(raw['trans']).to(device).float()  # (T, 3)
    # poses = torch.from_numpy(raw['poses']).to(device).float()  # (T, 66) or (T, 165)
    
    mat_trans = axis_angle_to_matrix(poses[:, :3]).to(device)  # Convert translation to rotation matrix
    mat_trans = mat_trans.unsqueeze(1) 
    mat_poses = axis_angle_to_matrix(poses[:, 3:66].reshape(-1, 21, 3)).to(device)  # Convert poses to rotation matrix
    print('mat_trans shape', mat_trans.shape)
    print('mat_poses shape', mat_poses.shape)
    
    betas = torch.zeros((smpl_model.num_betas,), dtype=torch.float32, device=device)
    betas_batch = betas.unsqueeze(0).expand(T, -1)
    
    print(f"trans shape {trans.shape}, poses shape {poses.shape}, betas shape {betas.shape}")
    out = smpl_model(body_pose=mat_poses, global_orient=mat_trans, betas=betas_batch, transl=trans.to(device))
    print(out['smpl'].shape)
    plot_3d_motion_smplx('sample_motion_with_trans.gif', out['smpl'][:, :22, :])