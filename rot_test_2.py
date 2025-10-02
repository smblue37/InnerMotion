import torch
import numpy as np
from model.rotation2xyz import Rotation2xyz
from utils.rotation_conversions import axis_angle_to_matrix
from utils.rotation_conversions import matrix_to_rotation_6d, axis_angle_to_matrix
from utils.canonicalize_humanml3d_smplx import canonicalize_sequence
from human_body_prior.body_model.body_model import BodyModel
from utils.plot_3d_motion import plot_3d_motion_smplx

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

body_models_by_gender = {
    'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx'),
    'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx'),
}

# (1) 1개의 시퀀스만 예시
raw = np.load("/scratch2/smsm0307/datasets/AMASS_30fps/sample/op2_stageii.npz", allow_pickle=True)
# 예: T=17이라 가정
raw_poses = raw['poses'][:]  # (17, 165)
raw_trans = raw['trans'][:]  # (17, 3)
T = raw_poses.shape[0]
gender = str(raw['gender'].item())
bm = body_models_by_gender[gender]

trans, poses, betas = canonicalize_sequence(raw, raw_trans, raw_poses, bm)

# (2) rotation2xyz에 넣을 x를 만든다
pose_matrix = axis_angle_to_matrix(poses[:, :66].reshape(-1, 22, 3))  # (17, 66) → (17, 22, 3, 3)
pose_6d = matrix_to_rotation_6d(pose_matrix).reshape(T, -1)  # (17, 22*6)
x_trans = trans

# (3) “맨 앞 3채널=trans, 나머지=rotvec” 형태로 concat
x_input = torch.cat([x_trans, pose_6d], dim=1)  # (16, 135)
print(f"x_input shape: {x_input.shape}")  # (16, 135)
x_input = x_input.unsqueeze(0).unsqueeze(2).permute(0,3,2,1)  # (1, 135, 1, 16)
print(f"x_input shape after unsqueeze: {x_input.shape}")  # (1, 135, 1, 16)

mask = torch.ones((x_input.shape[0], x_input.shape[-1]), dtype=torch.bool, device=device) 

# (4) Rotation2xyz 호출
rot2xyz = Rotation2xyz(device, dataset='amass')
x_xyz = rot2xyz(
    x_input.to(device), 
    mask=mask,
    pose_rep="rot6d",
    translation=True,
    glob=True,
    jointstype="smpl",
    vertstrans=True
)
# x_xyz.shape == (1, #joints, 3, 17)
print(f"x_xyz shape: {x_xyz.shape}")  # (1, 24, 3, 16)
print(x_xyz[0, 0, :, :])

# (5) 플로팅: 첫 배치, 첫 22개 관절, T프레임
sample_xyz = x_xyz[0, :22, :, :]           # (22, 3, 16)
sample_xyz = sample_xyz.permute(2, 0, 1)   # → (16, 22, 3)
print(f"sample_xyz shape: {sample_xyz.shape}")  # (16, 22, 3)
plot_3d_motion_smplx("gt_motion_vertstrans.gif", sample_xyz.cpu().numpy())
