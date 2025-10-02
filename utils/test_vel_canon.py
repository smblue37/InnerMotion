import torch
import numpy as np
from human_body_prior.body_model.body_model import BodyModel
from canonicalize_humanml3d_smplx import canonicalize, canonicalize_joints, canonicalize_velocities

# 0. configs
MODEL_PATH = '/scratch2/smsm0307/human_motion/models_lockedhead/smplx'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
body_models_by_gender = {
    'male': BodyModel(bm_fname=f'{MODEL_PATH}/SMPLX_MALE.npz', model_type='smplx', num_betas=16).to(device),
    'female': BodyModel(bm_fname=f'{MODEL_PATH}/SMPLX_FEMALE.npz', model_type='smplx', num_betas=16).to(device),
}
BM = body_models_by_gender['male']
WINDOW = 240 + 1

# 1. Load the GT motion
GT_PATH = "/scratch2/smsm0307/AMASS_30fps/SMPLX-G/CMU/01/01_02_stageii.npz"
gt_motion = np.load(GT_PATH, allow_pickle=True)
joint_rotation = torch.from_numpy(gt_motion['pose_body'][50:50+WINDOW]).to(device).float()
translation = torch.from_numpy(gt_motion['trans'][50:50+WINDOW]).to(device).float()
root_orient = torch.from_numpy(gt_motion['root_orient'][50:50+WINDOW]).to(device).float()
betas = torch.from_numpy(gt_motion['betas']).to(device).float()
betas_repeat = betas.unsqueeze(0).repeat(WINDOW, 1)
print(joint_rotation.shape)

bodyconfig = {}
bodyconfig['pose_body'] = joint_rotation
bodyconfig['trans'] = translation
bodyconfig['root_orient'] = root_orient
bodyconfig['betas'] = betas_repeat
smplx_out = BM(return_verts=True, **bodyconfig)
joints = smplx_out.Jtr[:, :22, :]
print(f"[DEBUG] joints.shape: {joints.shape}")

# 2. Compare two methods of velocity canonicalization
# Method 1: Compute velocity after canonicalizing joint position
full_joint_rotation = torch.cat([root_orient, joint_rotation], dim=1)
print(full_joint_rotation.shape)
can_trans, can_poses, transf_R, transf_t, delta_T = canonicalize(
    translation.unsqueeze(0), # [B, T, 3] = [5, 1, 3]
    full_joint_rotation.unsqueeze(0), # [B, T, D] = [5, 1, 66]
    BM,
    betas=betas.unsqueeze(0).to(joint_rotation.device, dtype=joint_rotation.dtype)
) # can_trans [B, T, 3] can_poses [B, T, 66]
print(f"[DEBUG] can_trans: {can_trans.shape}, can_poses: {can_poses.shape}")
can_trans = can_trans.squeeze(0)
can_poses = can_poses.squeeze(0)

bodyconfig = {}
bodyconfig['pose_body'] = can_poses[:, 3:]
bodyconfig['trans'] = can_trans
bodyconfig['root_orient'] = can_poses[:, :3]
bodyconfig['betas'] = betas_repeat
smplx_out = BM(return_verts=True, **bodyconfig)
joints_from_can_smplx = smplx_out.Jtr[:, :22, :]
vel_from_can_smplx = (joints_from_can_smplx[1:] - joints_from_can_smplx[:-1]).reshape(-1, 66)

can_joints = canonicalize_joints(
    joints.reshape(-1, 66).unsqueeze(0), # [B, T, 66]
    transf_R.to(joints.device, dtype=joints.dtype),
    transf_t.to(joints.device, dtype=joints.dtype)
)
print(f"[DEBUG] can_joints: {can_joints.shape}")
can_joints = can_joints.squeeze(0)

can_vel = (can_joints[1:] - can_joints[:-1]).reshape(-1, 66)
print(f"[DEBUG] can_vel: {can_vel.shape}")
print(f"[DEBUG] transf_R: {transf_R.shape}")

# Method 2: Canonicalize joint velocity after computing joint velocity
vel = (joints[1:] - joints[:-1])
# root_vel = (joints[1:, 0, :] - joints[:-1, 0, :])
# print(f"[DEBUG] root_vel: {root_vel.shape}")
# print(f"[DEBUG] rel_vel: {rel_vel.shape}")
can_velocities = canonicalize_velocities(
    vel.unsqueeze(0).reshape(1, -1, 66), # [B, T, 66] = [5, 1, 66]
    transf_R.to(vel.device, dtype=vel.dtype)
)
print(f"[DEBUG] can_velocities: {can_velocities.shape}")
vel_can = can_velocities.squeeze(0)


# 3. Compare the two methods
print("[DEBUG] can_vel vs vel_can")
print(torch.allclose(can_vel, vel_can, atol=1e-6))
print(f"[DEBUG] can_vel mean: {torch.mean(torch.abs(can_vel))}")
print(f"[DEBUG] vel_can mean: {torch.mean(torch.abs(vel_can))}")
print(f"[DEBUG] vel_from_can_smplx mean: {torch.mean(torch.abs(vel_from_can_smplx))}")
print(torch.mean(torch.abs(can_vel - vel_can)))

print("[DEBUG] vel_from_can_smplx vs vel_can")
print(torch.allclose(vel_from_can_smplx, vel_can, atol=1e-6))
print(torch.max(torch.abs(vel_from_can_smplx - vel_can)))
print(f"[DEBUG] vel_from_can_smplx: {vel_from_can_smplx[0, :10]}")
# print(f"[DEBUG] can_vel: {can_vel[0, :10]}")
print(f"[DEBUG] vel_can: {vel_can[0, :10]}")
# print(can_vel[0, :10] - vel_can[0, :10])

# cos_sim = torch.dot(x, y) / (torch.norm(x) * torch.norm(y))
cos_sim = torch.dot(vel_from_can_smplx.flatten()[:3], vel_can.flatten()[:3]) / (torch.norm(vel_from_can_smplx.flatten()[:3]) * torch.norm(vel_can.flatten()[:3]))
print(f"[DEBUG] cos_sim: {cos_sim}")

print("[DEBUG] joints")
print(torch.allclose(can_joints, joints_from_can_smplx.reshape(-1, 66), atol=1e-6))
print(torch.mean(torch.abs(can_joints - joints_from_can_smplx.reshape(-1, 66))))