import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import os
from human_body_prior.body_model.body_model import BodyModel
import torch

# FILE_PATH = '/scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805/model000840000.pt_samples/results.npy'

# 0. Options
FPS = 30
JOINT_INDEX = 0
AXIS_INDEX = 1
OUTPUT_FILENAME = 'motion_analysis_joint_0_axis_0.png'
FILE_PATH = '/scratch2/smsm0307/AMASS_30fps/SMPLX-G/DFaust_67/50002/50002_chicken_wings_stageii.npz'
body_models_by_gender = {
    'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', num_betas=16, model_type='smplx'),
    'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', num_betas=16, model_type='smplx'),
}
BM = body_models_by_gender['male']

# 1. Load the GT data (npz file)
print(f"Loading data from: {FILE_PATH}")
gt_data = np.load(FILE_PATH) # (108, 165)
print(gt_data.files)
root_trans = torch.from_numpy(gt_data['trans']) # (108, 3)
joint_rotation_raw = torch.from_numpy(gt_data['poses'].reshape(-1, 55, 3)[:, :22, :]) # (108, 22, 3)
root_orient = torch.from_numpy(gt_data['root_orient'])
betas = torch.from_numpy(gt_data['betas']).repeat(root_trans.shape[0], 1)

pose_body_smooth = torch.from_numpy(savgol_filter(joint_rotation_raw[:, 1:, :], window_length=5, polyorder=3, axis=0))
print(f"pose_body_smooth shape: {pose_body_smooth.shape}")
pose_body_smooth = pose_body_smooth.reshape(-1, 21*3)
pose_body = joint_rotation_raw[:, 1:, :].reshape(-1, 21 * 3)

root_trans_smooth = torch.from_numpy(savgol_filter(root_trans, window_length=5, polyorder=3, axis=0))
root_orient_smooth = torch.from_numpy(savgol_filter(root_orient, window_length=5, polyorder=3, axis=0))

bodyconfig = {}
bodyconfig['pose_body'] = pose_body_smooth.float()
bodyconfig['trans'] = root_trans_smooth.float()
bodyconfig['root_orient'] = root_orient_smooth.float()
bodyconfig['betas'] = betas.float()

num_frames = pose_body.shape[0]
time = np.arange(num_frames) / FPS

fig, axs = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
fig.suptitle(f'Motion Analysis for NPZ files {JOINT_INDEX}, Axis {("X", "Y", "Z")[AXIS_INDEX]}', fontsize=16)

# Rotation 그래프
axs[0].plot(time, pose_body.reshape(-1, 21, 3)[:, JOINT_INDEX, AXIS_INDEX], 'b-', label='pose_body', alpha=0.5)
axs[0].plot(time, pose_body_smooth.reshape(-1, 21, 3)[:, JOINT_INDEX, AXIS_INDEX], 'g-', label='Smoothed Rotation')
axs[0].set_ylabel('pose_body')
axs[0].legend()
axs[0].grid(True)

# Velocity 그래프
axs[1].plot(time, root_trans[:, AXIS_INDEX], 'r-', label='root_trans', alpha=0.5)
axs[1].plot(time, root_trans_smooth[:, AXIS_INDEX], 'g-', label='Smoothed Translation')
axs[1].set_ylabel('root_trans')
axs[1].legend()
axs[1].grid(True)

# Acceleration 그래프
axs[2].plot(time, root_orient[:, AXIS_INDEX], 'g-', label='root_orient', alpha=0.5)
axs[2].plot(time, root_orient_smooth[:, AXIS_INDEX], 'purple', label='Smoothed Angular Acceleration')
axs[2].set_ylabel('root_orient')
axs[2].legend()
axs[2].grid(True)

# X축 레이블 설정
axs[2].set_xlabel('Time (s)')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('raw_motion.png', dpi=300)
plt.close(fig)

smplx_out = BM(return_verts=True, **bodyconfig)
joints = smplx_out.Jtr[:, :22, :]
# print(joints.shape)

# rotation = joint_rotation_raw[:, JOINT_INDEX, AXIS_INDEX]
# velocity = rotation[1:] - rotation[:-1]
# acceleration = velocity[1:] - velocity[:-1]
joint_position = joints[:, JOINT_INDEX, AXIS_INDEX]
velocity = joint_position[1:] - joint_position[:-1]
acceleration = velocity[1:] - velocity[:-1]

window_len = min(5, joint_position.shape[0] - 1 if joint_position.shape[0] % 2 == 0 else joint_position.shape[0] - 2)
joint_position_smooth = savgol_filter(joint_position, window_length=window_len, polyorder=3)
velocity_smooth = joint_position_smooth[1:] - joint_position_smooth[:-1]
acceleration_smooth = velocity_smooth[1:] - velocity_smooth[:-1]

# 2. Visualize the motion in 1-dimension time series
# 시간 축 생성
num_frames = joint_position.shape[0]
time = np.arange(num_frames) / FPS

fig, axs = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
fig.suptitle(f'Motion Analysis for Joint {JOINT_INDEX}, Axis {("X", "Y", "Z")[AXIS_INDEX]}', fontsize=16)

# Rotation 그래프
axs[0].plot(time, joint_position, 'b-', label='Raw Rotation', alpha=0.5)
axs[0].plot(time, joint_position_smooth, 'g-', label='Smoothed Rotation')
axs[0].set_ylabel('Rotation (axis-angle)')
axs[0].legend()
axs[0].grid(True)

# Velocity 그래프
axs[1].plot(time[1:], velocity, 'r-', label='Velocity', alpha=0.5)
axs[1].plot(time[1:], velocity_smooth, 'r-', label='Smoothed Velocity')
axs[1].set_ylabel('Velocity (axis-angle)')
axs[1].legend()
axs[1].grid(True)

# Acceleration 그래프
axs[2].plot(time[2:], acceleration, 'g-', label='Acceleration', alpha=0.5)
axs[2].plot(time[2:], acceleration_smooth, 'purple', label='Smoothed Angular Acceleration')
axs[2].set_ylabel('Acceleration (axis-angle)')
axs[2].legend()
axs[2].grid(True)

# X축 레이블 설정
axs[2].set_xlabel('Time (s)')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(OUTPUT_FILENAME, dpi=300)
plt.close(fig)

print(f"Plot saved successfully to: {os.path.abspath(OUTPUT_FILENAME)}")
