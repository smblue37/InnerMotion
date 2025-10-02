# In this code, I will test two different velocities
# Method 1: predicted velocity by model
# Method 2: computed velocity from differences

import numpy as np
from sample.perturb_vel_sample import main as perturb_vel
from utils.parser_util import generate_args, train_args
from utils.fixseed import fixseed
import os
import torch
from human_body_prior.body_model.body_model import BodyModel
from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix

# python -m test_two_vels.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805/model000840000.pt

# 0. Configs
MODEL_PATH = '/scratch2/smsm0307/human_motion/models_lockedhead/smplx'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
body_models_by_gender = {
    'male': BodyModel(bm_fname=f'{MODEL_PATH}/SMPLX_MALE.npz', model_type='smplx', num_betas=16).to(device),
    'female': BodyModel(bm_fname=f'{MODEL_PATH}/SMPLX_FEMALE.npz', model_type='smplx', num_betas=16).to(device),
}
BM = body_models_by_gender['male']

# 1. generate motions by pre-trained model
OUTPUT_DIR = '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/sanity_check'
MODEL_FILE_NAME = 'velocity_samples'
gen_args = generate_args()
gen_args.autoregressive = True
gen_args.output_dir = os.path.join(OUTPUT_DIR, MODEL_FILE_NAME)
gen_args.num_samples = 1
gen_args.motion_length = 8 # sampling 8 seconds of motion = 240 frames

# for acc
# gen_args.using_acceleration = True
# for indep_acc
# gen_args.using_acceleration_condition = True

gen_args.input_text = gen_args.text_prompt = gen_args.action_file = gen_args.action_name = gen_args.dynamic_text_path = ''
if gen_args.multi_target_cond:
    gen_args.sampling_mode = 'goal'
    gen_args.target_joint_source = 'data'
# print(f'[DEBUG] gen_args: {gen_args}') 

gen_args.action_velocity_scale = 1

if os.path.exists(gen_args.output_dir):
    print("Already exists")
else:
    all_sample_save_path = perturb_vel(gen_args)

# 2. load generated motions
MOTION_PATH = os.path.join(gen_args.output_dir, 'results.npy')
motion = np.load(MOTION_PATH, allow_pickle=True)
motion = motion.item()['samples'] # (1, 267, 1, 240)
motion = torch.from_numpy(motion).squeeze(2).squeeze(0)
print(f"[DEBUG] motion: {motion.shape}") # [267, 240]

# Method 1: predicted velocity by model
predicted_velocity = motion[201:, :]
print(f"[DEBUG] predicted_velocity: {predicted_velocity.shape}") # [66, 240]

# Method 2: computed velocity from differences
# does joint position derived from SMPLX?

# Method 2-1: using predicted position
computed_velocity = motion[135:201, 1:] - motion[135:201, :-1]
print(f"[DEBUG] computed_velocity: {computed_velocity.shape}") # [66, 239]

# Method 2-2: position by forwarding SMPLX
translation = motion[:3, :].transpose(0, 1)
root_orient = motion[3:9, :].transpose(0, 1)
print(f"[DEBUG] root_orient: {root_orient.shape}")
root_orient = matrix_to_axis_angle(rotation_6d_to_matrix(root_orient))
joint_rotation = motion[9:135, :].transpose(0, 1).reshape(-1, 6)
print(f"[DEBUG] joint_rotation: {joint_rotation.shape}")
joint_rotation = matrix_to_axis_angle(rotation_6d_to_matrix(joint_rotation)).reshape(-1, 63)
betas = torch.zeros(16)
betas_repeat = betas.unsqueeze(0).repeat(240, 1)
print(joint_rotation.shape)

bodyconfig = {}
bodyconfig['pose_body'] = joint_rotation.to(device)
bodyconfig['trans'] = translation.to(device)
bodyconfig['root_orient'] = root_orient.to(device)
bodyconfig['betas'] = betas_repeat.to(device)
smplx_out = BM(return_verts=True, **bodyconfig)
joints = smplx_out.Jtr[:, :22, :].reshape(-1, 66)
computed_velocity_2 = (joints[1:] - joints[:-1]).transpose(0, 1)
print(f"[DEBUG] computed_velocity_2: {computed_velocity_2.shape}")

# 3. Compare velocities
print("Predicted Vel vs Computed Vel (2-1)")
print(torch.allclose(predicted_velocity[:, 1:16], computed_velocity[:, 1:16], atol=1e-4))
print(torch.mean(torch.abs(predicted_velocity[:, 1:16] - computed_velocity[:, 1:16])))
print(torch.max(torch.abs(predicted_velocity[:, 1:16] - computed_velocity[:, 1:16])))

print("Predicted Vel vs Computed Vel (2-2)")
print(torch.allclose(predicted_velocity[:, 1:16], computed_velocity_2[:, 1:16].cpu(), atol=1e-4))
print(torch.mean(predicted_velocity[:, 1:16]))
print(torch.mean(torch.abs(predicted_velocity[:, 1:16] - computed_velocity_2[:, 1:16].cpu())))
print(torch.max(torch.abs(predicted_velocity[:, 1:16] - computed_velocity_2[:, 1:16].cpu())))

print("Computed Vel (2-2) vs Computed Vel (2-1)")
print(torch.allclose(computed_velocity_2[:, 1:16].cpu(), computed_velocity[:, 1:16], atol=1e-4))
print(torch.mean(torch.abs(computed_velocity_2[:, 1:16].cpu() - computed_velocity[:, 1:16])))
print(torch.max(torch.abs(computed_velocity_2[:, 1:16].cpu() - computed_velocity[:, 1:16])))
