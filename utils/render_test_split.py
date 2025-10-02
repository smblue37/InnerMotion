import os
from human_body_prior.body_model.body_model import BodyModel
import torch
from plot_3d_motion import plot_3d_motion_sample_1
import numpy as np

body_models_by_gender = {
    'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', num_betas=16, model_type='smplx'),
    'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', num_betas=16, model_type='smplx'),
}

# Options
TEST_SPLIT = ['SFU', 'HumanEva']
DATA_DIR = '/scratch2/smsm0307/AMASS_30fps/SMPLX-G'
BM = body_models_by_gender['male']
SFU_DATA_PATHS = []
HumanEva_DATA_PATHS = []
OUTPUT_DIR = '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/test/SFU'
SHAPE_DIM = 16
SFU_IDX = 0
HumanEva_IDX = 0

# check whether output directory exists
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Load test data
for split in TEST_SPLIT:
    split_data_dir = os.path.join(DATA_DIR, split)
    # iterate directories in split_data_dir
    for dir_name in os.listdir(split_data_dir):
        dir_path = os.path.join(split_data_dir, dir_name)
        if os.path.isdir(dir_path):
            # iterate files in dir_path
            for filename in os.listdir(dir_path):
                if filename.endswith('.npz'):
                    file_path = os.path.join(dir_path, filename)
                    if split == 'SFU':
                        SFU_DATA_PATHS.append(file_path)
                    elif split == 'HumanEva':
                        HumanEva_DATA_PATHS.append(file_path)

# SFU_DATA_PATHS = SFU_DATA_PATHS[:40]
# HumanEva_DATA_PATHS = HumanEva_DATA_PATHS[:20]
print(f"Length of SFU data : {len(SFU_DATA_PATHS)}") # 40
print(f"Length of HumanEva data : {len(HumanEva_DATA_PATHS)}") # 20

# SFU 80 initial states = each sequence would be sampled 2-frame
# HumanEva 160 initial states = each sequence would be sampled 8-frame

# for path in SFU_DATA_PATHS:
#     # get file name from path except extension
#     name = os.path.splitext(os.path.basename(path))[0]
#     print(f"name: {name}")
#     # output_path = os.path.join(OUTPUT_DIR, name)
#     # if not os.path.exists(output_path):
#     #     os.makedirs(output_path)
    
#     print(f"Loading data from: {path}")
#     data = np.load(path, allow_pickle=True)
#     print(f"Data keys: {data.files}")
    
#     pose_body = torch.from_numpy(data['pose_body'])
#     root_trans = torch.from_numpy(data['trans'])
#     root_orient = torch.from_numpy(data['root_orient'])

#     LENGTH = pose_body.shape[0]
#     if LENGTH <= 90:
#         # raise ValueError(f"Sequence length {LENGTH} is too short, must be > 240")
#         print(f"Sequence length {LENGTH} is too short, must be > 240")
#         continue
#     else:
#         window = LENGTH - 90 + 1
#         # sampling 2 numbers from 0 to window
#         rng = np.random.default_rng(seed=42)
#         sample_indices = rng.choice(window, size=2, replace=False)
#         print(f"Sampled indices: {sample_indices}")
    
#     if SFU_IDX >= 80:
#         break
#     else:
#         SFU_IDX += 2

#     for index in sample_indices:
#         output_path = os.path.join(OUTPUT_DIR, f"{name}_{index}")
#         if not os.path.exists(output_path):
#             os.makedirs(output_path)
#         print(f"Sampling index: {index}")
#         pose_body_sample = pose_body[index:index+90]
#         root_trans_sample = root_trans[index:index+90]
#         root_orient_sample = root_orient[index:index+90]

#         # betas = torch.from_numpy(data['betas']).repeat(pose_body.shape[0], 1)
#         betas = torch.randn(SHAPE_DIM)
#         betas_repeat = betas.unsqueeze(0).repeat(90, 1)
#         print(betas_repeat.shape)

#         bodyconfig = {}
#         bodyconfig['pose_body'] = pose_body_sample.float()
#         bodyconfig['trans'] = root_trans_sample.float()
#         bodyconfig['root_orient'] = root_orient_sample.float()
#         bodyconfig['betas'] = betas_repeat.float()
        
#         smplx_out = BM(return_verts=True, **bodyconfig)
#         joints = smplx_out.Jtr[:, :22, :]
#         print(joints.shape)

#         motion = joints.permute(1, 2, 0).unsqueeze(0) # (T, 22, 3)
#         motion = motion.cpu().numpy()

#         print('motions shape:', motion.shape) # [5, 24, 3, 240] (B, J, F, T)

#         npy_path = os.path.join(output_path, 'results.npy')
#         print(f"saving results file to [{npy_path}]")
#         np.save(npy_path, {'motion': motion, 'samples': pose_body_sample.cpu().numpy()})

#         img_path = os.path.join(output_path, f'{name}.mp4')
#         joints = motion.transpose(0, 3, 1, 2)
#         print(f"joints shape: {joints.shape}")
#         # joints_vel would be zero tensors that have shape of [B, T, J=22, 3]
#         joints_vel = torch.zeros_like(torch.from_numpy(joints)).numpy()

#         plot_3d_motion_sample_1(
#             save_path=img_path,
#             joints_batch=joints,  # [B, T, J=22, 3]
#             velocities_batch=joints_vel,
#             input_index=[],
#             title="Batch Motion",
#             figsize=(8, 8),
#             fps=30
#         )
        
OUTPUT_DIR = '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/test/HumanEva'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
        
for path in HumanEva_DATA_PATHS:
    # get file name from path except extension
    name = os.path.splitext(os.path.basename(path))[0]
    print(f"name: {name}")
    # output_path = os.path.join(OUTPUT_DIR, name)
    # if not os.path.exists(output_path):
    #     os.makedirs(output_path)
    
    print(f"Loading data from: {path}")
    data = np.load(path, allow_pickle=True)
    print(f"Data keys: {data.files}")
    
    pose_body = torch.from_numpy(data['pose_body'])
    root_trans = torch.from_numpy(data['trans'])
    root_orient = torch.from_numpy(data['root_orient'])

    LENGTH = pose_body.shape[0]
    if LENGTH <= 90:
        raise ValueError(f"Sequence length {LENGTH} is too short, must be > 90")
    else:
        window = LENGTH - 90 + 1
        # sampling 4 numbers from 0 to window
        rng = np.random.default_rng(seed=42)
        sample_indices = rng.choice(window, size=4, replace=False)
        print(f"Sampled indices: {sample_indices}")

    if HumanEva_IDX >= 160:
        break
    else:
        HumanEva_IDX += 8

    for index in sample_indices:
        output_path = os.path.join(OUTPUT_DIR, f"{name}_{index}")
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        print(f"Sampling index: {index}")
        pose_body_sample = pose_body[index:index+90]
        root_trans_sample = root_trans[index:index+90]
        root_orient_sample = root_orient[index:index+90]

        # betas = torch.from_numpy(data['betas']).repeat(pose_body.shape[0], 1)
        betas = torch.randn(SHAPE_DIM)
        betas_repeat = betas.unsqueeze(0).repeat(90, 1)
        print(betas_repeat.shape)

        bodyconfig = {}
        bodyconfig['pose_body'] = pose_body_sample.float()
        bodyconfig['trans'] = root_trans_sample.float()
        bodyconfig['root_orient'] = root_orient_sample.float()
        bodyconfig['betas'] = betas_repeat.float()
        
        smplx_out = BM(return_verts=True, **bodyconfig)
        joints = smplx_out.Jtr[:, :22, :]
        print(joints.shape)

        motion = joints.permute(1, 2, 0).unsqueeze(0) # (T, 22, 3)
        motion = motion.cpu().numpy()

        print('motions shape:', motion.shape) # [5, 24, 3, 240] (B, J, F, T)

        npy_path = os.path.join(output_path, 'results.npy')
        print(f"saving results file to [{npy_path}]")
        np.save(npy_path, {'motion': motion, 'samples': pose_body_sample.cpu().numpy()})

        img_path = os.path.join(output_path, f'{name}.mp4')
        joints = motion.transpose(0, 3, 1, 2)
        print(f"joints shape: {joints.shape}")
        # joints_vel would be zero tensors that have shape of [B, T, J=22, 3]
        joints_vel = torch.zeros_like(torch.from_numpy(joints)).numpy()

        plot_3d_motion_sample_1(
            save_path=img_path,
            joints_batch=joints,  # [B, T, J=22, 3]
            velocities_batch=joints_vel,
            input_index=[],
            title="Batch Motion",
            figsize=(8, 8),
            fps=30
        )