# GT 전체를 canonicalize한 결과와,
# GT 전체를 canonicalize한 뒤 segment별로 또 canonicalize를 한 뒤 decanonicalize한 결과가 동일한지 확인해야 함
# 후자 = autoregressive sampler의 방법임
# 1. GT canonicalize
# 2. copy canon-ed GT and segment it
# 3. segmented GT canonicalize
# 4. segmented GT decanonicalize
# 5. compare GT canonicalize vs segmented GT decanonicalize

import os
import numpy as np
import torch
import smplx 
from utils.canonicalize_humanml3d_smplx import canonicalize_sequence_for_sampler, decanonicalize_sequence_for_sampler, canonicalize_sequence_for_sampler_batch
from utils.rotation_conversions import rotation_6d_to_matrix, matrix_to_rotation_6d, matrix_to_axis_angle, axis_angle_to_matrix
from human_body_prior.body_model.body_model import BodyModel
from copy import deepcopy
from utils.plot_3d_motion import plot_3d_motion_smplx_for_sanity

def load_data(input_file):
    """
    Loads the raw data from the given file and preprocesses it.
    Returns poses, betas, trans, gender.
    """
    data = np.load(input_file, allow_pickle=True)
    poses = data['poses']
    trans = data['trans']
    betas = data['betas']
    gender = data['gender'].item() if isinstance(data['gender'], np.ndarray) else data['gender']
    
    return (poses, trans, betas, gender)

def gt_canon(data):
    poses, trans, betas, gender = data
    
    poses_tensor = torch.tensor(poses, dtype=torch.float32).unsqueeze(0)
    trans_tensor = torch.tensor(trans, dtype=torch.float32).unsqueeze(0)
    print(f"poses_tensor shape: {poses_tensor.shape}")
    print(f"trans_tensor shape: {trans_tensor.shape}")
    
    canon_trans, canon_poses, transf_rotmat, transf_transl, delta_T = canonicalize_sequence_for_sampler(trans_tensor, poses_tensor, body_models_by_gender[gender])
    print(f"canon_trans shape: {canon_trans.shape}")
    print(f"canon_poses shape: {canon_poses.shape}")
    
    trans = canon_trans.squeeze(0)
    poses = canon_poses.squeeze(0)
    
    model_path = '/scratch2/smsm0307/human_motion/models_lockedhead/smplx'
    smplx_models_by_gender = {
        gender: smplx.create(
            model_path=model_path + '/SMPLX_' + gender.upper() + '.npz',
            model_type='smplx',
            gender=gender,
            use_pca=False,
            ext='npz',
            batch_size=1
        ).eval()
        for gender in ['male', 'female', 'neutral']
    }
    
    smplx_model = smplx_models_by_gender[gender].eval()
    
    default_betas = smplx_model.betas.view(-1)
    default_expression = smplx_model.expression.view(-1)
    betas_batch  = default_betas.unsqueeze(0).expand(poses.shape[0], -1)
    expr_batch   = default_expression.unsqueeze(0).expand(poses.shape[0], -1)
    
    print(poses.device)
    
    out = smplx_model(
        global_orient   = poses[:, :3],
        body_pose       = poses[:, 3:66],
        left_hand_pose  = poses[:, 66:111],
        right_hand_pose = poses[:, 111:156],
        jaw_pose        = poses[:, 156:159],
        leye_pose       = poses[:, 159:162],
        reye_pose       = poses[:, 162:165],
        transl          = trans,
        betas           = betas_batch,
        expression      = expr_batch
    )
    
    joints = out.joints[:, :22, :]
    print(joints.shape)
    
    if os.path.exists("/scratch2/smsm0307/human_motion/motion-diffusion-model/gt_canon.mp4"):
        print('gt mp4 exists')
    else:
        plot_3d_motion_smplx_for_sanity(
            save_path='/scratch2/smsm0307/human_motion/motion-diffusion-model/gt_canon.mp4',
            joints=joints, # shape (T, 22, 3)이어야 함
            title=f"sample",
            figsize=(4,4),
            fps=30
        ) 
    
    return trans, poses, gender
    

def ar_sampler(gt_trans, gt_poses, gender):
    """
    Autoregressive sampler that segments the canonicalized data.
    This is a placeholder function, implement your sampling logic here.
    """
    # raw -> canonical -> normal -> model -> de-normal -> de-canonical
        
    stats_path = '/scratch2/smsm0307/AMASS_30fps/global_stats.npz'
    stats = np.load(stats_path, allow_pickle=True)
    global_mean = torch.from_numpy(stats['global_mean'])[:201]  # 267 -> 201
    global_std  = torch.from_numpy(stats['global_std'])[:201]
    print('global_mean:', global_mean.shape)

    print(f"poses shape: {gt_poses.shape}")
    print(f"trans shape: {gt_trans.shape}")
    
    model_path = '/scratch2/smsm0307/human_motion/models_lockedhead/smplx'
    smplx_models_by_gender = {
        gender: smplx.create(
            model_path=model_path + '/SMPLX_' + gender.upper() + '.npz',
            model_type='smplx',
            gender=gender,
            use_pca=False,
            ext='npz',
            batch_size=1
        ).eval()
        for gender in ['male', 'female', 'neutral']
    }

    body_models_by_gender = {
        'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx'),
        'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx'),
    }
    bm = body_models_by_gender[gender]
    
    # GT sequence를 segment할 건데, segment끼리 한 frame씩 겹치게 할 것
    # 그리고 각 segment마다 start index, end index를 저장할 것
    segment_size = 30
    overlap_size = 1  # Overlap of 1 frame between segments
    num_segments = (gt_poses.shape[0] - segment_size) // (segment_size - overlap_size) + 2
    start_indices = []
    end_indices = []
    
    smplx_model = smplx_models_by_gender[gender].eval()
    
    for i in range(num_segments):
        start_idx = i * (segment_size - overlap_size)
        end_idx = start_idx + segment_size - 1
        if end_idx > gt_poses.shape[0]:
            end_idx = gt_poses.shape[0] - 1
        start_indices.append(start_idx)
        end_indices.append(end_idx)
    print('start_indices:', start_indices)
    print('end_indices:', end_indices)
    
    prefix = None
    poses_buf = []
    trans_buf = []
    
    for i in range(num_segments):
        print(f"Processing segment {i}")
        start_idx = start_indices[i]
        end_idx = end_indices[i]
        
        # segment_poses = torch.from_numpy(gt_poses[start_idx:end_idx + 1]).float() # (30, 165)
        # segment_trans = torch.from_numpy(gt_trans[start_idx:end_idx + 1]).float() # (30, 3)
        segment_poses = gt_poses[start_idx:end_idx + 1] # (30, 165)
        segment_trans = gt_trans[start_idx:end_idx + 1] # (30, 3)

        
        if i == 0:
            # 첫 번째 segment는 prefix가 없으므로 그냥 preprocessing 후 지정
            trans_buf.append(segment_trans[:-1])
            poses_buf.append(segment_poses[:-1])
        else:
            # 두 번째 segment부터는 prefix를 이전 segment의 마지막 
            segment_poses = segment_poses.unsqueeze(0)
            segment_trans = segment_trans.unsqueeze(0)
            canon_segment_trans, canon_segment_poses, transf_rotmat, transf_transl, delta_T = canonicalize_sequence_for_sampler(segment_trans, segment_poses, bm)
            orig_trans, orig_poses = decanonicalize_sequence_for_sampler(canon_segment_trans, canon_segment_poses, transf_rotmat, transf_transl, delta_T)
            orig_trans = orig_trans.squeeze(0)
            orig_poses = orig_poses.squeeze(0)
            trans_buf.append(orig_trans[:-1])
            poses_buf.append(orig_poses[:-1])
            
    print(f"Total segments processed: {len(trans_buf)}")
    full_trans = torch.cat(trans_buf, dim=0)
    full_poses = torch.cat(poses_buf, dim=0)
    
    print(f"full_trans : {full_trans.shape}")
    

    model_path = '/scratch2/smsm0307/human_motion/models_lockedhead/smplx'
    smplx_models_by_gender = {
        gender: smplx.create(
            model_path=model_path + '/SMPLX_' + gender.upper() + '.npz',
            model_type='smplx',
            gender=gender,
            use_pca=False,
            ext='npz',
            batch_size=1
        ).eval()
        for gender in ['male', 'female', 'neutral']
    }
    
    default_betas = smplx_model.betas.view(-1)
    default_expression = smplx_model.expression.view(-1)
    betas_batch  = default_betas.unsqueeze(0).expand(full_poses.shape[0], -1)
    expr_batch   = default_expression.unsqueeze(0).expand(full_poses.shape[0], -1)
    
    out = smplx_model(
        global_orient   = full_poses[:, :3],
        body_pose       = full_poses[:, 3:66],
        left_hand_pose  = full_poses[:, 66:111],
        right_hand_pose = full_poses[:, 111:156],
        jaw_pose        = full_poses[:, 156:159],
        leye_pose       = full_poses[:, 159:162],
        reye_pose       = full_poses[:, 162:165],
        transl          = full_trans,
        betas           = betas_batch,
        expression      = expr_batch
    )
    
    joints = out.joints[:, :22, :]
    print(joints.shape)
    
    
    if os.path.exists("/scratch2/smsm0307/human_motion/motion-diffusion-model/segment_canon.mp4"):
        print('segment mp4 exists')
    else:
        plot_3d_motion_smplx_for_sanity(
            save_path='/scratch2/smsm0307/human_motion/motion-diffusion-model/segment_canon.mp4',
            joints=joints, # shape (T, 22, 3)이어야 함
            title=f"sample",
            figsize=(4,4),
            fps=30
        ) 
        
    return full_trans, full_poses
    

# write main function
if __name__ == "__main__":
    input_file = '/scratch2/smsm0307/AMASS_30fps/SMPLX-G/SFU/0018/0018_TraditionalChineseDance001_stageii.npz'
    canonical_file = '/scratch2/smsm0307/human_motion/motion-diffusion-model/canon_sanity.npz'
    recovered_file = '/scratch2/smsm0307/human_motion/motion-diffusion-model/canon_canon_sanity.npz'
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')    

    # Initialize SMPLX model
    model_path = '/scratch2/smsm0307/human_motion/models_lockedhead/smplx'
    smplx_models_by_gender = {
        gender: smplx.create(
            model_path=model_path + '/SMPLX_' + gender.upper() + '.npz',
            model_type='smplx',
            gender=gender,
            use_pca=False,
            ext='npz',
            batch_size=1
        ).eval()
        for gender in ['male', 'female', 'neutral']
    }
    
    body_models_by_gender = {
        'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx'),
        'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx'),
    }

    # 1. full canon for GT
    GT_data = load_data(input_file)
    gt_canon_trans, gt_canon_poses, gender = gt_canon(GT_data)
    
    # 2. copy canon-ed GT and segment it
    full_trans, full_poses = ar_sampler(gt_canon_trans, gt_canon_poses, gender)
    
    print(full_trans[100] - gt_canon_trans[100])