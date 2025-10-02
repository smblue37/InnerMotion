# 1. load the raw data (/scratch2/smsm0307/AMASS_30fps/SMPLX-G/SFU/0018/0018_TraditionalChineseDance001_stageii.npz)
# 2. preprocess the data
# 3. canonicalize the data and save it to a new file
# 4. recover the data from the canonicalized data
# 5. save the recovered data to a new file
# if recovered data is not equal to the original data, my method is not correct

import numpy as np
import torch
import smplx 
from utils.canonicalize_humanml3d_smplx import canonicalize_sequence_for_sampler, decanonicalize_sequence_for_sampler, canonicalize, decanonicalize
from human_body_prior.body_model.body_model import BodyModel

def load_and_preprocess_data(input_file):
    """
    Loads the raw data from the given file and preprocesses it.
    Returns poses, betas, trans, gender.
    """
    data = np.load(input_file, allow_pickle=True)
    poses = data['poses']
    trans = data['trans']
    betas = data['betas']
    gender = data['gender'].item() if isinstance(data['gender'], np.ndarray) else data['gender']
    
    # start_frame = 10
    # window_size = 50
    # poses = poses[start_frame:start_frame + window_size]
    # trans = trans[start_frame:start_frame + window_size]
    
    return (poses, trans, betas, gender)

def canonicalize_data(processed_data, output_file, body_models_by_gender, device):
    poses, trans, betas, gender = processed_data
    
    data = np.load('/scratch2/smsm0307/AMASS_30fps/SMPLX-G/SFU/0018/0018_TraditionalChineseDance001_stageii.npz', allow_pickle=True)
    
    # Convert poses to torch tensor
    poses_tensor = torch.tensor(poses, dtype=torch.float32).unsqueeze(0).to(device)
    trans_tensor = torch.tensor(trans, dtype=torch.float32).unsqueeze(0).to(device)
    print(f"poses_tensor shape: {poses_tensor.shape}")
    print(f"trans_tensor shape: {trans_tensor.shape}")
    
    # canon_trans, canon_poses, transf_rotmat, transf_transl, delta_T = canonicalize_sequence_for_sampler(trans_tensor, poses_tensor, body_models_by_gender[gender])
    canon_trans, canon_poses, transf_rotmat, transf_transl, delta_T = canonicalize(trans_tensor, poses_tensor, body_models_by_gender[gender])
    
    print(f"canon_trans shape: {canon_trans.shape}")
    print(f"canon_poses shape: {canon_poses.shape}")
    print(f"transf_rotmat shape: {transf_rotmat.shape}")
    print(f"transf_transl shape: {transf_transl.shape}")
    print(f"delta_T shape: {delta_T.shape}")
    
    # convert torch to numpy
    poses = canon_poses.detach().cpu().numpy()
    trans = canon_trans.detach().cpu().numpy()

    canon_data = {k: data[k] for k in data.files}
    data.close()
    
    canon_data['poses'] = poses.squeeze(0)
    canon_data['trans'] = trans.squeeze(0)
    np.savez(output_file, **canon_data)
    # canonicalize 확인 완료
    
    return (canon_trans, canon_poses, transf_rotmat, transf_transl, delta_T), canon_data

def recover_data(canonical_poses, canon_data, output_file, device):
    """
    Recover the data from the canonicalized poses.
    This is a placeholder function, implement your recovery logic here.
    """
    canon_trans, canon_poses, transf_rotmat, transf_transl, delta_T = canonical_poses
    
    # recover world coordinates from canonical poses
    # orig_trans, orig_poses = decanonicalize_sequence_for_sampler(canon_trans, canon_poses, transf_rotmat, transf_transl, delta_T) # (B, T, 3), (B, T, 165)
    
    print(f"canon_trans shape: {canon_trans.shape}")
    print(f"canon_poses shape: {canon_poses.shape}")
    print(f"transf_rotmat shape: {transf_rotmat.shape}")
    print(f"transf_transl shape: {transf_transl.shape}")
    print(f"delta_T shape: {delta_T.shape}")
    
    orig_trans, orig_poses = decanonicalize(transf_rotmat, transf_transl, canon_trans, canon_poses, delta_T)
    
    canon_data['poses'] = orig_poses.detach().cpu().numpy().squeeze(0)
    canon_data['trans'] = orig_trans.detach().cpu().numpy().squeeze(0)
    np.savez(output_file, **canon_data)
    # decanonicalize 확인 완료
    # return canonical_poses

# write main function
if __name__ == "__main__":
    input_file = '/scratch2/smsm0307/AMASS_30fps/SMPLX-G/SFU/0018/0018_TraditionalChineseDance001_stageii.npz'
    canonical_file = '/scratch2/smsm0307/human_motion/motion-diffusion-model/sample_canonicalized_250714.npz'
    recovered_file = '/scratch2/smsm0307/human_motion/motion-diffusion-model/sample_recovered_250714.npz'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')    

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
        ).to(device).eval()
        for gender in ['male', 'female', 'neutral']
    }
    
    body_models_by_gender = {
        'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx').to(device),
        'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx').to(device),
    }

    processed_data = load_and_preprocess_data(input_file)
    canonical_poses, canon_data = canonicalize_data(processed_data, canonical_file, body_models_by_gender, device)
    recover_data(canonical_poses, canon_data, recovered_file, device)
    
    # print(f"Canonicalized data saved to {canonical_file}")
    # print(f"Shape of canonical poses: {canonical_poses.shape}")