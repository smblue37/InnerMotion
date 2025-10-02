import os
import numpy as np
from utils.canonicalize_humanml3d_smplx import canonicalize
from pytorch3d import transforms
import human_body_prior
from human_body_prior.body_model.body_model import BodyModel
# from smplx import SMPLX
# import smplx
import torch
import argparse
# from utils.rotation_conversions import matrix_to_rotation_6d, axis_angle_to_matrix

parser = argparse.ArgumentParser(
    description="Compute sum, sum_of_squares, and count for all .npz under a single AMASS subdirectory."
)
parser.add_argument(
    "--amass_root",
    type=str,
    default="/scratch2/smsm0307/AMASS_30fps/SMPLX-G",
    help="AMASS 루트 디렉토리 경로"
)
parser.add_argument(
    "--subdir_dir",
    type=str,
    required=True,
    help="AMASS_ROOT 아래의 처리할 서브디렉토리 이름 (예: Subject01)"
)
parser.add_argument(
    "--save_dir",
    type=str,
    required=True,
    help="저장할 경로"
)
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
AMASS_ROOT = args.amass_root
SUBDIR     = args.subdir_dir
SAVE_DIR   = args.save_dir
WINDOW_SIZE  = 18
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ─────────────────────────────────────────────────────────────────────────────
D = 333

# model_path = '/scratch2/smsm0307/human_motion/models_lockedhead/smplx'

body_models_by_gender = {
    'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx', num_betas=16).to(device),
    'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx', num_betas=16).to(device),
}

segment_len = 18
input_len = 1
target_len = 15
seq_num = 0

TOP_DIR = os.path.join(AMASS_ROOT, SUBDIR)

for entry in os.listdir(TOP_DIR):
    TARGET_DIR = os.path.join(TOP_DIR, entry)
    if not os.path.isdir(TARGET_DIR):
        continue
    print(f"Processing directory: {TARGET_DIR}")
    
    sum_all = torch.zeros((D,), dtype=torch.float64, device=device)
    sum_of_squares = torch.zeros((D,), dtype=torch.float64, device=device)
    N_total         = 0
    
    if not os.path.isdir(TARGET_DIR):
        raise ValueError(f"지정한 서브디렉토리가 없습니다: {TARGET_DIR}")

    for root, dirs, files in os.walk(TARGET_DIR):
        for fname in files:
            if not fname.endswith(".npz"):
                continue
            seq_num += 1
            print(f"Processing sequence {seq_num}...")
            npz_path = os.path.join(root, fname)
            print(f"Processing file: {npz_path}")
            raw     = np.load(npz_path, allow_pickle=True)
            full_raw_poses = torch.from_numpy(raw['poses']).to(device)
            full_raw_trans = torch.from_numpy(raw['trans']).to(device)
            gender = str(raw['gender'].item())
            betas = torch.from_numpy(raw['betas']).to(device)
            print(f"[DEBUG] betas shape: {betas.shape}")
            bm = body_models_by_gender[gender]

            T = raw['poses'].shape[0]   
            S = T - segment_len + 1
            window_size = input_len + target_len + 2
            print(f"[DEBUG] T: {T}, S: {S}, window_size: {window_size}")
            
            for i in range(S):
                start_frame = i
                raw_poses = full_raw_poses[start_frame:start_frame + window_size]
                raw_trans = full_raw_trans[start_frame:start_frame + window_size]
                
                raw_poses = raw_poses.unsqueeze(0).float()
                raw_trans = raw_trans.unsqueeze(0).float()
                
                with torch.no_grad():
                    trans, poses, *rests = canonicalize(raw_trans, raw_poses, bm, betas=betas.unsqueeze(0).float())
                    
                    trans = trans.squeeze(0)
                    poses = poses.squeeze(0)
                    print('trans shape: ', trans.shape)
                    print('poses shape: ', poses.shape)
                    betas_flat = betas.unsqueeze(0).repeat(poses.shape[0], 1).float()

                    bodyconfig = {}
                    bodyconfig['pose_body'] = poses[:, 3:66]
                    bodyconfig['trans'] = trans[:, :]
                    bodyconfig['root_orient'] = poses[:, :3]
                    bodyconfig['betas'] = betas_flat.to(device=poses.device)
                    smplx_out = bm(return_verts=True, **bodyconfig)

                    joints = smplx_out.Jtr[:, :22, :]  # (18, 22, 3)
                    vel = joints[1:] - joints[:-1]  # (17, 22, 3)
                    acc = vel[1:] - vel[:-1]  # (16, 22, 3)
                    # joints shape: torch.Size([18, 127, 3]), vel shape: torch.Size([17, 127, 3])
                    # acc shape: torch.Size([16, 127, 3])
                    # print(f"joints shape: {joints.shape}, vel shape: {vel.shape}")
                    # print(f"acc shape: {acc.shape}")
                    
                    # 1. root translation
                    root_translation = trans #(17, 3)
                    # 2. root rotation (6D representation)
                    root_rotation = poses[:, :3]  # (17, 3)
                    rr_matrix = transforms.axis_angle_to_matrix(root_rotation)  # (17, 3, 3)
                    root_rotation = transforms.matrix_to_rotation_6d(rr_matrix)  # (17, 3, 2)
                    # root_rotation = rr_matrix[:, :, :2].reshape(-1, 6)  # (17, 3, 2) -> (17, 6)
                    
                    # 3. joint rotations (6D representation)
                    joint_rotations = poses[:, 3:66].reshape(-1, 21, 3)  # (17, 21, 3)
                    jr_matrix = transforms.axis_angle_to_matrix(joint_rotations)  # (17, 21, 3, 3)
                    joint_rotations = transforms.matrix_to_rotation_6d(jr_matrix)  # (17, 21, 3, 2)
                    # joint_rotations = jr_matrix[:, :, :, :2].reshape(-1, 21, 6)  # (17, 21, 3, 2) -> (17, 21, 6)
                    
                    # 4. joint positions
                    joint_positions = joints[:16, :22, :]  # (18, 22, 3)
                    
                    # 5. joint velocities
                    joint_velocities = vel[:16, :22, :]  # (17, 22, 3)
                    
                    joint_accelerations = acc[:16, :22, :]  # (16, 22, 3)

                    # (17, 21, 6) -> (17, 21*6)
                    unfold_joint_rotations = joint_rotations.reshape(18, -1)[:16,:]  # (17, 21*6)
                    # unfold_joint_positions = joint_positions.reshape(18, -1)[:16,:]  # (17, 22*3)
                    # unfold_joint_velocities = joint_velocities.reshape(17, -1)  # (16, 22*3)
                    unfold_joint_positions = joint_positions.reshape(16, -1)
                    unfold_joint_velocities = joint_velocities.reshape(16, -1)  # (16, 22*3)
                    unfold_joint_accelerations = joint_accelerations.reshape(16, -1)  # (16, 22*3)
                    
                    root_translation = root_translation[:16, :]  # (16, 3)
                    root_rotation = root_rotation[:16, :]  # (16, 6)
                    
                    all_representations = torch.cat([
                        root_translation, 
                        root_rotation, 
                        unfold_joint_rotations, 
                        unfold_joint_positions,
                        unfold_joint_velocities,
                        unfold_joint_accelerations
                    ], dim=1)
                    # all_representations shape: torch.Size([16, 333])
                    print(f"all_representations shape: {all_representations.shape}")
                        
                    # sum_vec shape: torch.Size([333])
                    # sum_sqr shape: torch.Size([333])
                    # all_representations.shape: torch.Size([16, 333])
                    # N_total 15472
                        
                    sum_vec = all_representations.sum(dim=0).to(torch.float64)        
                    print("sum_vec shape:", sum_vec.shape)   
                    sum_sqr = (all_representations * all_representations).sum(dim=0).to(torch.float64)
                    print("sum_sqr shape:", sum_sqr.shape)
                    
                    sum_all        += sum_vec
                    sum_of_squares += sum_sqr
                    
                    # sum_all        += all_representations.sum(axis=0)
                    # print("shape", all_representations.sum(axis=0).shape)
                    # sum_of_squares += (all_representations ** 2).sum(axis=0)
                    print('all_representations.shape:', all_representations.shape)
                    N_total += all_representations.shape[0]
                    print("N_total", N_total)


    sum_all_cpu        = sum_all.cpu().numpy()        # shape: (267,)
    sum_of_squares_cpu = sum_of_squares.cpu().numpy() # shape: (267,)

    print("N_total:", N_total)

    mean_all = sum_all_cpu / N_total                       # (267,)
    var_all  = sum_of_squares_cpu / N_total - (mean_all ** 2)
    print("mean_all shape:", mean_all)
    print("var_all shape:", var_all.shape)
    var_all  = np.maximum(var_all, 1e-12)
    print("var_all after max shape:", var_all.shape)
    std_all  = np.sqrt(var_all)                            # (267,)


    STATS_ROOT = SAVE_DIR
    os.makedirs(os.path.join(STATS_ROOT, SUBDIR), exist_ok=True)
    save_path = os.path.join(STATS_ROOT, SUBDIR, f"stats_{entry}.npz")
    print(f"Saving stats for {SUBDIR} to: {save_path}")

    np.savez(
        save_path,
        sum_all=sum_all_cpu,
        sum_of_squares=sum_of_squares_cpu,
        count=np.array(N_total, dtype=np.int64),
        mean=mean_all,
        std=std_all
    )

    # 결과 출력
    print(f"Saved stats for {SUBDIR} to: {save_path}")
    print(f"모든 시퀀스·모든 슬라이딩 윈도우 내 누적 프레임 수 N_total = {N_total}")
    print(f"Feature 차원 D = {D}")
    print("Global Mean shape:", mean_all.shape, "Global Std shape:", std_all.shape)
    print("Global Mean 예시 (처음 5개):", mean_all[:5])
    print("Global Std  예시 (처음 5개):", std_all[:5])
