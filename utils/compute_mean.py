import os
import numpy as np
from utils.canonicalize_humanml3d_smplx import canonicalize_sequence, forward_smplx, canonicalize
# from pytorch3d.transforms import axis_angle_to_matrix
import human_body_prior
from human_body_prior.body_model.body_model import BodyModel
from smplx import SMPLX
import smplx
import torch
import argparse
from utils.rotation_conversions import matrix_to_rotation_6d, axis_angle_to_matrix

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
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
AMASS_ROOT = args.amass_root
SUBDIR     = args.subdir_dir
WINDOW_SIZE  = 17
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ─────────────────────────────────────────────────────────────────────────────
TARGET_DIR = os.path.join(AMASS_ROOT, SUBDIR)

if not os.path.isdir(TARGET_DIR):
    raise ValueError(f"지정한 서브디렉토리가 없습니다: {TARGET_DIR}")

D = 267
# sum_all         = np.zeros((D,), dtype=np.float64)
# sum_of_squares  = np.zeros((D,), dtype=np.float64)
sum_all = torch.zeros((D,), dtype=torch.float64, device=device)
sum_of_squares = torch.zeros((D,), dtype=torch.float64, device=device)
N_total         = 0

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

segment_len = 17
input_len = 1
target_len = 15
seq_num = 0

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
        bm = body_models_by_gender[gender]
        smplx_model = smplx_models_by_gender[gender].eval()

        T = raw['poses'].shape[0]   
        S = T - segment_len + 1
        window_size = input_len + target_len + 1
        
        for i in range(S):
            start_frame = i
            
            raw_poses = full_raw_poses[start_frame:start_frame + window_size]
            raw_trans = full_raw_trans[start_frame:start_frame + window_size]
            
            # if isinstance(raw_trans, np.ndarray):
            #     raw_trans = torch.from_numpy(raw_trans).to(device)         # (17, 3)
            # if isinstance(raw_poses, np.ndarray):
            #     raw_poses = torch.from_numpy(raw_poses).to(device)         # (17, 165) 등

            raw_poses = raw_poses.unsqueeze(0).float()
            raw_trans = raw_trans.unsqueeze(0).float()
            # print('raw_poses.shape:', raw_poses.shape)
            # print('raw_trans.shape:', raw_trans.shape)
            
            with torch.no_grad():
                # trans, poses, betas = canonicalize_sequence(raw, raw_trans, raw_poses, bm)
                # print(f"[DEBUG] raw_trans device: {raw_trans.device}, raw_poses device: {raw_poses.device}")
                trans, poses, *rests = canonicalize(raw_trans, raw_poses, bm)
                # print('trans.shape:', trans.shape)
                # print('poses.shape:', poses.shape)
                
                # if isinstance(trans, np.ndarray):
                #     trans = torch.from_numpy(trans).to(device)         # (17, 3)
                # else:
                #     trans = trans.to(device)
                # if isinstance(poses, np.ndarray):
                #     poses = torch.from_numpy(poses).to(device)         # (17, 165) 등
                # else:
                #     poses = poses.to(device)
                
                trans = trans.squeeze(0)
                poses = poses.squeeze(0)
                
                default_betas = smplx_model.betas
                default_expression = smplx_model.expression
                betas_batch = default_betas.expand(window_size, -1)  # (17, num_betas)
                expr_batch = default_expression.expand(window_size, -1)  # (17, num_expression)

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

                joints = out.joints  # (17, 22, 3)
                vel = joints[1:] - joints[:-1]  # (16, 22, 3)
                
                # 1. root translation
                root_translation = trans #(17, 3)
                # 2. root rotation (6D representation)
                root_rotation = poses[:, :3]  # (17, 3)
                rr_matrix = axis_angle_to_matrix(root_rotation)  # (17, 3, 3)
                root_rotation = matrix_to_rotation_6d(rr_matrix)  # (17, 3, 2)
                # root_rotation = rr_matrix[:, :, :2].reshape(-1, 6)  # (17, 3, 2) -> (17, 6)
                
                # 3. joint rotations (6D representation)
                joint_rotations = poses[:, 3:66].reshape(-1, 21, 3)  # (17, 21, 3)
                jr_matrix = axis_angle_to_matrix(joint_rotations)  # (17, 21, 3, 3)
                joint_rotations = matrix_to_rotation_6d(jr_matrix)  # (17, 21, 3, 2)
                # joint_rotations = jr_matrix[:, :, :, :2].reshape(-1, 21, 6)  # (17, 21, 3, 2) -> (17, 21, 6)
                
                # 4. joint positions
                joint_positions = joints[:, :22, :]  # (17, 22, 3)
                
                # 5. joint velocities
                joint_velocities = vel[:, :22, :]  # (16, 22, 3)

                # (17, 21, 6) -> (17, 21*6)
                unfold_joint_rotations = joint_rotations.reshape(17, -1)[:16,:]  # (17, 21*6)
                unfold_joint_positions = joint_positions.reshape(17, -1)[:16,:]  # (17, 22*3)
                unfold_joint_velocities = joint_velocities.reshape(16, -1)  # (16, 22*3)
                
                root_translation = root_translation[:16, :]  # (16, 3)
                root_rotation = root_rotation[:16, :]  # (16, 6)
                
                all_representations = torch.cat([
                    root_translation, 
                    root_rotation, 
                    unfold_joint_rotations, 
                    unfold_joint_positions,
                    unfold_joint_velocities
                ], dim=1)
                # print(f"all_representations shape: {all_representations.shape}")
                    
                sum_vec = all_representations.sum(dim=0).to(torch.float64)        
                # print("sum_vec shape:", sum_vec.shape)   
                sum_sqr = (all_representations * all_representations).sum(dim=0).to(torch.float64)
                # print("sum_sqr shape:", sum_sqr.shape)
                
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


STATS_ROOT = "/scratch2/smsm0307/AMASS_STATS_canon_gpu"
sub, subsub = SUBDIR.split("/")
os.makedirs(os.path.join(STATS_ROOT, sub), exist_ok=True)
save_path = os.path.join(STATS_ROOT, sub, f"stats_{subsub}.npz")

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
