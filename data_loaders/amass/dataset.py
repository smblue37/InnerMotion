import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random
# from smplx import SMPLX

from utils.canonicalize_humanml3d_smplx import canonicalize
import human_body_prior
from human_body_prior.body_model.body_model import BodyModel
import pickle
import smplx
from utils.plot_3d_motion import plot_3d_motion_smplx
from tqdm import tqdm
# from utils.rotation_conversions import matrix_to_rotation_6d, axis_angle_to_matrix
from pytorch3d.transforms import matrix_to_rotation_6d, axis_angle_to_matrix
import time

class AMASSPredictiveDataset(Dataset):
    dataname = "amass"
    def __init__(self, root_dir="/scratch2/smsm0307/AMASS_30fps/SMPLX-G", split="train", input_len=1, target_len=15, min_length=16, exts=('.npz',), using_acceleration=False, dropout_cond='none', split_name=None, **kargs):

        self.dropout_cond = dropout_cond
        self.split = split
        self.split_name = split_name
        self.input_len = input_len
        self.target_len = target_len
        self.using_acceleration = using_acceleration
        
        if self.using_acceleration:
            self.segment_len = input_len + target_len + 2 # 18
            self.min_length = self.segment_len
        else:
            self.segment_len = input_len + target_len + 1 # 17
            self.min_length = self.segment_len
        
        self.seq_paths = []
        self.raw_list = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        train_subdirs = {
            "ACCAD",
            "BioMotionLab_NTroje",
            "BMLmovi",
            "CMU",
            "DFaust_67",
            "Eyes_Japan_Dataset",
            "MPI_HDM05",
            "MPI_Limits",
            "MPI_mosh",
            "SOMA",
            "SSM_synced",
        }
        
        if self.split_name == "HumanEva":
            test_subdirs = {
                "HumanEva",
            }
        elif self.split_name == "SFU":
            test_subdirs = {
                "SFU",
            }
        elif self.split_name is None:
            test_subdirs = {
                "HumanEva",
                "SFU",
            }
        
        if split not in {"train", "test"}:
            raise ValueError(f"split은 'train' 또는 'test'만 가능합니다. 입력: {split}")
        
        allowed_subdirs = train_subdirs if split == "train" else test_subdirs
        
        MODEL_PATH = '/scratch2/smsm0307/human_motion/models_lockedhead/smplx'
        smplx_models_by_gender = {
            gender: smplx.create(
                model_path=MODEL_PATH + '/SMPLX_' + gender.upper() + '.npz',
                model_type='smplx',
                gender=gender,
                use_pca=False,
                ext='npz',
                batch_size=1
            ).to(self.device).eval()
            for gender in ['male', 'female', 'neutral']
        }

        body_models_by_gender = {
            'male': BodyModel(bm_fname=f'{MODEL_PATH}/SMPLX_MALE.npz', model_type='smplx', num_betas=16).to(self.device),
            'female': BodyModel(bm_fname=f'{MODEL_PATH}/SMPLX_FEMALE.npz', model_type='smplx', num_betas=16).to(self.device),
        }
        
        self.smplx_models_by_gender = smplx_models_by_gender
        self.body_models_by_gender = body_models_by_gender

        self.npz_dir = '/scratch2/smsm0307/human_motion/PRIMAL/dataset/canonical'
        if self.npz_dir:
            os.makedirs(self.npz_dir, exist_ok=True)

        if self.using_acceleration:
            # self.stats_path = '/scratch2/smsm0307/AMASS_STATS_acc/global_stats.npz'
            self.stats_path = '/scratch2/smsm0307/PRIMAL_250805/global_stats_333.npz'
        else:
            # self.stats_path = '/scratch2/smsm0307/AMASS_30fps/global_stats.npz'
            self.stats_path = '/scratch2/smsm0307/PRIMAL_250805/global_stats_267.npz'
        stats = np.load(self.stats_path, allow_pickle=True)
        self.global_mean = torch.from_numpy(stats['global_mean']).to(self.device)
        self.global_std  = torch.from_numpy(stats['global_std']).to(self.device)
        
        print('[DEBUG]-dataset.py root_dir: ', root_dir, ' split: ', split, ' using_acceleration: ', self.using_acceleration, ' segment_len: ', self.segment_len, ' min_length: ', self.min_length)
        print(f"[DEBUG]-dataset.py Loaded global stats from {self.stats_path}: mean {self.global_mean.shape}, std {self.global_std.shape}")

        for dirpath, _, filenames in os.walk(root_dir):
            rel_path = os.path.relpath(dirpath, root_dir)
            first_component = rel_path.split(os.sep)[0]

            if first_component not in allowed_subdirs:
                continue
            
            for f in filenames:
                if f.endswith(exts):
                    path = os.path.join(dirpath, f)
                    try:
                        self.motion_dir = path
                        data = np.load(path, allow_pickle=True)
                        if all(k in data for k in ['trans', 'poses', 'gender']):
                            T = data['poses'].shape[0]
                            if T >= min_length:
                                data_dict = {k: data[k] for k in data.files}
                                self.seq_paths.append(path)
                                self.raw_list.append(data_dict)
                            data.close()
                    except Exception as e:
                        print(f"[!] Skipped file: {path} due to error: {e}")
        
        print(f"[\u2713] Loaded {len(self.seq_paths)} sequences from {root_dir}")

    def __len__(self):
        return len(self.seq_paths)

    def __getitem__(self, index):
        path = self.seq_paths[index]
        raw = self.raw_list[index]
        
        return {
            'poses': raw['poses'],
            'trans': raw['trans'],
            'gender': raw['gender'].item(),
            'betas': raw['betas'],
            'path': path, 
        }

    def collate(self, batch):
        B = len(batch)
        device = self.device

        lengths = torch.tensor([b['poses'].shape[0] for b in batch], device=device)  # (B,)

        W = 17
        S = (lengths - W + 1).clamp(min=1) # (B,)

        start_frames = (torch.rand(B, device=device) * S.float()).floor().long() # (B,)
        window_size = self.input_len + self.target_len + 1
        
        raw_poses = torch.stack([
            torch.from_numpy(batch[i]['poses'][ start_frames[i]:start_frames[i]+W ])
            for i in range(B)
        ], dim=0).float().to(device)   # (B, W, 165)
        raw_trans = torch.stack([
            torch.from_numpy(batch[i]['trans'][ start_frames[i]:start_frames[i]+W ])
            for i in range(B)
        ], dim=0).float().to(device)   # (B, W,   3)
        
        print(f"amass_collate_batch: raw_poses shape: {raw_poses.shape}")
        gender2idxs = {g:[] for g in self.smplx_models_by_gender.keys()}
        for i,b in enumerate(batch): gender2idxs[b['gender']].append(i)
        
        inputs, targets = [None]*B, [None]*B
        
        feat_dim = 267
        features_full = torch.empty(B, W-1, feat_dim, device=device)
        
        for gender, idxs in gender2idxs.items():
            if not idxs:
                continue

            gp = raw_poses[idxs]   # (G, W, 165)
            gt = raw_trans[idxs]   # (G, W,   3)

            with torch.no_grad():
                
                trans, poses = canonicalize_sequence_for_sampler_batch(
                    gt, gp, self.body_models_by_gender[gender]
                )

                smplx_model = self.smplx_models_by_gender[gender].eval()
                G, W, D = poses.shape
                N = G * W
                trans_flat = trans.reshape(N, 3)
                pose_flat  = poses.reshape(N, D)
                
                default_betas = smplx_model.betas.view(-1)
                default_expression = smplx_model.expression.view(-1)
                
                betas_batch  = default_betas.unsqueeze(0).expand(N, -1)
                expr_batch   = default_expression.unsqueeze(0).expand(N, -1)
                
                out = smplx_model(
                    global_orient   = pose_flat[:, :3],
                    body_pose       = pose_flat[:, 3:66],
                    left_hand_pose  = pose_flat[:, 66:111],
                    right_hand_pose = pose_flat[:, 111:156],
                    jaw_pose        = pose_flat[:, 156:159],
                    leye_pose       = pose_flat[:, 159:162],
                    reye_pose       = pose_flat[:, 162:165],
                    transl          = trans_flat,
                    betas           = betas_batch,
                    expression      = expr_batch
                )
                
                joints = out.joints[:, :22, :]  # (G*W, 22, 3)
                joints = joints.view(G, W, -1, 3)
                
                vel = joints[:, 1:, :, :] - joints[:, :-1, :, :]  # (G, W-1, 22,3)
                root_trans = trans[:, :-1, :]
                
                aa = poses[:, :-1, :3].reshape(-1, 3)
                rrm = axis_angle_to_matrix(aa).reshape(G, W-1, 3, 3)
                root_rot6d = matrix_to_rotation_6d(rrm).reshape(G, W-1, 6)
                
                jr_aa = poses[:, :-1, 3:66].reshape(-1, 3)
                jr_rm = axis_angle_to_matrix(jr_aa).reshape(G, W-1, 21, 3,3)
                jr6d = matrix_to_rotation_6d(jr_rm).reshape(G, W-1, 21*6)
                
                jp = joints[:,:-1,:22,:].reshape(G, W-1, 22*3)
                jv = vel.reshape(G, W-1, 22*3)
                
                features = torch.cat([
                    root_trans,        # (G, W-1,   3)
                    root_rot6d,        # (G, W-1,   6)
                    jr6d,              # (G, W-1, 126)
                    jp,                # (G, W-1,  66)
                    jv,                # (G, W-1,  66)
                ], dim=-1).float()
                
                gm = self.global_mean.view(1,1,-1).to(device)
                gs = self.global_std .view(1,1,-1).to(device)

                feat = (features - gm) / gs                           # (G, W-1, 267)
                features_full[idxs] = feat.float()
                
            del trans, poses, out, joints, vel, feat
            torch.cuda.empty_cache()
            
        inp_feats = features_full[:, :self.input_len, :]
        tgt_feats = features_full[:, self.input_len:, :]
        
        prefix = inp_feats.permute(0,2,1).unsqueeze(2)   # (B, C, 1, L)
        x      = tgt_feats.permute(0,2,1).unsqueeze(2)   # (B, C, 1, T)
        
        seq_len = x.size(-1)                                      # = T
        lengths = torch.full((B,), seq_len, device=device, dtype=torch.long)
        
        mask = torch.arange(seq_len, device=lengths.device).expand(len(lengths), seq_len) < lengths.unsqueeze(1)
        mask = mask.unsqueeze(1).unsqueeze(1)  # (B,1,1,T)

        cond = {
            'y': {
                'prefix':  prefix.cpu(),   # (B, C, 1, L)
                'mask':    mask.cpu(),     # (B, 1, 1, T)
                'lengths': lengths.cpu(),  # (B,)
            }
        }

        paths = [b['path'] for b in batch]
        starts = start_frames.tolist()

        del raw_poses, raw_trans, gender2idxs
        torch.cuda.empty_cache()

        return x.cpu(), cond, paths, starts
        
    def collate_raw(self, batch, seed=1234):
        B = len(batch)
        lengths = torch.tensor([b['poses'].shape[0] for b in batch])  # (B,)
        if self.using_acceleration:
            W = self.segment_len
            # print(f"[DEBUG] collate_raw: using_acceleration is True, W: {W}") # 18
            window_size = self.input_len + self.target_len + 2
        else:
            W = 17
            window_size = self.input_len + self.target_len + 1

        if self.split == "test":
            S = (lengths - 17 + 1).clamp(min=1)
        else:
            S = (lengths - W + 1).clamp(min=1) # (B,)
        
        # setting start_frames to zero
        # start_frames = torch.zeros(B, device=lengths.device, dtype=torch.long)  # (B,)
        
        # setting start_frames randomly
        # start_frames = (torch.rand(B) * S.float()).floor().long() # (B,)
        
        # used 250902
        # to fix seed
        # S_int = int(S[0].item()) if torch.is_tensor(S) else int(S)

        # g = torch.Generator()
        # g.manual_seed(seed)

        # print(f"[DEBUG] S_int : {S_int}, B : {B}", flush=True)

        # start_frames = torch.randint(
        #     low=0, high=S_int, size=(B,),
        #     generator=g, dtype=torch.long
        # )
        
        # 250903 version 1 
        g = torch.Generator()
        g.manual_seed(seed)
        
        rand_unif = torch.rand(S.shape, generator=g, device=S.device)
        start_frames = (rand_unif * S.float()).long()
        
        # version 2 (for motion responsiveness)
        # S_int = int(S[0].item()) if torch.is_tensor(S) else int(S)

        # g = torch.Generator()
        # g.manual_seed(seed)

        # print(f"[DEBUG] S_int : {S_int}, B : {B}", flush=True)

        # single_random_frame = torch.randint(
        #     low=0, high=S_int, size=(1,),
        #     generator=g, dtype=torch.long
        # )
        
        # start_frames = single_random_frame.repeat(B)
        
        # window_size 17 = 1 + 15 + 1
        # window_size = self.input_len + self.target_len + 1
        raw_poses = torch.stack([
            torch.from_numpy(batch[i]['poses'][ start_frames[i]:start_frames[i]+W ])
            for i in range(B)
        ], dim=0).float()   # (B, W, 165)
        raw_trans = torch.stack([
            torch.from_numpy(batch[i]['trans'][ start_frames[i]:start_frames[i]+W ])
            for i in range(B)
        ], dim=0).float()   # (B, W,   3)
        paths = [b['path'] for b in batch]
        betas = torch.stack([
            torch.from_numpy(batch[i]['betas'])
            for i in range(B)
        ], dim=0) # (B, 16)
        genders = [b['gender'] for b in batch]
        
        return (
            raw_poses,
            raw_trans,
            paths,
            start_frames.tolist(),
            betas,
            genders
        )

    def batch_process(self, batch):
        raw_poses, raw_trans, paths, start_frames, raw_betas, genders = batch
        device = self.device
        B = len(start_frames)
        
        if self.using_acceleration:
            W = self.segment_len
            window_size = self.input_len + self.target_len + 2
            feat_dim = 333
        else:
            W = 17
            window_size = self.input_len + self.target_len + 1
            feat_dim = 267
        
        raw_poses = raw_poses.float().to(device)   # (B, W, 165)
        raw_trans = raw_trans.float().to(device)   # (B, W,   3)
        
        gender2idxs = {g:[] for g in self.smplx_models_by_gender.keys()}
        for i,b in enumerate(genders): gender2idxs[b].append(i)
        
        inputs, targets = [None]*B, [None]*B
        betas_full = torch.empty(B, 16, device=device)
        
        if self.using_acceleration:
            features_full = torch.empty(B, W-2, feat_dim, device=device)
        else:
            features_full = torch.empty(B, W-1, feat_dim, device=device)
        
        for gender, idxs in gender2idxs.items():
            if not idxs:
                continue
            gp = raw_poses[idxs]   # (G, W, 165)
            gt = raw_trans[idxs]   # (G, W,   3)
            p = paths
            
            # to use GT betas
            gb = raw_betas[idxs].float()

            with torch.no_grad():
                trans, poses, *rest = canonicalize(gt, gp, self.body_models_by_gender[gender], gb)

                # G = batch, W = time, D = dimensions
                G, W, D = poses.shape
                N = G * W
                trans_flat = trans.reshape(N, 3)
                pose_flat  = poses.reshape(N, D)
                
                if gb is not None:
                    betas = gb.to(device=pose_flat.device)
                    betas_repeat = betas.unsqueeze(1).repeat(1, W, 1)
                    beta_flat = betas_repeat.reshape(-1, 16)
                    beta_flat = beta_flat.to(device=pose_flat.device)
                else:
                    # random beta generation
                    shape_dim = 16
                    betas = torch.randn(G, shape_dim, device=device)
                    betas_repeat = betas.unsqueeze(1).repeat(1, W, 1)
                    beta_flat = betas_repeat.reshape(-1, 16)

                bodyconfig = {}
                bodyconfig['pose_body'] = pose_flat[:, 3:66]
                bodyconfig['trans'] = trans_flat[:, :]
                bodyconfig['root_orient'] = pose_flat[:, :3]
                bodyconfig['betas'] = beta_flat
                smplx_out = self.body_models_by_gender[gender](return_verts=True, **bodyconfig)
                joints = smplx_out.Jtr[:, :22, :]  # [B,55, 3]
                
                joints = joints.view(G, W, -1, 3)

                vel = joints[:, 1:, :, :] - joints[:, :-1, :, :]  # (G, W-1, 22,3)
                if self.using_acceleration:
                    acc = vel[:, 1:, :, :] - vel[:, :-1, :, :]  # (G, W-2, 22,3) if using_acceleration
                    # acc shape: torch.Size([185, 16, 22, 3])
                    root_trans = trans[:, :-2, :]
                    
                    aa = poses[:, :-2, :3].reshape(-1, 3)
                    rrm = axis_angle_to_matrix(aa).reshape(G, W-2, 3, 3)
                    root_rot6d = matrix_to_rotation_6d(rrm).reshape(G, W-2, 6)
                    
                    jr_aa = poses[:, :-2, 3:66].reshape(-1, 3)
                    jr_rm = axis_angle_to_matrix(jr_aa).reshape(G, W-2, 21, 3,3)
                    jr6d = matrix_to_rotation_6d(jr_rm).reshape(G, W-2, 21*6)
                    
                    jp = joints[:,:-2,:22,:].reshape(G, W-2, 22*3)
                    jv = vel[:, :-1, :, :].reshape(G, W-2, 22*3)
                    ja = acc.reshape(G, W-2, 22*3)
                    
                    features = torch.cat([
                        root_trans,        # (G, W-1,   3)
                        root_rot6d,        # (G, W-1,   6)
                        jr6d,              # (G, W-1, 126)
                        jp,                # (G, W-1,  66)
                        jv,                # (G, W-1,  66)
                        ja,                # (G, W-1,  66)
                    ], dim=-1).float()
                    # features shape: torch.Size([185, 16, 333])
                else:
                    root_trans = trans[:, :-1, :]
                    
                    aa = poses[:, :-1, :3].reshape(-1, 3)
                    rrm = axis_angle_to_matrix(aa).reshape(G, W-1, 3, 3)
                    root_rot6d = matrix_to_rotation_6d(rrm).reshape(G, W-1, 6)
                    
                    jr_aa = poses[:, :-1, 3:66].reshape(-1, 3)
                    jr_rm = axis_angle_to_matrix(jr_aa).reshape(G, W-1, 21, 3,3)
                    jr6d = matrix_to_rotation_6d(jr_rm).reshape(G, W-1, 21*6)
                    
                    jp = joints[:,:-1,:22,:].reshape(G, W-1, 22*3)
                    jv = vel.reshape(G, W-1, 22*3)
                    # ja = acc.reshape(G, W-1, 22*3)
                    
                    features = torch.cat([
                        root_trans,        # (G, W-1,   3)
                        root_rot6d,        # (G, W-1,   6)
                        jr6d,              # (G, W-1, 126)
                        jp,                # (G, W-1,  66)
                        jv,                # (G, W-1,  66)
                    ], dim=-1).float()
                    # print(f"batch_process: features shape: {features.shape}")  # (G, W-1, 267) or (G, W-2, 333)
                
                gm = self.global_mean.view(1,1,-1).to(device)
                gs = self.global_std .view(1,1,-1).to(device)

                feat = (features - gm) / gs
                features_full[idxs] = feat.float()
                betas_full[idxs] = betas.float()
                
        inp_feats = features_full[:, :self.input_len, :]
        tgt_feats = features_full[:, self.input_len:, :]
        
        prefix = inp_feats.permute(0,2,1).unsqueeze(2)   # (B, C, 1, L)
        x      = tgt_feats.permute(0,2,1).unsqueeze(2)   # (B, C, 1, T)
        
        seq_len = x.size(-1)
        lengths = torch.full((B,), seq_len, device=device, dtype=torch.long)
        
        mask = torch.arange(seq_len, device=lengths.device).expand(len(lengths), seq_len) < lengths.unsqueeze(1)
        mask = mask.unsqueeze(1).unsqueeze(1)  # (B,1,1,T)

        if self.dropout_cond == 'none':
            START = 0
            END = 0
        elif self.dropout_cond == 'vel':
            START = 201
            END = 267
        elif self.dropout_cond == 'vel_pos':
            START = 135
            END = 267
        
        k = int(round(0.1 * B))
        idx = torch.randperm(B, device=lengths.device)[:k]
        drop_idx = torch.zeros(B, dtype=torch.bool, device=lengths.device)
        drop_idx[idx] = True
        drop_cond_mask = torch.ones_like(x)
        print(f'[DEBUG] k: {k}, B: {B}')
        print(f'[DEBUG] START: {START}, END: {END}')
        print(f'[DEBUG] prefix shape: {prefix.shape}, x shape: {x.shape}')
        print(f'[DEBUG] drop_idx shape: {drop_idx.shape}, sum: {drop_idx.sum()}')
        print(f'[DEBUG] drop_cond_mask shape: {drop_cond_mask.shape}')
        drop_cond_mask[drop_idx, START:END, :, :] = 0.0
        print(f'[DEBUG] After modification, drop_cond_mask shape: {drop_cond_mask.shape}, sum: {drop_cond_mask.sum()}')
        
        idx = torch.randperm(B, device=lengths.device)[:k]
        drop_idx = torch.zeros(B, dtype=torch.bool, device=lengths.device)
        drop_idx[idx] = True
        drop_x0_mask = torch.ones_like(prefix)
        print(f'[DEBUG] drop_idx shape: {drop_idx.shape}, sum: {drop_idx.sum()}')
        print(f'[DEBUG] drop_x0_mask shape: {drop_x0_mask.shape}')
        drop_x0_mask[drop_idx, START:END, :, :] = 0.0
        print(f'[DEBUG] After modification, drop_x0_mask shape: {drop_x0_mask.shape}, sum: {drop_x0_mask.sum()}')

        cond = {
            'y': {
                'prefix':  prefix,   # (B, C, 1, L)
                'mask':    mask,     # (B, 1, 1, T)
                'betas':   betas_full,    # (B, 16)
                'lengths': lengths,  # (B,)
                'paths': paths,
                'start_frames': start_frames,  # (B,)
                'dropout': 'none',
                'drop_x0_mask': drop_x0_mask,
                'drop_cond_mask' : drop_cond_mask,
                # 'dropout_x0': None,
                # 'dropout_cond': None,
            }
        }

        return x, cond, paths, start_frames