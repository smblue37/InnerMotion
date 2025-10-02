import torch
from tqdm import tqdm
import os
import time

import smplx
from human_body_prior.body_model.body_model import BodyModel

def lengths_to_mask(lengths, max_len):
    # max_len = max(lengths)
    mask = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    return mask
    

def collate_tensors(batch):
    dims = batch[0].dim()
    max_size = [max([b.size(i) for b in batch]) for i in range(dims)]
    size = (len(batch),) + tuple(max_size)
    canvas = batch[0].new_zeros(size=size)
    for i, b in enumerate(batch):
        sub_tensor = canvas[i]
        for d in range(dims):
            sub_tensor = sub_tensor.narrow(d, 0, b.size(d))
        sub_tensor.add_(b)
    return canvas


def collate(batch):
    notnone_batches = [b for b in batch if b is not None]
    databatch = [b['inp'] for b in notnone_batches]
    if 'lengths' in notnone_batches[0]:
        lenbatch = [b['lengths'] for b in notnone_batches]
    else:
        lenbatch = [len(b['inp'][0][0]) for b in notnone_batches]


    databatchTensor = collate_tensors(databatch)
    lenbatchTensor = torch.as_tensor(lenbatch)
    maskbatchTensor = lengths_to_mask(lenbatchTensor, databatchTensor.shape[-1]).unsqueeze(1).unsqueeze(1) # unqueeze for broadcasting

    motion = databatchTensor
    cond = {'y': {'mask': maskbatchTensor, 'lengths': lenbatchTensor}}

    if 'text' in notnone_batches[0]:
        textbatch = [b['text'] for b in notnone_batches]
        cond['y'].update({'text': textbatch})

    if 'tokens' in notnone_batches[0]:
        textbatch = [b['tokens'] for b in notnone_batches]
        cond['y'].update({'tokens': textbatch})

    if 'action' in notnone_batches[0]:
        actionbatch = [b['action'] for b in notnone_batches]
        cond['y'].update({'action': torch.as_tensor(actionbatch).unsqueeze(1)})

    # collate action textual names
    if 'action_text' in notnone_batches[0]:
        action_text = [b['action_text']for b in notnone_batches]
        cond['y'].update({'action_text': action_text})
    
    if 'prefix' in notnone_batches[0]:
        cond['y'].update({'prefix': collate_tensors([b['prefix'] for b in notnone_batches])})
    
    if 'orig_lengths' in notnone_batches[0]:
        cond['y'].update({'orig_lengths': torch.as_tensor([b['orig_lengths'] for b in notnone_batches])})

    if 'key' in notnone_batches[0]:
        cond['y'].update({'db_key': [b['key'] for b in notnone_batches]})

    return motion, cond


def amass_collate_4d(batch):
    batch = [b for b in batch if b is not None]
    B = len(batch)
    # print(f"amass_collate_4d: {B} batches")
    if B == 0:
        return None, None

    rep_keys = list(batch[0][0].keys())
    prefix_list = []
    for k in rep_keys:
        v = torch.stack([b[0][k] for b in batch], dim=0)  # (B, *feat_dims)
        v = v.unsqueeze(-1)                              # (B, *feat_dims, 1)
        B_, *dims, T_ = v.shape
        v = v.reshape(B_, -1, T_)                        # (B, feat_dim_k, 1)
        prefix_list.append(v)
    prefix = torch.cat(prefix_list, dim=1)                # (B, C, 1)

    prefix = prefix.unsqueeze(2)                         # (B, C, 1, 1)

    rep_keys = list(batch[0][1].keys())
    target_list = []
    for k in rep_keys:
        v = torch.stack([b[1][k] for b in batch], dim=0)  # (B, T, *feat_dims)
        B_, T_, *dims = v.shape
        v = v.reshape(B_, T_, -1)                         # (B, T, feat_dim_k)
        v = v.permute(0, 2, 1).contiguous()               # (B, feat_dim_k, T)
        target_list.append(v)
    x = torch.cat(target_list, dim=1)                     # (B, C, T)

    x = x.unsqueeze(2)                                    # (B, C, 1, T)

    seq_len = x.shape[-1]
    lengths = torch.full((B,), seq_len, dtype=torch.long)
    mask = lengths_to_mask(lengths, seq_len).unsqueeze(1).unsqueeze(1)  # (B,1,1,T)

    cond = {
        'y': {
            'prefix':   prefix,   # (B, C, 1, 1)
            'mask':     mask,     # (B, 1, 1, T)
            'lengths':  lengths,  # (B,)
        }
    }
    
    path, start_frame = batch[0][2], batch[0][3]
    return x, cond, path, start_frame

def amass_collate_batch(batch):
    torch.cuda.set_device(0)
    start = time.time()
    print(f"[W{os.getpid()}] collate 호출, B={len(batch)}", flush=True)
    print(f"amass_collate_batch: {len(batch)} batches")
    print(f"amass_collate_batch: {batch[0].keys()}")
    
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
    end = time.time()
    print(f"amass_collate_batch: time taken for initial setup: {end - start:.4f} seconds", flush=True)
    B = len(batch)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1) 각 시퀀스의 전체 길이 T_i 구하고
    lengths = torch.tensor([b['poses'].shape[0] for b in batch], device=device)  # (B,)
    print('lengths.shape:', lengths.shape)
    # 2) 시작 가능한 최대 S_i = max(1, T_i - W + 1)
    W = 17
    S = (lengths - W + 1).clamp(min=1) # (B,)
    print('S.shape:', S.shape)
    # 3) [0, S_i) 사이에서 균일 랜덤 샘플링
    start_frames = (torch.rand(B, device=device) * S.float()).floor().long() # (B,)
    print('start_frames.shape:', start_frames.shape)
    window_size = 17
    
    raw_poses = torch.tensor([b['poses'][start_frames:start_frames + window_size] for b in batch], device=device)  # (B, 17, 165)
    raw_trans = torch.tensor([b['trans'][start_frames:start_frames + window_size] for b in batch], device=device)  # (B, 17, 3)
    
    print(f"amass_collate_batch: raw_poses shape: {raw_poses.shape}")
    print(f"raw_trans[0]: {raw_trans[0]}")
    print(f"raw_trans[1]: {raw_trans[1]}")
    print(f"amass_collate_batch: start_frames: {start_frames}")
    
    # bm = body_models_by_gender[]
    
    with torch.no_grad():
        trans, poses, betas = canonicalize_sequence(raw, raw_trans, raw_poses, bm)
        
    

# an adapter to our collate func
def t2m_collate(batch, target_batch_size):
    repeat_factor = -(-target_batch_size // len(batch))  # Ceiling division
    repeated_batch = batch * repeat_factor 
    full_batch = repeated_batch[:target_batch_size]  # Truncate to the target batch size
    # batch.sort(key=lambda x: x[3], reverse=True)
    adapted_batch = [{
        'inp': torch.tensor(b[4].T).float().unsqueeze(1), # [seqlen, J] -> [J, 1, seqlen]
        'text': b[2], #b[0]['caption']
        'tokens': b[6],
        'lengths': b[5],
        'key': b[7] if len(b) > 7 else None,
    } for b in full_batch]
    return collate(adapted_batch)


def t2m_prefix_collate(batch, pred_len):
    # batch.sort(key=lambda x: x[3], reverse=True)
    adapted_batch = [{
        'inp': torch.tensor(b[4].T).float().unsqueeze(1)[..., -pred_len:], # [seqlen, J] -> [J, 1, seqlen]
        'prefix': torch.tensor(b[4].T).float().unsqueeze(1)[..., :-pred_len],
        'text': b[2], #b[0]['caption']
        'tokens': b[6],
        'lengths': pred_len,  # b[5],
        'orig_lengths': b[5][0], #  For evaluation
        'key': b[7] if len(b) > 7 else None,
    } for b in batch]
    return collate(adapted_batch)

