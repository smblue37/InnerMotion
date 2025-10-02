from torch.utils.data import DataLoader, Sampler, get_worker_info, BatchSampler
from data_loaders.tensors import collate as all_collate
from data_loaders.tensors import t2m_collate, t2m_prefix_collate, amass_collate_4d, amass_collate_batch
import torch
import multiprocessing as mp
from functools import partial

class IndexBatchSampler(Sampler):
    def __init__(self, dataset_size, batch_size, drop_last=False):
        self.N = dataset_size
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self):
        idxs = torch.randperm(self.N).tolist()
        for i in range(0, self.N, self.batch_size):
            batch = idxs[i : i + self.batch_size]

            if len(batch) < self.batch_size and self.drop_last:
                break
            yield batch 

    def __len__(self):
        return (self.N + self.batch_size - 1) // self.batch_size

class RepeatIndexBatchSampler(BatchSampler):
    def __init__(self, data_source, batch_size, shuffle=True, seed=42):
        self.sampler = list(range(len(data_source)))
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        indices = self.sampler
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed)
            shuffled_indices = torch.randperm(len(indices), generator=g).tolist()
            indices = [indices[i] for i in shuffled_indices]

        for index in indices:
            batch = [index] * self.batch_size
            yield batch

    def __len__(self):
        return len(self.sampler)

def get_dataset_class(name):
    if name == "amass":
        from .amass.dataset import AMASSPredictiveDataset
        return AMASSPredictiveDataset
    elif name == "uestc":
        from .a2m.uestc import UESTC
        return UESTC
    elif name == "humanact12":
        from .a2m.humanact12poses import HumanAct12Poses
        return HumanAct12Poses
    elif name == "humanml":
        from data_loaders.humanml.data.dataset import HumanML3D
        return HumanML3D
    elif name == "kit":
        from data_loaders.humanml.data.dataset import KIT
        return KIT
    else:
        raise ValueError(f'Unsupported dataset name [{name}]')

def get_collate_fn(name, hml_mode='train', pred_len=0, batch_size=1):
    if hml_mode == 'gt':
        from data_loaders.humanml.data.dataset import collate_fn as t2m_eval_collate
        return t2m_eval_collate
    if name in ["humanml", "kit"]:
        if pred_len > 0:
            return lambda x: t2m_prefix_collate(x, pred_len=pred_len)
        return lambda x: t2m_collate(x, batch_size)
    else:
        return all_collate


def get_dataset(name, num_frames, split='train', hml_mode='train', abs_path='.', fixed_len=0, device=None, autoregressive=False, cache_path=None, using_acceleration=False, dropout_cond='none', split_name=None): 
    DATA = get_dataset_class(name)
    if name in ["humanml", "kit"]:
        dataset = DATA(split=split, num_frames=num_frames, mode=hml_mode, abs_path=abs_path, fixed_len=fixed_len, 
                       device=device, autoregressive=autoregressive)
    else:
        dataset = DATA(split=split, num_frames=num_frames, using_acceleration=using_acceleration, dropout_cond=dropout_cond, split_name=split_name)
    return dataset

def worker_init_fn(worker_id):
    info = get_worker_info()
    dataset = info.dataset
    device = torch.device('cuda')
    # 한 번만 GPU로 이동시키기
    for g, m in dataset.smplx_models_by_gender.items():
        dataset.smplx_models_by_gender[g] = m.to(device).eval()
    for g, bm in dataset.body_models_by_gender.items():
        dataset.body_models_by_gender[g] = bm.to(device)

def get_dataset_loader(name, batch_size, num_frames, split='train', hml_mode='train', fixed_len=0, pred_len=0, device=None, autoregressive=False, using_acceleration=False, frame_seed=1234, dropout_cond='none', split_name=None):
    
    print(f"[DEBUG]-get_data.py Loading dataset: {name}, split: {split}, num_frames: {num_frames}, hml_mode: {hml_mode}, fixed_len: {fixed_len}")
    print(f"[DEBUG]-get_data.py Batch size: {batch_size}, pred_len: {pred_len}, autoregressive: {autoregressive}, Using acceleration: {using_acceleration}, dropout_cond: {dropout_cond}, split_name: {split_name}")
    
    dataset = get_dataset(name, num_frames, 
                          split=split, hml_mode=hml_mode, 
                          fixed_len=fixed_len, device=device, 
                          autoregressive=autoregressive,
                          using_acceleration=using_acceleration,
                          dropout_cond=dropout_cond, split_name=split_name)
    
    if name == 'amass':
        if frame_seed != 1234:
            collate = partial(dataset.collate_raw, seed=frame_seed)
        else:
            collate = dataset.collate_raw
    else:
        collate = get_collate_fn(name, hml_mode, pred_len, batch_size)

    print('[DEBUG]-get_data.py len(dataset):', len(dataset))
    
    batch_sampler = IndexBatchSampler(len(dataset), batch_size, drop_last=False)

    if split=="train":
        loader = DataLoader(
            dataset, 
            # batch_size=batch_size, 
            # shuffle=True,
            # drop_last=False, 
            # batch_size=None,  # Use batch_sampler instead
            batch_sampler=batch_sampler,
            num_workers=8, 
            collate_fn=collate, 
            persistent_workers=True,
            pin_memory=True, 
            prefetch_factor=4, 
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=8,
            collate_fn=collate,
            persistent_workers=True,
            pin_memory=True,
            prefetch_factor=4,
        )
        
        # motion responsiveness를 위한 sampler 임시
        # custom_batch_sampler = RepeatIndexBatchSampler(dataset, batch_size=batch_size, shuffle=True)
        # loader = DataLoader(
        #     dataset, 
        #     batch_sampler=custom_batch_sampler,
        #     num_workers=8, 
        #     collate_fn=collate, 
        #     persistent_workers=True,
        #     pin_memory=True, 
        #     prefetch_factor=4,
        # )

    return loader