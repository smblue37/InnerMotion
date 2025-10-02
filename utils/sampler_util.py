import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from utils.misc import wrapped_getattr
import joblib
from human_body_prior.body_model.body_model import BodyModel
from utils.canonicalize_humanml3d_smplx import canonicalize, decanonicalize, decanonicalize_joints, decanonicalize_velocities, canonicalize_joints, canonicalize_velocities, canonicalize_acceleration, decanonicalize_acceleration
# from utils.rotation_conversions import rotation_6d_to_matrix, matrix_to_rotation_6d, matrix_to_axis_angle, axis_angle_to_matrix
from pytorch3d import transforms

# A wrapper model for Classifier-free guidance **SAMPLING** only
# https://arxiv.org/abs/2207.12598
# class ClassifierFreeSampleModel(nn.Module):

#     def __init__(self, model):
#         super().__init__()
#         self.model = model  # model is the actual model to run

#         assert self.model.cond_mask_prob > 0, 'Cannot run a guided diffusion on a model that has not been trained with no conditions'

#         # pointers to inner model
#         self.rot2xyz = self.model.rot2xyz
#         self.translation = self.model.translation
#         self.njoints = self.model.njoints
#         self.nfeats = self.model.nfeats
#         self.data_rep = self.model.data_rep
#         self.cond_mode = self.model.cond_mode
#         # self.encode_text = self.model.encode_text

#     def forward(self, x, timesteps, y=None):
#         cond_mode = self.model.cond_mode
#         assert cond_mode in ['text', 'action']
#         y_uncond = deepcopy(y)
#         y_uncond['uncond'] = True
#         out = self.model(x, timesteps, y)
#         out_uncond = self.model(x, timesteps, y_uncond)
#         return out_uncond + (y['scale'].view(-1, 1, 1, 1) * (out - out_uncond))

#     def __getattr__(self, name, default=None):
#         # this method is reached only if name is not in self.__dict__.
#         return wrapped_getattr(self, name, default=None)

class ClassifierFreeSampleModel(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model  # model is the actual model to run

        # pointers to inner model (기존과 동일)
        self.rot2xyz = self.model.rot2xyz
        self.translation = self.model.translation
        self.njoints = self.model.njoints
        self.nfeats = self.model.nfeats
        self.data_rep = self.model.data_rep
        self.cond_mode = self.model.cond_mode

    def forward(self, x, timesteps, y=None):
        # x: [batch_size, njoints, nfeats, max_frames]
        # 1. 두 가지 조건으로 모델을 두 번 호출

        # 1-1. Full-conditional: velocity 조건을 사용
        # y_full = deepcopy(y) # y를 수정하지 않으므로 deepcopy 필요 없음
        pred_full = self.model(x, timesteps, y)

        # 1-2. velocity-unconditional: velocity 조건만 제거
        y_velocity_uncond = deepcopy(y)
        y_velocity_uncond['uncond_velocity'] = True
        pred_velocity_uncond = self.model(x, timesteps, y_velocity_uncond)

        # 2. VideoJAM의 가이던스 공식 적용
        # Formula: (1+w1+w2)*pred_full - w1*pred_x0_uncond - w2*pred_velocity_uncond
        
        w1 = 1.5
        print(f"[DEBUG] w1: {w1}")
        
        final_pred = pred_full + w1 * (pred_full - pred_velocity_uncond)
        # pred_full + w1 * (pred_full - pred_velocity_uncond)
        
        return final_pred

class ClassifierFreeSampleModelMultiCond(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model  # model is the actual model to run

        # pointers to inner model (기존과 동일)
        self.rot2xyz = self.model.rot2xyz
        self.translation = self.model.translation
        self.njoints = self.model.njoints
        self.nfeats = self.model.nfeats
        self.data_rep = self.model.data_rep
        self.cond_mode = self.model.cond_mode

    def forward(self, x, timesteps, y=None):
        # x: [batch_size, njoints, nfeats, max_frames]
        # 1. 세 가지 다른 조건으로 모델을 세 번 호출

        # 1-1. Full-conditional: x0와 velocity 조건을 모두 사용
        # y_full = deepcopy(y) # y를 수정하지 않으므로 deepcopy 필요 없음
        pred_full = self.model(x, timesteps, y)

        # 1-2. x0-unconditional: x0 조건만 제거
        y_x0_uncond = deepcopy(y)
        y_x0_uncond['uncond_x0'] = True
        pred_x0_uncond = self.model(x, timesteps, y_x0_uncond)

        # 1-3. velocity-unconditional: velocity 조건만 제거
        y_velocity_uncond = deepcopy(y)
        y_velocity_uncond['uncond_velocity'] = True
        pred_velocity_uncond = self.model(x, timesteps, y_velocity_uncond)

        # 2. VideoJAM의 가이던스 공식 적용
        # Formula: (1+w1+w2)*pred_full - w1*pred_x0_uncond - w2*pred_velocity_uncond
        
        # w1 = 5        # Prefix motion (x0) scale
        # w2 = 3  # Velocity scale
        
        w1 = 1.5
        w2 = 0.5
        
        # w1 = 1.5
        # w2 = 0.5
        print(f"[DEBUG] w1: {w1}, w2: {w2}")
        
        final_pred = (1 + w1 + w2) * pred_full - w1 * pred_x0_uncond - w2 * pred_velocity_uncond
        # pred_full + w1 * (pred_full - pred_x0_uncond) + w2 * (pred_full - pred_velocity_uncond)
        
        return final_pred

class AutoRegressiveSampler():
    def __init__(self, args, sample_fn, required_frames=240):
        self.sample_fn = sample_fn
        self.args = args
        self.required_frames = required_frames
        
        body_models_by_gender = {
            'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', num_betas=16, model_type='smplx'),
            'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', num_betas=16, model_type='smplx'),
        }
        self.body_models_by_gender = body_models_by_gender
        
        # print('args.using_acceleration:', args.using_acceleration)
        if args.using_acceleration:
            # self.stats_path = '/scratch2/smsm0307/AMASS_STATS_acc/global_stats.npz'
            self.stats_path = '/scratch2/smsm0307/PRIMAL_250805/global_stats_333.npz'
        else:
            self.stats_path = '/scratch2/smsm0307/PRIMAL_250805/global_stats_267.npz'
        self.stats = np.load(self.stats_path, allow_pickle=True)

        self.global_mean = torch.from_numpy(self.stats['global_mean']).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        self.global_std  = torch.from_numpy(self.stats['global_std']).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        
        self.args.action_velocity_scale = 1.0

    def sample_simple(self, model, shape, **kargs):
        bs = shape[0]
        pred_len = self.args.pred_len
        context_len = self.args.context_len
        n_iter = (self.required_frames // pred_len) + int(self.required_frames % pred_len > 0)

        samples_buf = []
        cur_prefix = kargs['model_kwargs']['y']['prefix'].clone()
        bm = self.body_models_by_gender['male']

        ar_shape = list(shape)
        ar_shape[-1] = pred_len

        for i in range(n_iter):
            print(f"[DEBUG] Iteration {i+1}/{n_iter}, current prefix shape: {cur_prefix.shape}")  # [B, C, 1, T]
            print(f"[DEBUG] mask shape: {kargs['model_kwargs']['y']['mask'].shape}")  # [B, T]
            if i != 0:
                if i == 2:
                    cur_prefix_vel = deepcopy(cur_prefix)
                    cur_prefix_vel[:, 201:267, :, :] = torch.zeros(66, device=cur_prefix.device).float().unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    backflip_head = torch.tensor([0.0, 1.0 * self.args.action_velocity_scale, 0.0], device=cur_prefix.device)
                    forward_roll = torch.tensor([0.0, -0.5 * self.args.action_velocity_scale, -0.5 * self.args.action_velocity_scale], device=cur_prefix.device)
                    forward_run = torch.tensor([0.0, -1.0 * self.args.action_velocity_scale, 0.0], device=cur_prefix.device)
                    kick = torch.tensor([0, self.args.action_velocity_scale * -0.5, 0.0], device=cur_prefix.device)
                    
                    # backflip
                    cur_prefix_vel[:1,246:249,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    # forward_roll
                    cur_prefix_vel[1:2,246:249,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[1:2,249:252,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[1:2,252:255,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[1:2,255:258,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[1:2,258:261,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    # forward_run
                    cur_prefix_vel[2:3,201:204,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[2:3,237:240,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[2:3,249:252,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[2:3,252:255,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    # left_kick
                    cur_prefix_vel[3:4,213:216,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[3:4,222:225,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    # right_kick
                    cur_prefix_vel[4:,216:219,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[4:,225:228,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix = deepcopy(cur_prefix_vel)

                print(f"[DEBUG] cur_prefix shape: {cur_prefix.shape}")  # [5, 267, 1, 1] = [B, C, 1, T]
                # extract translation and pose from prefix
                prev_trans = cur_prefix[:, :3].squeeze(2).transpose(1, 2)      # [B, T, 3]
                prev_rot6d = cur_prefix[:, 3:135].squeeze(2).transpose(1, 2)    # [B, T, 132]
                prev_extra = cur_prefix[:, 135:] # [B, T, 132]
                # [DEBUG] prev_extra shape: torch.Size([5, 132, 1, 1])
                # print(f"[DEBUG] prev_extra shape: {prev_extra.shape}")

                prev_rotmat = transforms.rotation_6d_to_matrix(prev_rot6d.reshape(-1, 6)) # [B*T*22, 3, 3]
                prev_aa = transforms.matrix_to_axis_angle(prev_rotmat)  # [B*T*22, 3]
 
                prev_poses = prev_aa.reshape(bs, -1, 3).transpose(1, 2).unsqueeze(1).reshape(bs, 1, -1) # (B,1, T*22*3) where T =1, therefore (B, 1, 66)
                
                # (B*T*22,3) -> (B,T*22,3) -> (B, 3, T*22) ->(B, 1,3, T*22) -> (B,1, T*22*3)
                
                prev_joints = cur_prefix[:, 135:201].squeeze(2).transpose(1, 2) # [B, T, 66]
                prev_velocities = cur_prefix[:, 201:267].squeeze(2).transpose(1, 2) # [B, T, 66]

                # canonicalize
                can_trans, can_poses, transf_R, transf_t, delta_T = canonicalize(
                    prev_trans.cpu(), # [B, T, 3]
                    prev_poses.cpu(), # [B, T, 66]
                    bm
                ) # output: [B, T, 3], [B, T, 66], [B, 3, 3], [B,1, 3]

                can_joints = canonicalize_joints(
                    prev_joints, # [B, T, 66] = [5, 1, 66]
                    transf_R.to(prev_joints.device, dtype=prev_joints.dtype), 
                    transf_t.to(prev_joints.device, dtype=prev_joints.dtype)
                )
                
                can_velocities = canonicalize_velocities(
                    prev_velocities, # [B, T, 66] = [5, 1, 66]
                    transf_R.to(prev_velocities.device, dtype=prev_velocities.dtype)
                )

                # convert back to prefix format
                can_rotmat = transforms.axis_angle_to_matrix(can_poses.reshape(-1, 3)) # [B*T*22, 3, 3]
                can_rot6d = transforms.matrix_to_rotation_6d(can_rotmat).reshape(bs, -1, 1, 1).to(cur_prefix.device, dtype=sample.dtype)
                # [B*T*22, 3, 3] -> [5*22, 6] → [5, 132, 1, 1]
                can_trans = can_trans.transpose(1, 2).unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # (b,1,3) -> (b, 3,1) -> b,3,1,1
                
                can_joints = can_joints.transpose(1, 2).unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                can_velocities = can_velocities.transpose(1, 2).unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                
                # not canonicalized prefix
                # can_joints = cur_prefix[:, 135:201, :, :]
                # can_velocities = cur_prefix[:, 201:267, :, :]
                
                # This is the canonicalized prefix of shape [B, C, 1, 1]
                prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities], dim=1)
                
                # normalize
                cur_prefix = (prefix_world - self.global_mean.to(cur_prefix.device, dtype=sample.dtype)) / self.global_std.to(cur_prefix.device, dtype=sample.dtype)

            # update kargs and call sample_fn
            # this should be the canonicalized, noramlized prefix
            kargs['model_kwargs']['y']['prefix'] = cur_prefix.clone()
            
            if self.args.autoregressive_include_prefix and i == 0:
                print('[DEBUG] Using autoregressive prefix')
                prefix_denorm = cur_prefix * self.global_std.to(cur_prefix.device, dtype=cur_prefix.dtype) + self.global_mean.to(cur_prefix.device, dtype=cur_prefix.dtype)
                samples_buf.append(prefix_denorm)

            sample = self.sample_fn(model, ar_shape, **kargs)
            
            # denormalize new sample
            sample_denorm = sample * self.global_std.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype) \
                            + self.global_mean.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype)
            print(f"[DEBUG] sample_denorm shape: {sample_denorm.shape}")  # [B, C, 1, T]

            # for iterations >0 convert back to world coords
            if i != 0:
            # if i == 100:
                samp = sample_denorm.squeeze(2).transpose(1, 2)  # [B, T, C]
                samp_trans = samp[:, :, :3]
                samp_rot6d = samp[:, :, 3:135].reshape(-1, 6) # [B*T*22, 6]
                samp_rotmat = transforms.rotation_6d_to_matrix(samp_rot6d) # [B*T*22, 3, 3]
                samp_aa = transforms.matrix_to_axis_angle(samp_rotmat) # [B*T*22, 3]
                samp_aa = samp_aa.reshape(bs, -1, 22*3) # [B, T, 22*3]
                samp_joints = samp[:, :, 135:201].reshape(bs, samp.shape[1], -1, 3)
                print(f"[DEBUG] samp_joints shape: {samp_joints.shape}")
                samp_vels = samp[:, :, 201:267].reshape(bs, samp.shape[1], -1, 3)
                
                # decanonicalize
                orig_trans, orig_poses = decanonicalize(
                    transf_R.to(samp_aa.device, dtype=samp_aa.dtype), transf_t.to(samp_aa.device, dtype=samp_aa.dtype),
                    samp_trans, samp_aa
                )
                # print(f"[DEBUG] orig_trans shape: {orig_trans.shape}, orig_poses shape: {orig_poses.shape}")
                orig_joints = decanonicalize_joints(
                    samp_joints, transf_R.to(samp_joints.device, dtype=samp_joints.dtype),
                    transf_t.to(samp_joints.device, dtype=samp_joints.dtype)
                )
                
                orig_velocities = decanonicalize_velocities(
                    samp_vels, transf_R.to(samp_vels.device, dtype=samp_vels.dtype)
                )

                # back to 6d
                orig_mat = transforms.axis_angle_to_matrix(orig_poses.reshape(-1, 3))
                orig_6d = transforms.matrix_to_rotation_6d(orig_mat).reshape(bs, pred_len, -1)
                # print(f"[DEBUG] orig_6d shape: {orig_6d.shape}")  # [B, T, 132]

                # not decanonicalized                
                # orig_joints = samp_joints.reshape(bs, pred_len, -1)
                # orig_velocities = samp_vels.reshape(bs, pred_len, -1)
                
                world = torch.cat([orig_trans, orig_6d, orig_joints.reshape(bs, pred_len, -1), orig_velocities.reshape(bs, pred_len, -1)], dim=2)
                world = world.transpose(1, 2).unsqueeze(2)  # [B, C,1,T]
                out = world.clone()
                
                # for debugging
                # print(f"[DEBUG] orig_trans.shape: {orig_trans.shape}, orig_poses.shape: {orig_poses.shape}")
                # print(f"[DEBUG] prev_trans.shape: {prev_trans.shape}, prev_poses.shape: {prev_poses.shape}")
                # trans_ok = torch.allclose(orig_trans[:, :1, :], prev_trans, atol=1e-6)
                # poses_ok = torch.allclose(orig_poses[:, :1, :], prev_poses, atol=1e-6)

                # print("trans decanonicalization:", "OK" if trans_ok else "FAILED")
                # print("poses decanonicalization:", "OK" if poses_ok else "FAILED")

                # if not poses_ok:
                #     diff = (orig_poses[:, :1, :] - prev_poses).abs().max()
                #     print(f"  max pose error: {diff.item():.3e}")
                # print(f"[DEBUG] orig_poses : \n{orig_poses[:, :1, :]}\n")
                # print(f"[DEBUG] orig_trans : \n{orig_trans[:, :1, :]}\n")
                    
            else:
                out = sample_denorm.clone()
                
            chunk = out[..., -pred_len:] # denormed and decanonicalized chunk
            samples_buf.append(chunk)
            cur_prefix = chunk[..., -context_len:].clone()

        if self.args.autoregressive_include_prefix:
            return torch.cat(samples_buf, dim=-1)[..., :self.required_frames+1]  # +1 because we include the prefix
        else:
            return torch.cat(samples_buf, dim=-1)[..., :self.required_frames]


    def sample_333(self, model, shape, **kargs):
        bs = shape[0]
        print('[DEBUG] bs:', bs)
        n_iterations = (self.required_frames // self.args.pred_len) + int(self.required_frames % self.args.pred_len > 0)
        print(f"AutoRegressiveSampler: sampling {n_iterations} iterations for {self.required_frames} frames with pred_len={self.args.pred_len}")
        samples_buf = []
        cur_prefix = kargs['model_kwargs']['y']['prefix'].clone()  # init with data
        
        if 'text' in kargs['model_kwargs']['y']:
            dynamic_text_mode = type(kargs['model_kwargs']['y']['text'][0]) == str
        else:
            dynamic_text_mode = None
        # dynamic_text_mode = type(kargs['model_kwargs']['y']['text'][0]) == list  # Text changes on the fly - prompt per prediction is provided as a list (instead of a single prompt)
        if self.args.autoregressive_include_prefix:
            samples_buf.append(cur_prefix)
        autoregressive_shape = list(deepcopy(shape))
        autoregressive_shape[-1] = self.args.pred_len
        
        # Autoregressive sampling 
        for i in range(n_iterations):
            # Build the current kargs
            cur_kargs = deepcopy(kargs)
            
            # if i == 0:
            #     # batch = 15
            #     cur_prefix_vel = deepcopy(cur_prefix)
            #     cur_prefix_vel[:, 201:333, :, :] = torch.zeros(132, device=cur_prefix.device).float().unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
            #     backflip_head = torch.tensor([0.0, 1.0 * self.args.action_velocity_scale, 0.0], device=cur_prefix.device)
            #     forward_roll = torch.tensor([0.0, -0.5 * self.args.action_velocity_scale, -0.5 * self.args.action_velocity_scale], device=cur_prefix.device)
            #     forward_run = torch.tensor([0.0, -1.0 * self.args.action_velocity_scale, 0.0], device=cur_prefix.device)
            #     kick = torch.tensor([0, self.args.action_velocity_scale * -0.5, 0.0], device=cur_prefix.device)
                
            #     # backflip
            #     # 1. only vel
            #     cur_prefix_vel[:1,246:249,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 2. only acc
            #     cur_prefix_vel[1:2,312:315,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 3. both vel and acc
            #     cur_prefix_vel[2:3,246:249,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[2:3,312:315,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
            #     # forward roll
            #     # 1. only vel
            #     cur_prefix_vel[3:4,246:249,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[3:4,249:252,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[3:4,252:255,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[3:4,255:258,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[3:4,258:261,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 2. only acc
            #     cur_prefix_vel[4:5,246+66:249+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[4:5,249+66:252+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[4:5,252+66:255+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[4:5,255+66:258+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[4:5,258+66:261+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 3. both vel and acc
            #     cur_prefix_vel[5:6,246:249,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,249:252,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,252:255,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,255:258,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,258:261,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,246+66:249+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,249+66:252+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,252+66:255+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,255+66:258+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[5:6,258+66:261+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
            #     # forward run
            #     # 1. only vel
            #     cur_prefix_vel[6:7,201:204,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[6:7,237:240,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[6:7,249:252,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[6:7,252:255,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 2. only acc
            #     cur_prefix_vel[7:8,201+66:204+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[7:8,237+66:240+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[7:8,249+66:252+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[7:8,252+66:255+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 3. both vel and acc
            #     cur_prefix_vel[8:9,201:204,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[8:9,237:240,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[8:9,249:252,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[8:9,252:255,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[8:9,201+66:204+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[8:9,237+66:240+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[8:9,249+66:252+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[8:9,252+66:255+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
            #     # kick
            #     # 1. only vel
            #     cur_prefix_vel[9:10,213:216,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[9:10,222:225,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 2. only acc
            #     cur_prefix_vel[10:11,213+66:216+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[10:11,222+66:225+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 3. both vel and acc
            #     cur_prefix_vel[11:12,213:216,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[11:12,222:225,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[11:12,213+66:216+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[11:12,222+66:225+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
            #     # kick
            #     # 1. only vel
            #     cur_prefix_vel[12:13,216:219,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[12:13,225:228,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 2. only acc
            #     cur_prefix_vel[13:14,216+66:219+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[13:14,225+66:228+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # 3. both vel and acc
            #     cur_prefix_vel[14:15,216:219,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[14:15,225:228,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[14:15,216+66:219+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     cur_prefix_vel[14:15,225+66:228+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            #     # samples_buf.append(cur_prefix_vel)
                
            #     cur_prefix = deepcopy(cur_prefix_vel)
            
            print('[DEBUG] cur_prefix: ', cur_prefix[2:3,246:249,:,:])
            
            if i != 0:
                # i == 2일 때 velocity perturbing 하기 
                bm = self.body_models_by_gender['female']
                print(f'canonicalizing prefix {i} with shape {cur_prefix.shape}') # prefix: (B, C, 1, T)
                
                cur_prefix_vel = deepcopy(cur_prefix)
                # if i == 2 and self.args.action_velocity is not None:
                if i == 2:
                    # batch = 15
                    cur_prefix_vel[:, 201:333, :, :] = torch.zeros(132, device=cur_prefix.device).float().unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    backflip_head = torch.tensor([0.0, 1.0 * self.args.action_velocity_scale, 0.0], device=cur_prefix.device)
                    forward_roll = torch.tensor([0.0, -0.5 * self.args.action_velocity_scale, -0.5 * self.args.action_velocity_scale], device=cur_prefix.device)
                    forward_run = torch.tensor([0.0, -1.0 * self.args.action_velocity_scale, 0.0], device=cur_prefix.device)
                    kick = torch.tensor([0, self.args.action_velocity_scale * -0.5, 0.0], device=cur_prefix.device)
                    
                    # backflip
                    # 1. only vel
                    cur_prefix_vel[:1,246:249,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 2. only acc
                    cur_prefix_vel[1:2,312:315,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 3. both vel and acc
                    cur_prefix_vel[2:3,246:249,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[2:3,312:315,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    # forward roll
                    # 1. only vel
                    cur_prefix_vel[3:4,246:249,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[3:4,249:252,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[3:4,252:255,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[3:4,255:258,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[3:4,258:261,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 2. only acc
                    cur_prefix_vel[4:5,246+66:249+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[4:5,249+66:252+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[4:5,252+66:255+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[4:5,255+66:258+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[4:5,258+66:261+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 3. both vel and acc
                    cur_prefix_vel[5:6,246:249,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,249:252,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,252:255,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,255:258,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,258:261,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,246+66:249+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,249+66:252+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,252+66:255+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,255+66:258+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[5:6,258+66:261+66,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    # forward run
                    # 1. only vel
                    cur_prefix_vel[6:7,201:204,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[6:7,237:240,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[6:7,249:252,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[6:7,252:255,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 2. only acc
                    cur_prefix_vel[7:8,201+66:204+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[7:8,237+66:240+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[7:8,249+66:252+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[7:8,252+66:255+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 3. both vel and acc
                    cur_prefix_vel[8:9,201:204,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[8:9,237:240,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[8:9,249:252,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[8:9,252:255,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[8:9,201+66:204+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[8:9,237+66:240+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[8:9,249+66:252+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[8:9,252+66:255+66,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    # kick
                    # 1. only vel
                    cur_prefix_vel[9:10,213:216,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[9:10,222:225,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 2. only acc
                    cur_prefix_vel[10:11,213+66:216+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[10:11,222+66:225+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 3. both vel and acc
                    cur_prefix_vel[11:12,213:216,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[11:12,222:225,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[11:12,213+66:216+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[11:12,222+66:225+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                    # kick
                    # 1. only vel
                    cur_prefix_vel[12:13,216:219,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[12:13,225:228,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 2. only acc
                    cur_prefix_vel[13:14,216+66:219+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[13:14,225+66:228+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    # 3. both vel and acc
                    cur_prefix_vel[14:15,216:219,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[14:15,225:228,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[14:15,216+66:219+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    cur_prefix_vel[14:15,225+66:228+66,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                samples_buf.append(cur_prefix_vel)
                
                # cur_prefix_copy = deepcopy(cur_prefix)
                cur_prefix = deepcopy(cur_prefix_vel)
                prev_trans = cur_prefix[:, :3].squeeze(2).transpose(1, 2) # (B, T, 3)
                # 6d to axis-angle 
                prev_poses = cur_prefix[:,3:135].squeeze(2).transpose(1, 2) # (B, T, 132)

                prev_poses_matrix = rotation_6d_to_matrix(prev_poses.reshape(-1, 6)) # [B*22, 3, 3]
                prev_poses = matrix_to_axis_angle(prev_poses_matrix).reshape(bs, -1).unsqueeze(1) # [22, 3] -> [B, 1 (T), 66]
                canon_trans_for_decanon, canon_poses_aa, transf_rotmat, transf_transl, delta_T = canonicalize_sequence_for_sampler(prev_trans.cpu(), prev_poses.cpu(), bm) # input으로 [B, T, 3], [B, T, 165] / output으로 [1 (B), 1, 3], [B, 1 (T), 66]
                
                delta_T_for_decanon = delta_T.repeat(1, 15, 1)
                
                canon_poses_matrix = axis_angle_to_matrix(canon_poses_aa.reshape(-1, 3)) # [B*22, 3, 3]
                canon_poses_for_decanon = matrix_to_rotation_6d(canon_poses_matrix).reshape(bs, -1).unsqueeze(1) # [22, 6] -> [B(1), T(1), C(132)]
                
                canon_trans = canon_trans_for_decanon.transpose(1, 2).unsqueeze(2)
                canon_poses = canon_poses_for_decanon.transpose(1, 2).unsqueeze(2)
                # prefix: (B, C, 1, T)
                
                cur_prefix[:, :3] = canon_trans.to(cur_prefix.device) # [bs, 3, 1, 1]
                cur_prefix[:, 3:135] = canon_poses.to(cur_prefix.device) # [bs, 132, 1, 1]
                
                # cur_prefix[:, :3] = prefix_orig_trans # [1, 3, 1, 1]
                # cur_prefix[:, 3:135] = prefix_orig_poses # [1, 132, 1, 1]
                # [1, 267, 1, 1]
                
                cur_prefix_norm = (cur_prefix - self.global_mean.to(cur_prefix.device, dtype=torch.float)) / self.global_std.to(cur_prefix.device, dtype=torch.float)  # Normalize the prefix
                cur_prefix = deepcopy(cur_prefix_norm)
                
            # canonicalize 완료된 prefix를 넣어줌
            # 첫 iter에서는 이미 canonicalized되어 있으므로 제외
            cur_kargs['model_kwargs']['y']['prefix'] = deepcopy(cur_prefix)
            
            if dynamic_text_mode:
                cur_kargs['model_kwargs']['y']['text'] = [s[i] for s in kargs['model_kwargs']['y']['text']]
                if model.text_encoder_type == 'bert':
                    cur_kargs['model_kwargs']['y']['text_embed'] = (cur_kargs['model_kwargs']['y']['text_embed'][0][:, :, i], cur_kargs['model_kwargs']['y']['text_embed'][1][:, i])
                else:
                    raise NotImplementedError('DiP model only supports BERT text encoder at the moment. If you implement this, please send a PR!')
            
            # Sample the next prediction
            sample = self.sample_fn(model, autoregressive_shape, **cur_kargs)
            
            # denormalize the sample
            global_std_15 = self.global_std.expand(-1, -1, -1, 15).to(cur_prefix.device, dtype=torch.float)
            global_mean_15 = self.global_mean.expand(-1, -1, -1, 15).to(cur_prefix.device, dtype=torch.float)
            denorm_samples = deepcopy(sample) * global_std_15 + global_mean_15  # Denormalize the sample
            print('denorm_samples shape:', denorm_samples.shape) # [bs, 267, 1, 15]
            
            
            # sample은 prefix의 canonicalized coordinate를 따르기 때문에
            # decanonicalize 메소드를 적용하여 world coordinate로 복원
            # Buffer the sample
            if i != 0:
                sample_for_decanon = denorm_samples.cpu().squeeze(2).transpose(1, 2)  # [1, 15, 267]
                # sample_for_decanon = sample.clone().cpu().squeeze(2).transpose(1, 2)  # [1, 15, 267]
                sample_trans_for_decanon = sample_for_decanon[:, :, :3]  # [B, T, 3]
                
                # 6D rotation to axis-angle
                sample_poses_for_decanon = sample_for_decanon[:, :, 3:135]  # [1, 15, 132]
                sample_poses_matrix = rotation_6d_to_matrix(sample_poses_for_decanon.reshape(bs, 15, 22, 6))  # [1, 15, 22, 3, 3]
                sample_poses_aa = matrix_to_axis_angle(sample_poses_matrix).reshape(bs, 15, 66)  # [1, 15, 66]
                
                orig_trans, orig_poses = decanonicalize_sequence_for_sampler(sample_trans_for_decanon, sample_poses_aa, transf_rotmat, transf_transl, delta_T_for_decanon) # [1, 15, 3], [1, 15, 66]
                
                # axis-angle to 6D rotation
                orig_poses_matrix = axis_angle_to_matrix(orig_poses.reshape(bs, 15, 22, 3)) # [1, 15, 22, 3, 3]
                orig_poses_6d = matrix_to_rotation_6d(orig_poses_matrix).reshape(bs, 15, -1)  # [1, 15, 132]
                # [1, 267, 1, 15]
                full_decanon = torch.cat([orig_trans, orig_poses_6d], dim=2) # [1, 15, 135]
                full_decanon = full_decanon.transpose(1, 2).unsqueeze(2)  # [1, 135, 1, 15]
                # samples_for_buffer = sample.clone()
                samples_for_buffer = deepcopy(denorm_samples)
                samples_for_buffer[:, :135, :, :] = deepcopy(full_decanon)
                
                if i == n_iterations - 1:
                    samples_buf.append(samples_for_buffer[..., -self.args.pred_len:])
                    # samples_buf.append(denorm_samples_for_buffer)
                    cur_prefix = deepcopy(samples_for_buffer[..., -self.args.context_len:])
                else:
                    samples_buf.append(samples_for_buffer[..., -(self.args.pred_len-1):])
                    # samples_buf.append(denorm_samples_for_buffer)
                    cur_prefix = deepcopy(samples_for_buffer[..., -self.args.context_len:])
            else:
                samples_buf.append(denorm_samples[..., -(self.args.pred_len-1):])
                # samples_buf.append(sample.clone()[..., -self.args.pred_len:])
                cur_prefix = deepcopy(denorm_samples[..., -self.args.context_len:])

            # Update the prefix
            # cur_prefix = denorm_samples[..., -self.args.context_len:]
            # cur_prefix = sample.clone()[..., -self.args.context_len:]
            # print(f'prefix shape: {cur_prefix.shape}')

        full_batch = torch.cat(samples_buf, dim=-1)[..., :self.required_frames]  # 200 -> 196
        return full_batch
    
    # ex. N-th iteration
    # 1) prefix: (B, C, 1, T)
    # 2) canonicalize prefix
    # 3) store T_offset, R_offset
    # 4) sample the next prediction
    # 5) recover prediction to world coordinates by applying T_offset, R_offset
    # 6) buffer the sample
    # 7) update the prefix with the last context_len frames of the sample

    def recover_motion(self, prefix, sample, bm):
        """
        Recover the motion from the prefix and sample.
        This method is used to convert the sampled motion back to world coordinates.

        prefix: (B, C, 1, 1)    # P = 16 (prefix frame 개수), world coord -> canonicalized, normalized
        sample: (B, C, 1, P*15) # canonical coord -> denormed
        return: (B, C, 1, P*15) # world coord
        """
        
        # prefix는 canon 안 된 상태, sample은 15 frame씩 같은 canonicalized coordinate로 생성
        # prefix가 16 frame이 들어있을 것임 -> prefix의 i-th frame은 sample의 (i*15, (i+1)*15) frame에 해당
        # print(f'[DEBUG] recover_motion called with prefix shape: {prefix.shape}, sample shape: {sample.shape}')
        
        n_iter   = sample.shape[-1] // 15
        decanon_buf = [] # [bs, 267, 1, 240]이 되어야함
        bs = prefix.shape[0]
        pred_len = self.args.pred_len
        
        prefix_i = prefix.clone()
        for i in range(n_iter):
            if self.args.autoregressive_include_prefix:
                # decanon_buf.append(sample[..., :1].clone())
                sample_i = sample[..., (i*15)+1:(i+1)*15+1]
            else:
                sample_i = sample[..., (i*15):(i+1)*15]
                
            if i == 0:
                if self.args.autoregressive_include_prefix:
                    decanon_buf.append(sample[..., :1].clone())
                decanon_buf.append(sample_i.clone())
                prefix_i = sample_i[..., -1:].clone() # [B, C, 1, 1]
            else:
                prev_trans = prefix_i[:, :3].squeeze(2).transpose(1, 2) # [B, 1, 3]
                prev_rot6d = prefix_i[:, 3:135].squeeze(2).transpose(1, 2) # [B, 1, 132]
                prev_extra = prefix_i[:, 135:] # [5, 132, 1, 1]

                prev_rotmat = transforms.rotation_6d_to_matrix(prev_rot6d.reshape(bs, 1, 22, 6)) # [B, 1, 132] -> [B, 1, 22, 6] - [B, 1, 22, 3, 3]
                prev_aa = transforms.matrix_to_axis_angle(prev_rotmat) # [B,1,22,3,3] -> [B, 1,22,3]
                prev_poses = prev_aa.reshape(bs, 1, 22*3) # [B, 1, 22, 3] -> [B, 1, 66]
                # prev_poses = prev_aa.reshape(bs, -1, 3).transpose(1, 2).unsqueeze(1).reshape(bs, 1, -1)

                can_trans, can_poses, transf_R, transf_t, delta_T = canonicalize(
                    prev_trans.cpu(), # [B, T, 3] = [5, 1, 3]
                    prev_poses.cpu(), # [B, T, D] = [5, 1, 66]
                    bm
                ) # can_trans [5, 1, 3] can_poses [5, 1, 66]
                
                samp = sample_i.squeeze(2).transpose(1, 2)  # [B, 15, C]
                samp_trans = samp[:, :, :3]
                samp_rot6d = samp[:, :, 3:135].reshape(bs, 15, 22, 6) # [B, 15, 132] -> [B, 15, 22, 6]
                samp_rotmat = transforms.rotation_6d_to_matrix(samp_rot6d) # [B, 15, 22, 6] -> [B, 15, 22, 3, 3]
                samp_aa = transforms.matrix_to_axis_angle(samp_rotmat) # [B, 15, 22, 3, 3] -> [B, 15, 22, 3]
                samp_aa = samp_aa.reshape(bs, 15, 22*3) # [B, T, 22*3]
                samp_joints = samp[:, :, 135:201].reshape(bs, samp.shape[1], -1, 3)
                samp_vels = samp[:, :, 201:267].reshape(bs, samp.shape[1], -1, 3)
                
                # decanonicalize
                orig_trans, orig_poses = decanonicalize(
                    transf_R.to(samp_aa.device, dtype=samp_aa.dtype), transf_t.to(samp_aa.device, dtype=samp_aa.dtype),
                    samp_trans, samp_aa
                )
                
                # print(f'[DEBUG] samp_joints shape: {samp_joints.shape}, samp_vels shape: {samp_vels.shape}')
                orig_joints = decanonicalize_joints(
                    samp_joints, transf_R.to(samp_joints.device, dtype=samp_joints.dtype),
                    transf_t.to(samp_joints.device, dtype=samp_joints.dtype)
                )
                
                orig_velocities = decanonicalize_velocities(
                    samp_vels, transf_R.to(samp_vels.device, dtype=samp_vels.dtype)
                )

                orig_mat = transforms.axis_angle_to_matrix(orig_poses.reshape(bs,15,22, 3)) #(B,15,66) -> (B,15,22,3) -> (B,15,22,3,3)
                orig_6d = transforms.matrix_to_rotation_6d(orig_mat).reshape(bs, pred_len, -1) #(B,15,22,3,3) -> (B,15,22,6) -> (B,15,132)
                
                if self.args.using_acceleration:
                    samp_accs = samp[:, :, 267:333].reshape(bs, samp.shape[1], -1, 3)
                    orig_accs = decanonicalize_acceleration(
                        samp_accs, transf_R.to(samp_accs.device, dtype=samp_accs.dtype)
                    )
                    world = torch.cat([orig_trans, orig_6d, orig_joints.reshape(bs, pred_len, -1), orig_velocities.reshape(bs, pred_len, -1), orig_accs.reshape(bs, pred_len, -1)], dim=2)
                else:
                    world = torch.cat([orig_trans, orig_6d, orig_joints.reshape(bs, pred_len, -1), orig_velocities.reshape(bs, pred_len, -1)], dim=2) #(B, 15, 267)
                world = world.transpose(1, 2).unsqueeze(2)  # [B, C,1,T]
                # out = sample_i.clone()
                out = world.clone()
                
                # orig_mat = axis_angle_to_matrix(orig_poses.reshape(-1, 3))
                # orig_6d = matrix_to_rotation_6d(orig_mat).reshape(bs, pred_len, -1)
                # world = torch.cat([orig_trans, orig_6d], dim=2)
                # world = world.transpose(1, 2).unsqueeze(2)  # [B, C,1,T]
                # out = sample_i.clone()
                # out[:, :135, :, :] = world.clone()

                decanon_buf.append(out)
            
                prefix_i = out[..., -1:].clone()
            
        return torch.cat(decanon_buf, dim=-1)

    def sample_motion(self, model, shape, **kargs):
        bs = shape[0]
        pred_len = self.args.pred_len
        context_len = self.args.context_len
        n_iter = (self.required_frames // pred_len) + int(self.required_frames % pred_len > 0)

        samples_buf = []
        cur_prefix = kargs['model_kwargs']['y']['prefix'].clone()
        print(f'[DEBUG] cur_prefix shape: {cur_prefix.shape}')
        prefix_buf = cur_prefix.clone()
        bm = self.body_models_by_gender['male']

        ar_shape = list(shape)
        ar_shape[-1] = pred_len
        
        # pre-defined random betas
        shape_dim = 16
        betas = torch.randn(bs, shape_dim)

        # 기존과 다른 점
        # 1. prefix를 canonicalize하기만 하고, 이를 decanonicalize하지 않기
        # 2. 생성된 frame들은 모두 buffer에 그대로 쌓아주고, 다른 메소드에서 world로 복원
        # canonicalize -> normalize -> sample -> denormalize -> decanonicalize (in another method)
        for i in range(n_iter):
            if i != 0:
                # cur_prefix [5, 267, 1, 1] = [B, C, 1, T]
                prev_trans = cur_prefix[:, :3].squeeze(2).transpose(1, 2) # [B, 1, 3]
                prev_rot6d = cur_prefix[:, 3:135].squeeze(2).transpose(1, 2).contiguous() # [B, 1, 132]

                prev_joints = cur_prefix[:, 135:201].squeeze(2).transpose(1, 2) # [B, 1, 66]
                prev_velocities = cur_prefix[:, 201:267].squeeze(2).transpose(1, 2).contiguous() # [B, 1, 66]

                prev_rotmat = transforms.rotation_6d_to_matrix(prev_rot6d.reshape(bs, 1 , 22, 6)) # [B, 1,22,6] -> [B,1,22, 3, 3]
                prev_aa = transforms.matrix_to_axis_angle(prev_rotmat) # [B,1,22, 3, 3] -> [B, 1, 22, 3]
                prev_poses = prev_aa.reshape(bs, 1, -1) # [B, 1, 22, 3] -> [B, 1, 66]
                ######## last version ########
                # [B, T*22, 3] -> [B, 3, T*22] -> [B, 1, 3, T*22] -> [B, 1, T*22*3]

                # canonicalize
                can_trans, can_poses, transf_R, transf_t, delta_T = canonicalize(
                    prev_trans.cpu(), # [B, T, 3] = [5, 1, 3]
                    prev_poses.cpu(), # [B, T, D] = [5, 1, 66]
                    bm,
                    betas=betas.to(prev_poses.device, dtype=prev_poses.dtype)
                ) # can_trans [5, 1, 3] can_poses [5, 1, 66]
                
                can_B, can_T, _ = can_poses.shape # (5,1,66)
                can_poses = can_poses.squeeze(1) # (5,66)
                can_trans = can_trans.squeeze(1) # (5,3)
                
                # shape_dim = 10
                # beta = torch.randn(can_B, shape_dim, device=can_poses.device)
                # beta_flat = beta.repeat_interleave(can_T, dim=0)

                can_bodyconfig = {
                    'pose_body': can_poses[:, 3:66],
                    'trans': can_trans,
                    'root_orient': can_poses[:, :3],
                    'betas': betas.to(can_poses.device, dtype=can_poses.dtype)
                }
                can_poses = can_poses.unsqueeze(1) # [5, 1, 66]
                can_trans = can_trans.unsqueeze(1) # [5, 1, 3]
                
                can_joints = bm(return_verts=True, **can_bodyconfig).Jtr[:, :22, :] # (BS, 22, 3)
                can_joints = can_joints.reshape(bs, 1, 66) # (BS, 1, 66)
                
                
                can_velocities = canonicalize_velocities(
                    prev_velocities, # [B, T, 66] = [5, 1, 66]
                    transf_R.to(prev_velocities.device, dtype=prev_velocities.dtype)
                )
                
                # can_velocities *= 0
                # print(f"[DEBUG] can_velocities : {can_velocities}")

                can_rotmat = transforms.axis_angle_to_matrix(can_poses.reshape(bs, 22, 3)) # [5, 1, 66] -> [5, 22, 3] ->[5, 22, 3, 3]
                can_rot6d = transforms.matrix_to_rotation_6d(can_rotmat).reshape(bs, -1, 1, 1).to(cur_prefix.device, dtype=sample.dtype) # [5, 22, 3, 3]-> [5,22 ,6] → [5, 132, 1, 1]
                can_trans = can_trans.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype)
                # can_trans [5, 3, 1, 1] can_rot6d [5, 132, 1, 1]
                can_joints = can_joints.transpose(1, 2).unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                can_velocities = can_velocities.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                
                if self.args.using_acceleration:
                    prev_accs = cur_prefix[:, 267:333].squeeze(2).transpose(1, 2).contiguous()
                    can_accs = canonicalize_acceleration(
                        prev_accs,
                        transf_R.to(prev_accs.device, dtype=prev_accs.dtype)
                    )
                    can_accs = can_accs.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype)
                    
                    prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities, can_accs], dim=1)
                else:
                
                    # prefix_world = torch.cat([can_trans, can_rot6d, prev_extra], dim=1)
                    prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities], dim=1)
                
                # if i == 2:
                #     cur_prefix_vel = prefix_world.clone()
                #     # cur_prefix_vel[:, 201:267, :, :] = torch.zeros(66, device=prefix_world.device).float().unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                #     backflip_head = torch.tensor([0.0, 1.0 * self.args.action_velocity_scale, 0.0], device=prefix_world.device)
                #     forward_roll = torch.tensor([0.0, -0.5 * self.args.action_velocity_scale, -0.5 * self.args.action_velocity_scale], device=prefix_world.device)
                #     forward_run = torch.tensor([0.0, -1.0 * self.args.action_velocity_scale, 0.0], device=prefix_world.device)
                #     kick = torch.tensor([0, self.args.action_velocity_scale * -0.5, 0.0], device=prefix_world.device)
                    
                #     # backflip
                #     cur_prefix_vel[:1,246:249,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                #     # forward_roll
                #     cur_prefix_vel[1:2,246:249,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[1:2,249:252,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[1:2,252:255,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[1:2,255:258,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[1:2,258:261,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                #     # forward_run
                #     cur_prefix_vel[2:3,201:204,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[2:3,237:240,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[2:3,249:252,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[2:3,252:255,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                #     # left_kick
                #     cur_prefix_vel[3:4,213:216,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[3:4,222:225,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                    
                #     # right_kick
                #     cur_prefix_vel[4:,216:219,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                #     cur_prefix_vel[4:,225:228,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)

                #     prefix_world = cur_prefix_vel.clone()
                
                # prefix_world[:, 201:267, :, :] *= 0.5
                cur_prefix = ((prefix_world - self.global_mean.to(cur_prefix.device, dtype=sample.dtype)) / self.global_std.to(cur_prefix.device, dtype=sample.dtype)).clone()
                
            else:
                cur_prefix_vel = cur_prefix * self.global_std.to(cur_prefix.device, dtype=cur_prefix.dtype) + self.global_mean.to(cur_prefix.device, dtype=cur_prefix.dtype)
                # cur_prefix_vel = cur_prefix.clone()
                # cur_prefix_vel[:, 201:267, :, :] = torch.zeros(66, device=cur_prefix.device).float().unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
                # backflip_head = torch.tensor([0.0, 1.0 * self.args.action_velocity_scale, 0.0], device=cur_prefix.device)
                backflip_head = torch.tensor([0.0, 0.5 * self.args.action_velocity_scale, 0.5 * self.args.action_velocity_scale], device=cur_prefix.device)
                forward_roll = torch.tensor([0.0, -0.5 * self.args.action_velocity_scale, -0.5 * self.args.action_velocity_scale], device=cur_prefix.device)
                forward_run = torch.tensor([0.0, -1.0 * self.args.action_velocity_scale, 0.0], device=cur_prefix.device)
                kick = torch.tensor([0, self.args.action_velocity_scale * -0.5, 0.0], device=cur_prefix.device)
                
                # backflip
                cur_prefix_vel[:1,246:249,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                # 하도 뒤로 안 돌아서 넣어봄
                cur_prefix_vel[:1,249:252,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[:1,252:255,:,:] += backflip_head.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
                # forward_roll
                cur_prefix_vel[1:2,246:249,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[1:2,249:252,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[1:2,252:255,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[1:2,255:258,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[1:2,258:261,:,:] += forward_roll.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
                # forward_run
                cur_prefix_vel[2:3,201:204,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[2:3,237:240,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[2:3,249:252,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[2:3,252:255,:,:] += forward_run.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
                # left_kick
                cur_prefix_vel[3:4,213:216,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[3:4,222:225,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                
                # right_kick
                cur_prefix_vel[4:,216:219,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                cur_prefix_vel[4:,225:228,:,:] += kick.unsqueeze(0).unsqueeze(2).unsqueeze(3)

                cur_prefix = (cur_prefix_vel - self.global_mean.to(cur_prefix.device, dtype=cur_prefix.dtype)) / self.global_std.to(cur_prefix.device, dtype=cur_prefix.dtype)  # Normalize the prefix
                # cur_prefix = cur_prefix_vel.clone()


            kargs['model_kwargs']['y']['prefix'] = cur_prefix.clone()
            sample = self.sample_fn(model, ar_shape, **kargs)
            
            if self.args.autoregressive_include_prefix and i == 0:
                print('[DEBUG] Using autoregressive prefix')
                prefix_denorm = cur_prefix * self.global_std.to(cur_prefix.device, dtype=cur_prefix.dtype) + self.global_mean.to(cur_prefix.device, dtype=cur_prefix.dtype)
                samples_buf.append(prefix_denorm)
            
            sample_denorm = sample * self.global_std.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype) + self.global_mean.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype)
            # sample_denorm [B, C, 1, T]
                
            # temp = cur_prefix * self.global_std.to(sample.device, dtype=sample.dtype) + self.global_mean.to(sample.device, dtype=sample.dtype)
            # samples_buf.append(temp)
            # chunk = sample_denorm.clone()
            samples_buf.append(sample_denorm)
            cur_prefix = sample_denorm[..., -context_len:].clone()

        return self.recover_motion(prefix_buf, torch.cat(samples_buf, dim=-1), bm), betas
        # return torch.cat(samples_buf, dim=-1)[..., :self.required_frames]


    def sample_motion_1(self, model, shape, **kargs):
        bs = shape[0]
        pred_len = self.args.pred_len
        context_len = self.args.context_len
        n_iter = (self.required_frames // pred_len) + int(self.required_frames % pred_len > 0)

        samples_buf = []
        cur_prefix = kargs['model_kwargs']['y']['prefix'].clone()
        prefix_buf = cur_prefix.clone()
        bm = self.body_models_by_gender['male']

        ar_shape = list(shape)
        ar_shape[-1] = pred_len
        
        shape_dim = 16
        betas = torch.randn(bs, shape_dim)

        # 기존과 다른 점
        # 1. prefix를 canonicalize하기만 하고, 이를 decanonicalize하지 않기
        # 2. 생성된 frame들은 모두 buffer에 그대로 쌓아주고, 다른 메소드에서 world로 복원
        # canonicalize -> normalize -> sample -> denormalize -> decanonicalize (in another method)
        for i in range(n_iter):
            if i != 0:
                # cur_prefix [5, 267, 1, 1] = [B, C, 1, T]
                prev_trans = cur_prefix[:, :3].squeeze(2).transpose(1, 2) # [B, 1, 3]
                prev_rot6d = cur_prefix[:, 3:135].squeeze(2).transpose(1, 2).contiguous() # [B, 1, 132]

                prev_joints = cur_prefix[:, 135:201].squeeze(2).transpose(1, 2) # [B, 1, 66]
                prev_velocities = cur_prefix[:, 201:267].squeeze(2).transpose(1, 2).contiguous() # [B, 1, 66]

                prev_rotmat = transforms.rotation_6d_to_matrix(prev_rot6d.reshape(bs, 1 , 22, 6)) # [B, 1,22,6] -> [B,1,22, 3, 3]
                prev_aa = transforms.matrix_to_axis_angle(prev_rotmat) # [B,1,22, 3, 3] -> [B, 1, 22, 3]
                prev_poses = prev_aa.reshape(bs, 1, -1) # [B, 1, 22, 3] -> [B, 1, 66]
                ######## last version ########
                # [B, T*22, 3] -> [B, 3, T*22] -> [B, 1, 3, T*22] -> [B, 1, T*22*3]

                # canonicalize
                can_trans, can_poses, transf_R, transf_t, delta_T = canonicalize(
                    prev_trans.cpu(), # [B, T, 3] = [5, 1, 3]
                    prev_poses.cpu(), # [B, T, D] = [5, 1, 66]
                    bm,
                    betas=betas.to(prev_poses.device, dtype=prev_poses.dtype)
                ) # can_trans [5, 1, 3] can_poses [5, 1, 66]
                
                can_B, can_T, _ = can_poses.shape # (5,1,66)
                can_poses = can_poses.squeeze(1) # (5,66)
                can_trans = can_trans.squeeze(1) # (5,3)
                can_bodyconfig = {
                    'pose_body': can_poses[:, 3:66],
                    'trans': can_trans,
                    'root_orient': can_poses[:, :3],
                    'betas': betas.to(can_poses.device, dtype=can_poses.dtype)
                }
                can_poses = can_poses.unsqueeze(1) # [5, 1, 66]
                can_trans = can_trans.unsqueeze(1) # [5, 1, 3]
                
                can_joints = bm(return_verts=True, **can_bodyconfig).Jtr[:, :22, :] # (BS, 22, 3)
                can_joints = can_joints.reshape(bs, 1, 66) # (BS, 1, 66)
                
                
                can_velocities = canonicalize_velocities(
                    prev_velocities, # [B, T, 66] = [5, 1, 66]
                    transf_R.to(prev_velocities.device, dtype=prev_velocities.dtype)
                )
                
                # can_velocities *= 0
                # print(f"[DEBUG] can_velocities : {can_velocities}")

                can_rotmat = transforms.axis_angle_to_matrix(can_poses.reshape(bs, 22, 3)) # [5, 1, 66] -> [5, 22, 3] ->[5, 22, 3, 3]
                can_rot6d = transforms.matrix_to_rotation_6d(can_rotmat).reshape(bs, -1, 1, 1).to(cur_prefix.device, dtype=sample.dtype) # [5, 22, 3, 3]-> [5,22 ,6] → [5, 132, 1, 1]
                can_trans = can_trans.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype)
                # can_trans [5, 3, 1, 1] can_rot6d [5, 132, 1, 1]
                can_joints = can_joints.transpose(1, 2).unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                can_velocities = can_velocities.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                
                if self.args.using_acceleration:
                    prev_accs = cur_prefix[:, 267:333].squeeze(2).transpose(1, 2).contiguous()
                    can_accs = canonicalize_acceleration(
                        prev_accs,
                        transf_R.to(prev_accs.device, dtype=prev_accs.dtype)
                    )
                    can_accs = can_accs.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype)
                    
                    prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities, can_accs], dim=1)
                else:
                    # prefix_world = torch.cat([can_trans, can_rot6d, prev_extra], dim=1)
                    prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities], dim=1)
                
                # prefix_world[:, 201:267, :, :] *= 0.5
                cur_prefix = ((prefix_world - self.global_mean.to(cur_prefix.device, dtype=sample.dtype)) / self.global_std.to(cur_prefix.device, dtype=sample.dtype)).clone()
                
            kargs['model_kwargs']['y']['prefix'] = cur_prefix.clone()
            sample = self.sample_fn(model, ar_shape, **kargs)
            
            if self.args.autoregressive_include_prefix and i == 0:
                print('[DEBUG] Using autoregressive prefix')
                prefix_denorm = cur_prefix * self.global_std.to(cur_prefix.device, dtype=cur_prefix.dtype) + self.global_mean.to(cur_prefix.device, dtype=cur_prefix.dtype)
                samples_buf.append(prefix_denorm)
            
            sample_denorm = sample * self.global_std.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype) + self.global_mean.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype)
            # sample_denorm [B, C, 1, T]
                
            # chunk = sample_denorm.clone()
            samples_buf.append(sample_denorm)
            cur_prefix = sample_denorm[..., -context_len:].clone()

        return self.recover_motion(prefix_buf, torch.cat(samples_buf, dim=-1), bm), betas
        # return torch.cat(samples_buf, dim=-1)[..., :self.required_frames]
        
    def sample_motion_1_prefix_2(self, model, shape, **kargs):
        bs = shape[0]
        pred_len = self.args.pred_len
        context_len = self.args.context_len
        n_iter = (self.required_frames // pred_len) + int(self.required_frames % pred_len > 0)

        samples_buf = []
        cur_prefix = kargs['model_kwargs']['y']['prefix'].clone()
        prefix_buf = cur_prefix.clone()
        bm = self.body_models_by_gender['male']

        ar_shape = list(shape)
        ar_shape[-1] = pred_len
        
        shape_dim = 16
        betas = torch.randn(bs, shape_dim)

        for i in range(n_iter):
            if i != 0:
                # cur_prefix [5, 267, 1, 1] = [B, C, 1, T]
                prev_trans = cur_prefix[:, :3].squeeze(2).transpose(1, 2) # [B, 1, 3]
                prev_rot6d = cur_prefix[:, 3:135].squeeze(2).transpose(1, 2).contiguous() # [B, 1, 132]

                prev_joints = cur_prefix[:, 135:201].squeeze(2).transpose(1, 2) # [B, 1, 66]
                prev_velocities = cur_prefix[:, 201:267].squeeze(2).transpose(1, 2).contiguous() # [B, 1, 66]

                prev_rotmat = transforms.rotation_6d_to_matrix(prev_rot6d.reshape(bs, 1 , 22, 6)) # [B, 1,22,6] -> [B,1,22, 3, 3]
                prev_aa = transforms.matrix_to_axis_angle(prev_rotmat) # [B,1,22, 3, 3] -> [B, 1, 22, 3]
                prev_poses = prev_aa.reshape(bs, 1, -1) # [B, 1, 22, 3] -> [B, 1, 66]
                ######## last version ########
                # [B, T*22, 3] -> [B, 3, T*22] -> [B, 1, 3, T*22] -> [B, 1, T*22*3]

                # canonicalize
                can_trans, can_poses, transf_R, transf_t, delta_T = canonicalize(
                    prev_trans.cpu(), # [B, T, 3] = [5, 1, 3]
                    prev_poses.cpu(), # [B, T, D] = [5, 1, 66]
                    bm,
                    betas=betas.to(prev_poses.device, dtype=prev_poses.dtype)
                ) # can_trans [5, 1, 3] can_poses [5, 1, 66]
                
                can_B, can_T, _ = can_poses.shape # (5,1,66)
                can_poses = can_poses.squeeze(1) # (5,66)
                can_trans = can_trans.squeeze(1) # (5,3)
                can_bodyconfig = {
                    'pose_body': can_poses[:, 3:66],
                    'trans': can_trans,
                    'root_orient': can_poses[:, :3],
                    'betas': betas.to(can_poses.device, dtype=can_poses.dtype)
                }
                can_poses = can_poses.unsqueeze(1) # [5, 1, 66]
                can_trans = can_trans.unsqueeze(1) # [5, 1, 3]
                
                can_joints = bm(return_verts=True, **can_bodyconfig).Jtr[:, :22, :] # (BS, 22, 3)
                can_joints = can_joints.reshape(bs, 1, 66) # (BS, 1, 66)
                
                
                can_velocities = canonicalize_velocities(
                    prev_velocities, # [B, T, 66] = [5, 1, 66]
                    transf_R.to(prev_velocities.device, dtype=prev_velocities.dtype)
                )
                
                # can_velocities *= 0
                # print(f"[DEBUG] can_velocities : {can_velocities}")

                can_rotmat = transforms.axis_angle_to_matrix(can_poses.reshape(bs, 22, 3)) # [5, 1, 66] -> [5, 22, 3] ->[5, 22, 3, 3]
                can_rot6d = transforms.matrix_to_rotation_6d(can_rotmat).reshape(bs, -1, 1, 1).to(cur_prefix.device, dtype=sample.dtype) # [5, 22, 3, 3]-> [5,22 ,6] → [5, 132, 1, 1]
                can_trans = can_trans.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype)
                # can_trans [5, 3, 1, 1] can_rot6d [5, 132, 1, 1]
                can_joints = can_joints.transpose(1, 2).unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                can_velocities = can_velocities.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                
                if self.args.using_acceleration:
                    prev_accs = cur_prefix[:, 267:333].squeeze(2).transpose(1, 2).contiguous()
                    can_accs = canonicalize_acceleration(
                        prev_accs,
                        transf_R.to(prev_accs.device, dtype=prev_accs.dtype)
                    )
                    can_accs = can_accs.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype)
                    
                    prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities, can_accs], dim=1)
                else:
                    # prefix_world = torch.cat([can_trans, can_rot6d, prev_extra], dim=1)
                    prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities], dim=1)
                
                # prefix_world[:, 201:267, :, :] *= 0.5
                cur_prefix = ((prefix_world - self.global_mean.to(cur_prefix.device, dtype=sample.dtype)) / self.global_std.to(cur_prefix.device, dtype=sample.dtype)).clone()
                
            kargs['model_kwargs']['y']['prefix'] = cur_prefix.clone()
            sample = self.sample_fn(model, ar_shape, **kargs)
            
            if self.args.autoregressive_include_prefix and i == 0:
                print('[DEBUG] Using autoregressive prefix')
                prefix_denorm = cur_prefix * self.global_std.to(cur_prefix.device, dtype=cur_prefix.dtype) + self.global_mean.to(cur_prefix.device, dtype=cur_prefix.dtype)
                samples_buf.append(prefix_denorm)
            
            sample_denorm = sample * self.global_std.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype) + self.global_mean.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype)
            # sample_denorm [B, C, 1, T]
                
            # chunk = sample_denorm.clone()
            samples_buf.append(sample_denorm)
            cur_prefix = sample_denorm[..., -context_len:].clone()

        return self.recover_motion(prefix_buf, torch.cat(samples_buf, dim=-1), bm), betas
        # return torch.cat(samples_buf, dim=-1)[..., :self.required_frames]
        
        
        
    def sample_motion_ttp(self, model, shape, **kargs):
        # purpose of this function is to generate motion with replacing joint positions by forwarding SMPL-X
        bs = shape[0]
        pred_len = self.args.pred_len
        context_len = self.args.context_len
        n_iter = (self.required_frames // pred_len) + int(self.required_frames % pred_len > 0)

        samples_buf = []
        cur_prefix = kargs['model_kwargs']['y']['prefix'].clone()
        # print(f'[DEBUG] cur_prefix shape: {cur_prefix.shape}')
        prefix_buf = cur_prefix.clone()
        bm = self.body_models_by_gender['male']

        ar_shape = list(shape)
        ar_shape[-1] = pred_len
        
        # pre-defined random betas
        shape_dim = 16
        betas = torch.randn(bs, shape_dim)

        for i in range(n_iter):
            if i != 0:
                # cur_prefix [5, 267, 1, 1] = [B, C, 1, T]
                prev_trans = cur_prefix[:, :3].squeeze(2).transpose(1, 2) # [B, 1, 3]
                prev_rot6d = cur_prefix[:, 3:135].squeeze(2).transpose(1, 2).contiguous() # [B, 1, 132]

                prev_joints = cur_prefix[:, 135:201].squeeze(2).transpose(1, 2) # [B, 1, 66]
                prev_velocities = cur_prefix[:, 201:267].squeeze(2).transpose(1, 2).contiguous() # [B, 1, 66]

                prev_rotmat = transforms.rotation_6d_to_matrix(prev_rot6d.reshape(bs, 1 , 22, 6)) # [B, 1,22,6] -> [B,1,22, 3, 3]
                prev_aa = transforms.matrix_to_axis_angle(prev_rotmat) # [B,1,22, 3, 3] -> [B, 1, 22, 3]
                prev_poses = prev_aa.reshape(bs, 1, -1) # [B, 1, 22, 3] -> [B, 1, 66]
                ######## last version ########
                # [B, T*22, 3] -> [B, 3, T*22] -> [B, 1, 3, T*22] -> [B, 1, T*22*3]

                # canonicalize
                can_trans, can_poses, transf_R, transf_t, delta_T = canonicalize(
                    prev_trans.cpu(), # [B, T, 3] = [5, 1, 3]
                    prev_poses.cpu(), # [B, T, D] = [5, 1, 66]
                    bm,
                    betas=betas.to(prev_poses.device, dtype=prev_poses.dtype)
                ) # can_trans [5, 1, 3] can_poses [5, 1, 66]
                
                can_B, can_T, _ = can_poses.shape # (5,1,66)
                can_poses = can_poses.squeeze(1) # (5,66)
                can_trans = can_trans.squeeze(1) # (5,3)
                
                # shape_dim = 10
                # beta = torch.randn(can_B, shape_dim, device=can_poses.device)
                # beta_flat = beta.repeat_interleave(can_T, dim=0)

                can_bodyconfig = {
                    'pose_body': can_poses[:, 3:66],
                    'trans': can_trans,
                    'root_orient': can_poses[:, :3],
                    'betas': betas.to(can_poses.device, dtype=can_poses.dtype)
                }
                can_poses = can_poses.unsqueeze(1) # [5, 1, 66]
                can_trans = can_trans.unsqueeze(1) # [5, 1, 3]
                
                can_joints = bm(return_verts=True, **can_bodyconfig).Jtr[:, :22, :] # (BS, 22, 3)
                can_joints = can_joints.reshape(bs, 1, 66) # (BS, 1, 66)
                
                
                can_velocities = canonicalize_velocities(
                    prev_velocities, # [B, T, 66] = [5, 1, 66]
                    transf_R.to(prev_velocities.device, dtype=prev_velocities.dtype)
                )
                
                # can_velocities *= 0
                # print(f"[DEBUG] can_velocities : {can_velocities}")

                can_rotmat = transforms.axis_angle_to_matrix(can_poses.reshape(bs, 22, 3)) # [5, 1, 66] -> [5, 22, 3] ->[5, 22, 3, 3]
                can_rot6d = transforms.matrix_to_rotation_6d(can_rotmat).reshape(bs, -1, 1, 1).to(cur_prefix.device, dtype=sample.dtype) # [5, 22, 3, 3]-> [5,22 ,6] → [5, 132, 1, 1]
                can_trans = can_trans.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype)
                # can_trans [5, 3, 1, 1] can_rot6d [5, 132, 1, 1]
                can_joints = can_joints.transpose(1, 2).unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                can_velocities = can_velocities.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype) # [5, 66, 1, 1]
                
                if self.args.using_acceleration:
                    prev_accs = cur_prefix[:, 267:333].squeeze(2).transpose(1, 2).contiguous()
                    can_accs = canonicalize_acceleration(
                        prev_accs,
                        transf_R.to(prev_accs.device, dtype=prev_accs.dtype)
                    )
                    can_accs = can_accs.transpose(1, 2).contiguous().unsqueeze(2).to(cur_prefix.device, dtype=sample.dtype)
                    
                    prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities, can_accs], dim=1)
                else:
                
                    # prefix_world = torch.cat([can_trans, can_rot6d, prev_extra], dim=1)
                    prefix_world = torch.cat([can_trans, can_rot6d, can_joints, can_velocities], dim=1)
                
                cur_prefix = ((prefix_world - self.global_mean.to(cur_prefix.device, dtype=sample.dtype)) / self.global_std.to(cur_prefix.device, dtype=sample.dtype)).clone()
                

            kargs['model_kwargs']['y']['prefix'] = cur_prefix.clone()
            print(f"[DEBUG] cur_prefix before sampling: {cur_prefix.shape}")
            sample = self.sample_fn(model, ar_shape, **kargs)
            
            if self.args.autoregressive_include_prefix and i == 0:
                print('[DEBUG] Using autoregressive prefix')
                prefix_denorm = cur_prefix * self.global_std.to(cur_prefix.device, dtype=cur_prefix.dtype) + self.global_mean.to(cur_prefix.device, dtype=cur_prefix.dtype)
                samples_buf.append(prefix_denorm)
            
            sample_denorm = sample * self.global_std.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype) + self.global_mean.expand(-1, -1, -1, pred_len).to(sample.device, dtype=sample.dtype)
            # sample_denorm [B, C, 1, T]
                
            samples_buf.append(sample_denorm)
            cur_prefix = sample_denorm[..., -context_len:].clone()

        return self.recover_motion(prefix_buf, torch.cat(samples_buf, dim=-1), bm), betas