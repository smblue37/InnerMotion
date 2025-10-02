import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy

# A wrapper model for Classifier-free guidance **SAMPLING** only
# https://arxiv.org/abs/2207.12598
class ClassifierFreeSampleModel(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model  # model is the actual model to run

        assert self.model.cond_mask_prob > 0, 'Cannot run a guided diffusion on a model that has not been trained with no conditions'

        # pointers to inner model
        self.rot2xyz = self.model.rot2xyz
        self.translation = self.model.translation
        self.njoints = self.model.njoints
        self.nfeats = self.model.nfeats
        self.data_rep = self.model.data_rep
        self.cond_mode = self.model.cond_mode
        self.encode_text = self.model.encode_text

    def forward(self, x, timesteps, y=None):
        cond_mode = self.model.cond_mode
        assert cond_mode in ['text', 'action']
        y_uncond = deepcopy(y)
        y_uncond['uncond'] = True
        out = self.model(x, timesteps, y)
        out_uncond = self.model(x, timesteps, y_uncond)
        return out_uncond + (y['scale'].view(-1, 1, 1, 1) * (out - out_uncond))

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
        """
        x: [batch_size, njoints, nfeats, max_frames]
        timesteps: [batch_size] (int)
        y: A dictionary that must contain:
           - 'scale_x0': Guidance scale for the prefix motion (w1 in the paper).
           - 'scale_velocity': Guidance scale for the velocity (w2 in the paper).
           - Other necessary conditions for the model.
        """
        # 1. 세 가지 다른 조건으로 모델을 세 번 호출합니다.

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
        
        w1 = 2
        w2 = 0.5

        # w1 = 1.5
        # w2 = 0.5

        # 논문에서는 pred_x0_uncond가 u([xt, dt], O, t)에 해당 (텍스트 제거)
        # pred_velocity_uncond가 u([xt, O], y, t)에 해당 (모션 제거)
        
        # PRIMAL 모델에 맞게 변수명을 매핑합니다:
        # 논문의 pred_no_text -> 우리 모델의 pred_x0_uncond
        # 논문의 pred_no_motion -> 우리 모델의 pred_velocity_uncond
        
        final_pred = (1 + w1 + w2) * pred_full - w1 * pred_x0_uncond - w2 * pred_velocity_uncond
        
        return final_pred