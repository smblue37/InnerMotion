import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
from model.rotation2xyz import Rotation2xyz
from model.BERT.BERT_encoder import load_bert
from utils.misc import WeightedSum


class MDM(nn.Module):
    def __init__(self, modeltype, njoints, nfeats, num_actions, translation, pose_rep, glob, glob_rot,
                 latent_dim=256, ff_size=1024, num_layers=8, num_heads=4, dropout=0.1,
                 ablation=None, activation="gelu", legacy=False, data_rep='rot6d', dataset='amass', clip_dim=512,
                 arch='trans_enc', emb_trans_dec=False, clip_version=None, **kargs):
        super().__init__()

        self.legacy = legacy
        self.modeltype = modeltype
        self.njoints = njoints
        self.nfeats = 1
        self.num_actions = num_actions
        self.data_rep = data_rep
        self.dataset = dataset

        self.pose_rep = pose_rep
        self.glob = glob
        self.glob_rot = glob_rot
        self.translation = translation

        self.latent_dim = latent_dim
        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout

        self.ablation = ablation
        self.activation = activation
        self.clip_dim = clip_dim
        self.action_emb = kargs.get('action_emb', None)
        if self.njoints == 267:
            self.input_feats = 267
        elif self.njoints == 333:
            self.input_feats = 333

        self.normalize_output = kargs.get('normalize_encoder_output', False)
        self.cond_mode = kargs.get('cond_mode', 'no_cond')
        self.cond_mask_prob = kargs.get('cond_mask_prob', 0.)
        self.mask_frames = kargs.get('mask_frames', False)
        self.arch = arch
        self.gru_emb_dim = self.latent_dim if self.arch == 'gru' else 0
        # self.input_process = InputProcess(self.data_rep, self.input_feats+self.gru_emb_dim, self.latent_dim)
        
        self.dropout_cond = kargs.get('dropout_cond', 'none')
        self.dropout_num = kargs.get('dropout_num', 0)
        self.eval_boolean = kargs.get('eval_boolean', False)
        
        print('[DEBUG]-mdm.py njoints', self.njoints)
        print('[DEBUG]-mdm.py latent_dim', self.latent_dim)
        print('[DEBUG]-mdm.py ff_size', self.ff_size)
        print('[DEBUG]-mdm.py num_layers', self.num_layers)
        print('[DEBUG]-mdm.py num_heads', self.num_heads)
        print('[DEBUG]-mdm.py dropout', self.dropout)
        print('[DEBUG]-mdm.py activation', self.activation)
        print('[DEBUG]-mdm.py input_feats', self.input_feats)
        print('[DEBUG]-mdm.py dropout_cond', self.dropout_cond)
        print('[DEBUG]-mdm.py dropout_num', self.dropout_num)
        print('[DEBUG]-mdm.py eval_boolean', self.eval_boolean)
        
        # case 0: no dropout
            # dropout_cond = 'none'
            # dropout_num = 0
        # case 1: vel non-dropout, prefix non-dropout
            # dropout_cond = 'vel'
            # dropout_num = 0
        # case 2: vel dropout, prefix non-dropout
            # dropout_cond = 'vel'
            # dropout_num = 1
        # case 3: vel dropout, prefix dropout
            # dropout_cond = 'vel'
            # dropout_num = 2
        # case 4: vel+pos non-dropout, prefix non-dropout
            # dropout_cond = 'vel_pos'
            # dropout_num = 0
        # case 5: vel+pos dropout, prefix non-dropout
            # dropout_cond = 'vel_pos'
            # dropout_num = 1
        # case 6: vel+pos dropout, prefix dropout
            # dropout_cond = 'vel_pos'
            # dropout_num = 2
        
        # for conditional dropout
        if self.cond_mode == 'inner-guidance':
            # velocity with prefix version
            # self.velocity_process = nn.Linear(66, self.latent_dim)
            
            # two linear layers to x_t 
            VEL_FEATS = 66
            ACC_FEATS = 66
            POS_FEATS = 66
            
            if self.dropout_cond == 'vel':
                ######## only vel version ( TODO - make if condition )
                self.velocity_process = nn.Linear(VEL_FEATS, int(self.latent_dim / 2))
                self.input_process = InputProcess(self.data_rep, self.input_feats+self.gru_emb_dim - VEL_FEATS, int(self.latent_dim / 2))
            
            elif self.dropout_cond == 'vel_pos':
                ######## vel + pos version
                self.velocity_process = nn.Linear(VEL_FEATS + POS_FEATS, int(self.latent_dim / 2))
                self.input_process = InputProcess(self.data_rep, self.input_feats+self.gru_emb_dim - VEL_FEATS - POS_FEATS, int(self.latent_dim / 2))
        else:
            self.input_process = InputProcess(self.data_rep, self.input_feats+self.gru_emb_dim, self.latent_dim)
            
        
        # self.x0_process = nn.Linear(self.input_feats, self.latent_dim)
        print('[DEBUG]')
        print(kargs)
        self.using_acceleration_condition = kargs.get('using_acceleration_condition', False)
        # self.using_acceleration = kargs.get('using_acceleration', False)
        print('[DEBUG]-mdm.py using_acceleration_condition', self.using_acceleration_condition)
        # print('[DEBUG]-mdm.py using_acceleration', self.using_acceleration)
        self.acc_feats = 66
        
        if self.using_acceleration_condition:
            self.x0_process = nn.Linear(self.input_feats-self.acc_feats, self.latent_dim)
            self.acc_process = nn.Linear(self.acc_feats, self.latent_dim)
        else:
            self.x0_process = nn.Linear(self.input_feats, self.latent_dim)

        # if self.using_acceleration_condition:
            # self.acc_process = AccelerationProcess(self.data_rep, self.acc_feats, self.latent_dim)
            # self.acc_process = nn.Linear(self.acc_feats, self.latent_dim)

        self.emb_policy = kargs.get('emb_policy', 'add')

        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout, max_len=kargs.get('pos_embed_max_len', 5000))
        self.emb_trans_dec = emb_trans_dec

        self.pred_len = kargs.get('pred_len', 0)
        self.context_len = kargs.get('context_len', 0)
        self.total_len = self.pred_len + self.context_len
        self.is_prefix_comp = self.total_len > 0
        self.all_goal_joint_names = kargs.get('all_goal_joint_names', [])
        
        self.multi_target_cond = kargs.get('multi_target_cond', False)
        self.multi_encoder_type = kargs.get('multi_encoder_type', 'multi')
        self.target_enc_layers = kargs.get('target_enc_layers', 1)
        if self.multi_target_cond:
            if self.multi_encoder_type == 'multi':
                self.embed_target_cond = EmbedTargetLocMulti(self.all_goal_joint_names, self.latent_dim)
            elif self.multi_encoder_type == 'single':
               self.embed_target_cond = EmbedTargetLocSingle(self.all_goal_joint_names, self.latent_dim, self.target_enc_layers)       
            elif self.multi_encoder_type == 'split':
               self.embed_target_cond = EmbedTargetLocSplit(self.all_goal_joint_names, self.latent_dim, self.target_enc_layers)     
        
        if self.arch == 'trans_enc':
            print("TRANS_ENC init")
            seqTransEncoderLayer = nn.TransformerEncoderLayer(d_model=self.latent_dim,
                                                              nhead=self.num_heads,
                                                              dim_feedforward=self.ff_size,
                                                              dropout=self.dropout,
                                                              activation=self.activation)

            self.seqTransEncoder = nn.TransformerEncoder(seqTransEncoderLayer,
                                                         num_layers=self.num_layers)
        elif self.arch == 'trans_dec':
            print("TRANS_DEC init")
            seqTransDecoderLayer = nn.TransformerDecoderLayer(d_model=self.latent_dim,
                                                              nhead=self.num_heads,
                                                              dim_feedforward=self.ff_size,
                                                              dropout=self.dropout,
                                                              activation=activation)
            self.seqTransDecoder = nn.TransformerDecoder(seqTransDecoderLayer,
                                                         num_layers=self.num_layers)
        elif self.arch == 'gru':
            print("GRU init")
            self.gru = nn.GRU(self.latent_dim, self.latent_dim, num_layers=self.num_layers, batch_first=True)
        else:
            raise ValueError('Please choose correct architecture [trans_enc, trans_dec, gru]')

        self.embed_timestep = TimestepEmbedder(self.latent_dim, self.sequence_pos_encoder)

        if self.cond_mode != 'no_cond' and self.dataset != 'amass':
            if 'text' in self.cond_mode:
                # We support CLIP encoder and DistilBERT
                print('EMBED TEXT')
                
                self.text_encoder_type = kargs.get('text_encoder_type', 'clip')
                
                if self.text_encoder_type == "clip":
                    print('Loading CLIP...')
                    self.clip_version = clip_version
                    self.clip_model = self.load_and_freeze_clip(clip_version)
                    self.encode_text = self.clip_encode_text
                elif self.text_encoder_type == 'bert':
                    assert self.arch == 'trans_dec'
                    # assert self.emb_trans_dec == False # passing just the time embed so it's fine
                    print("Loading BERT...")
                    # bert_model_path = 'model/BERT/distilbert-base-uncased'
                    bert_model_path = 'distilbert/distilbert-base-uncased'
                    self.clip_model = load_bert(bert_model_path)  # Sorry for that, the naming is for backward compatibility
                    self.encode_text = self.bert_encode_text
                    self.clip_dim = 768
                else:
                    raise ValueError('We only support [CLIP, BERT] text encoders') 
                
                self.embed_text = nn.Linear(self.clip_dim, self.latent_dim)
                
            if 'action' in self.cond_mode:
                self.embed_action = EmbedAction(self.num_actions, self.latent_dim)
                print('EMBED ACTION')

        self.output_process = OutputProcess(self.data_rep, self.input_feats, self.latent_dim, self.njoints, self.nfeats)

        self.rot2xyz = Rotation2xyz(device='cpu', dataset=self.dataset)
        
        self.dropout_x0 = None
        self.dropout_vel = None

    def parameters_wo_clip(self):
        return [p for name, p in self.named_parameters() if not name.startswith('clip_model.')]

    def load_and_freeze_clip(self, clip_version):
        clip_model, clip_preprocess = clip.load(clip_version, device='cpu',
                                                jit=False)  # Must set jit=False for training
        clip.model.convert_weights(
            clip_model)  # Actually this line is unnecessary since clip by default already on float16

        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model

    def mask_cond(self, cond, force_mask=False):
        bs = cond.shape[-2]
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_mask_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_mask_prob).view(1, bs, 1)  # 1-> use null_cond, 0-> use real cond
            return cond * (1. - mask)
        else:
            return cond
        
    def mask_cond(self, cond, cond_mask_prob, force_mask=False):
        print(f"[DEBUG] cond.shape: {cond.shape}, cond_mask_prob: {cond_mask_prob}, force_mask: {force_mask}")
        # bs = cond.shape[-2]
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and cond_mask_prob > 0.:
            print(f"[DEBUG] cond_mask_prob: {cond_mask_prob}")
            # mask = torch.bernoulli(torch.ones(bs, device=cond.device) * cond_mask_prob).view(1, bs, 1)  # 1-> use null_cond, 0-> use real cond
            bs = cond.shape[0]
            k = int(round(cond_mask_prob * bs))
            idx = torch.randperm(bs, device=cond.device)[:k]
            drop_idx = torch.zeros(bs, dtype=torch.bool, device=cond.device)
            drop_idx[idx] = True
            mask = torch.ones_like(cond)
            print(f'[DEBUG] drop_idx shape {drop_idx.shape}, sum {drop_idx.sum()}')
            print(f'[DEBUG] cond shape {cond.shape}')
            mask[drop_idx, :, :, :] = 0.0
            # print(f'[DEBUG] drop_idx[0]: {drop_idx[0]}')
            # print(f'[DEBUG] mask[0,:,:,:]: {mask[0,:,:,:]}')
            cond = cond * mask
            print(f"[DEBUG] mask.shape: {mask.shape}")
            return cond, mask
            # return cond * (1. - mask), mask
        # else:
        #     return cond

    def clip_encode_text(self, raw_text):
        # raw_text - list (batch_size length) of strings with input text prompts
        device = next(self.parameters()).device
        max_text_len = 20 if self.dataset in ['humanml', 'kit'] else None  # Specific hardcoding for humanml dataset
        if max_text_len is not None:
            default_context_length = 77
            context_length = max_text_len + 2 # start_token + 20 + end_token
            assert context_length < default_context_length
            texts = clip.tokenize(raw_text, context_length=context_length, truncate=True).to(device) # [bs, context_length] # if n_tokens > context_length -> will truncate
            # print('texts', texts.shape)
            zero_pad = torch.zeros([texts.shape[0], default_context_length-context_length], dtype=texts.dtype, device=texts.device)
            texts = torch.cat([texts, zero_pad], dim=1)
            # print('texts after pad', texts.shape, texts)
        else:
            texts = clip.tokenize(raw_text, truncate=True).to(device) # [bs, context_length] # if n_tokens > 77 -> will truncate
        return self.clip_model.encode_text(texts).float().unsqueeze(0)
    
    def bert_encode_text(self, raw_text):
        # enc_text = self.clip_model(raw_text)
        # enc_text = enc_text.permute(1, 0, 2)
        # return enc_text
        enc_text, mask = self.clip_model(raw_text)  # self.clip_model.get_last_hidden_state(raw_text, return_mask=True)  # mask: False means no token there
        enc_text = enc_text.permute(1, 0, 2)
        mask = ~mask  # mask: True means no token there, we invert since the meaning of mask for transformer is inverted  https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
        return enc_text, mask

    def forward(self, x, timesteps, y=None):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """
        bs, njoints, nfeats, nframes = x.shape
        # print(f"[DEBUG] x shape: {x.shape}")  # [bs, njoints, nfeats, nframes]
        # bs, nfeats, nframes = x.shape
        time_emb = self.embed_timestep(timesteps)  # [1, bs, d]

        y['dropout'] = self.dropout_cond
        # print(f"[DEBUG] y keys: {y.keys()}")

        if 'target_cond' in y.keys():
            # NOTE: We don't use CFG for joints - but we do wat to support uncond sampling for generation and eval!
            time_emb += self.mask_cond(self.embed_target_cond(y['target_cond'], y['target_joint_names'], y['is_heading'])[None], force_mask=y.get('target_uncond', False))  # For uncond support and CFG
            # time_emb += self.embed_target_cond(y['target_cond'], y['target_joint_names'], y['is_heading'])[None]  

        # Build input for prefix completion
        if self.is_prefix_comp:
            # before reproducing the in-context conditioning
            # x = torch.cat([y['prefix'], x], dim=-1)
                
            if self.using_acceleration_condition:
                prefix = y['prefix'][:,:267,:,:]
                prefix_acc = y['prefix'][:,267:,:,:]
                
                x0_bs, x0_njoints, x0_nfeats, x0_nframes = prefix.shape
                x0 = prefix.permute((3, 0, 1, 2)).reshape(x0_nframes, x0_bs, -1)
                x0 = self.x0_process(x0)
                acc = prefix_acc.permute((3, 0, 1, 2)).reshape(x0_nframes, x0_bs, -1)
                acc = self.acc_process(acc)
            else:
                # when using in-context conditioning
                x0_bs, x0_njoints, x0_nfeats, x0_nframes = y['prefix'].shape
                # print(f"[DEBUG] x0_bs: {x0_bs}, x0_njoints: {x0_njoints}, x0_nfeats: {x0_nfeats}, x0_nframes: {x0_nframes}")
                
                if (self.dropout_cond == 'vel' or self.dropout_cond == 'vel_pos') and self.dropout_num == 2:
                    x0 = y['prefix']
                    print(f"[DEBUG] x0 shape before mask: {x0.shape}")
                    print(f"[DEBUG] y['drop_x0_mask'] shape: {y['drop_x0_mask'].shape}, sum: {y['drop_x0_mask'].sum()}")
                    x0 = y['drop_x0_mask'] * x0
                    print(f"[DEBUG] x0 shape after mask: {x0.shape}, sum: {x0.sum()}")
                    x0 = x0.permute((3, 0, 1, 2)).reshape(x0_nframes, x0_bs, x0_njoints*x0_nfeats)
                    x0 = self.x0_process(x0)
                else:
                    x0 = y['prefix'].permute((3, 0, 1, 2)).reshape(x0_nframes, x0_bs, x0_njoints*x0_nfeats)
                    x0 = self.x0_process(x0)
            
            # x0 = self.input_process(y['prefix'])
            
            y['mask'] = torch.cat([torch.ones([bs, 1, 1, self.context_len], dtype=y['mask'].dtype, device=y['mask'].device), 
                                   y['mask']], dim=-1)

        force_mask = y.get('uncond', False)
        force_mask_x0 = y.get('uncond_x0', False)
        force_mask_vel = y.get('uncond_velocity', False)
        # print(f"[DEBUG] force_mask: {force_mask}, force_mask_x0: {force_mask_x0}, force_mask_vel: {force_mask_vel}")
        # print(f"[DEBUG] self.cond_mode: {self.cond_mode}")
        if 'text' in self.cond_mode:
            if 'text_embed' in y.keys():  # caching option
                enc_text = y['text_embed']
            else:
                enc_text = self.encode_text(y['text'])
            if type(enc_text) == tuple:
                enc_text, text_mask = enc_text
                if text_mask.shape[0] == 1 and bs > 1:  # casting mask for the single-prompt-for-all case
                    text_mask = torch.repeat_interleave(text_mask, bs, dim=0)
            text_emb = self.embed_text(self.mask_cond(enc_text, force_mask=force_mask))  # casting mask for the single-prompt-for-all case
            if self.emb_policy == 'add':
                emb = text_emb + time_emb
            else:
                emb = torch.cat([time_emb, text_emb], dim=0)
                text_mask = torch.cat([torch.zeros_like(text_mask[:, 0:1]), text_mask], dim=1)
        if 'action' in self.cond_mode:
            action_emb = self.embed_action(y['action'])
            emb = time_emb + self.mask_cond(action_emb, force_mask=force_mask)
        if self.cond_mode == 'no_cond': 
            # before reproducing the in-context conditioning (unconstrained)
            # emb = time_emb
            
            # in-context conditioning
            emb = time_emb + x0
                        
        if self.cond_mode == 'inner-guidance':
            # x: [batch_size, njoints, nfeats, max_frames]
            
            # velocity with prefix version
            # x_vel = x[:, 201:267, :, :]
            
            # x_vel_bs, x_vel_njoints, x_vel_nfeats, x_vel_nframes = x_vel.shape
            # x_vel = x_vel.permute((3, 0, 1, 2)).reshape(x_vel_nframes, x_vel_bs, -1)
            # x_vel = self.velocity_process(x_vel)

            # cond_vel = self.mask_cond(x_vel, 0.2, force_mask=force_mask_vel)
            # cond_vel = torch.mean(cond_vel, dim=0, keepdim=True)
            # cond_x0 = self.mask_cond(x0, 0.3, force_mask=force_mask_x0)
            # emb = time_emb + cond_x0 + cond_vel
            
            # two linear layers to x_t 
            
            if self.dropout_cond == 'vel' or self.dropout_cond == 'vel_pos':
                # only vel version ( TODO - make if condition )
                
                if self.dropout_num == 2 and self.eval_boolean == False:
                    # cond_x0, cond_x0_mask = self.mask_cond(x0, 0.1, force_mask=force_mask_x0)
                    # cond_x0 = y['drop_x0_mask'] * x0
                    cond_x0 = x0
                    cond_x0_mask = y['drop_x0_mask']
                else:
                    cond_x0 = x0
                    cond_x0_mask = None
                    
                print(f"[DEBUG] cond_x0 shape: {cond_x0.shape}")
                    
                # if self.is_dropped(cond_x0):
                if cond_x0_mask is not None:
                    print("[DEBUG] cond_x0 is dropped")
                    # y['dropout_x0'] = cond_x0_mask
                    self.dropout_x0 = cond_x0_mask.clone()
                else:
                    print("[DEBUG] cond_x0 is NOT dropped")
                    # y['dropout_x0'] = None
                    self.dropout_x0 = None
                print(f"[DEBUG] time_emb shape: {time_emb.shape}, cond_x0 shape: {cond_x0.shape}")
                emb = time_emb + cond_x0

        if self.arch == 'gru':
            # x_reshaped = x.reshape(bs, njoints*nfeats, 1, nframes)
            x_reshaped = x.reshape(bs, nfeats, 1, nframes)
            emb_gru = emb.repeat(nframes, 1, 1)     #[#frames, bs, d]
            emb_gru = emb_gru.permute(1, 2, 0)      #[bs, d, #frames]
            emb_gru = emb_gru.reshape(bs, self.latent_dim, 1, nframes)  #[bs, d, 1, #frames]
            x = torch.cat((x_reshaped, emb_gru), axis=1)  #[bs, d+joints*feat, 1, #frames]

        
        # if self.using_acceleration_condition:
        #     acc = self.acc_process(x[:,:,:,:2])  # [bs, njoints, nfeats, nframes]
        #     emb += acc
        
        if self.using_acceleration_condition:
            emb += acc

        if self.cond_mode == 'inner-guidance':
            # two linear layers to x_t 
            
            if self.dropout_cond == 'vel':
                ######## only vel version ( TODO - make if condition )
                # x: [batch_size, njoints, nfeats, max_frames]
                
                # 1. divide x into vel and non-vel
                x_vel = x[:, 201:267, :, :] # [bs, 66, 1, nframes]
                x_nonvel = x[:, :201, :, :] # [bs, 201, 1, nframes]
                
                # 2. process vel and non-vel separately
                x_vel_bs, x_vel_njoints, x_vel_nfeats, x_vel_nframes = x_vel.shape
                
                if self.dropout_num > 0 and self.eval_boolean == False:
                    # cond_vel, cond_vel_mask = self.mask_cond(x_vel, 0.1, force_mask=force_mask_vel)
                    cond_vel_mask = y['drop_cond_mask'][:, 201:267, :, :]
                    cond_vel = cond_vel_mask * x_vel
                    print(f"[DEBUG] cond_vel shape after mask_cond: {cond_vel.shape}")
                else:
                    if force_mask_vel == True:
                        print("[DEBUG] force_mask_vel is True")
                        cond_vel_mask = y['drop_cond_mask'][:, 201:267, :, :]
                        print(f"[DEBUG] cond_vel_mask shape: {cond_vel_mask.shape}, sum: {cond_vel_mask.sum()}")
                        print(f"[DEBUG] x_vel shape: {x_vel.shape}, sum: {x_vel.sum()}")
                        cond_vel_mask[:, :, :, :] = 0.0
                        cond_vel = cond_vel_mask * x_vel
                    else:
                        print("[DEBUG] force_mask_vel is False")
                        cond_vel = x_vel
                        cond_vel_mask = None
                
                cond_vel = cond_vel.permute((3, 0, 1, 2)).reshape(x_vel_nframes, x_vel_bs, -1)
                cond_vel = self.velocity_process(cond_vel)  # [nframes, bs, d/2]
                x_nonvel = self.input_process(x_nonvel)  # [nframes, bs, d/2]
                
                # if self.is_dropped(cond_vel):
                if cond_vel_mask is not None:
                    print("[DEBUG] cond_vel is dropped")
                    # y['dropout_cond'] = cond_vel_mask
                    self.dropout_vel = cond_vel_mask.clone()
                    print(f"[DEBUG] self.dropout_vel shape: {self.dropout_vel.shape}, sum: {self.dropout_vel.sum()}")
                else:
                    print("[DEBUG] cond_vel is NOT dropped")
                    # y['dropout_cond'] = None
                    self.dropout_vel = None

                # 3. concat back vel and non-vel
                x = torch.cat((x_nonvel, cond_vel), dim=-1)  # [nframes, bs, d]
                # print(f"[DEBUG] x shape after input_process and concat: {x.shape}")  # [nframes, bs, d]
            
            elif self.dropout_cond == 'vel_pos':
                ######## vel + pos version
                # 1. divide x into vel+pos and non-vel+pos
                x_vel = x[:, 135:267, :, :] # [bs, 66*2, 1, nframes]
                x_nonvel = x[:, :135, :, :] # [bs, 135, 1, nframes]
                
                # 2. process vel and non-vel separately
                x_vel_bs, x_vel_njoints, x_vel_nfeats, x_vel_nframes = x_vel.shape
                
                if self.dropout_num > 0 and self.eval_boolean == False:
                    # cond_vel, cond_vel_mask = self.mask_cond(x_vel, 0.1, force_mask=force_mask_vel)
                    
                    cond_vel_mask = y['drop_cond_mask'][:, 135:267, :, :]
                    cond_vel = cond_vel_mask * x_vel
                    print(f"[DEBUG] cond_vel shape after mask_cond: {cond_vel.shape}")
                    
                else: # no dropout
                    cond_vel = x_vel
                    cond_vel_mask = None
                
                cond_vel = cond_vel.permute((3, 0, 1, 2)).reshape(x_vel_nframes, x_vel_bs, -1)
                cond_vel = self.velocity_process(cond_vel)  # [nframes, bs, d/2]
                x_nonvel = self.input_process(x_nonvel)  # [nframes, bs, d/2]
                
                # if self.is_dropped(cond_vel):
                if cond_vel_mask is not None:
                    print("[DEBUG] cond_vel is dropped")
                    # y['dropout_cond'] = cond_vel_mask
                    self.dropout_vel = cond_vel_mask.clone()
                else:
                    print("[DEBUG] cond_vel is NOT dropped")
                    # y['dropout_cond'] = None
                    self.dropout_vel = None

                # 3. concat back vel and non-vel
                x = torch.cat((x_nonvel, cond_vel), dim=-1)  # [nframes, bs, d]
            
        else:
            x = self.input_process(x)

        # TODO - move to collate
        frames_mask = None
        is_valid_mask = y['mask'].shape[-1] > 1  # Don't use mask with the generate script
        if self.mask_frames and is_valid_mask:
            frames_mask = torch.logical_not(y['mask'][..., :x.shape[0]].squeeze(1).squeeze(1)).to(device=x.device)
            if self.emb_trans_dec or self.arch == 'trans_enc':
                step_mask = torch.zeros((bs, 1), dtype=torch.bool, device=x.device)
                frames_mask = torch.cat([step_mask, frames_mask], dim=1)

        if self.arch == 'trans_enc':
            if self.using_acceleration_condition:
                xseq = torch.cat((emb, x), axis=0)  # [seqlen+1, bs, d]
            else:
                # adding the timestep embed
                xseq = torch.cat((emb, x), axis=0)  # [seqlen+1, bs, d]
            xseq = self.sequence_pos_encoder(xseq)  # [seqlen+1, bs, d]
            
            # print(f"[DEBUG] xseq shape: {xseq.shape}, frames_mask shape: {frames_mask.shape if frames_mask is not None else 'None'}")
            
            # 마지막에 context_len만큼 자르기 때문에 그대로
            output = self.seqTransEncoder(xseq, src_key_padding_mask=frames_mask)
            # output = self.seqTransEncoder(xseq, src_key_padding_mask=frames_mask)[1:]  # , src_key_padding_mask=~maskseq)  # [seqlen, bs, d]
            # print(f"[DEBUG] output shape after seqTransEncoder: {output.shape}")

        elif self.arch == 'trans_dec':
            if self.emb_trans_dec:
                xseq = torch.cat((time_emb, x), axis=0)
            else:
                xseq = x
            xseq = self.sequence_pos_encoder(xseq)  # [seqlen+1, bs, d]

            if self.text_encoder_type == 'clip':
                output = self.seqTransDecoder(tgt=xseq, memory=emb, tgt_key_padding_mask=frames_mask)
            elif self.text_encoder_type == 'bert':
                output = self.seqTransDecoder(tgt=xseq, memory=emb, memory_key_padding_mask=text_mask, tgt_key_padding_mask=frames_mask)  # Rotem's bug fix
            else:
                raise ValueError()

            if self.emb_trans_dec:
                output = output[1:] # [seqlen, bs, d]

        elif self.arch == 'gru':
            xseq = x
            xseq = self.sequence_pos_encoder(xseq)  # [seqlen, bs, d]
            output, _ = self.gru(xseq)

        # Extract completed suffix
        if self.is_prefix_comp:
            output = output[self.context_len:]
            y['mask'] = y['mask'][..., self.context_len:]
        
        output = self.output_process(output)  # [bs, njoints, nfeats, nframes]
        return output


    def _apply(self, fn):
        super()._apply(fn)
        self.rot2xyz.smpl_model._apply(fn)


    def train(self, *args, **kwargs):
        super().train(*args, **kwargs)
        self.rot2xyz.smpl_model.train(*args, **kwargs)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # not used in the final model
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, latent_dim, sequence_pos_encoder):
        super().__init__()
        self.latent_dim = latent_dim
        self.sequence_pos_encoder = sequence_pos_encoder

        time_embed_dim = self.latent_dim
        self.time_embed = nn.Sequential(
            nn.Linear(self.latent_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

    def forward(self, timesteps):
        return self.time_embed(self.sequence_pos_encoder.pe[timesteps]).permute(1, 0, 2)


class InputProcess(nn.Module):
    def __init__(self, data_rep, input_feats, latent_dim):
        super().__init__()
        self.data_rep = data_rep
        # self.input_feats = input_feats
        # self.input_feats = 267
        self.input_feats = input_feats
        print("InputProcess input_feats", self.input_feats)
        self.latent_dim = latent_dim
        print("InputProcess data_rep", self.data_rep)
        print("InputProcess input_feats", self.input_feats)
        print("InputProcess latent_dim", self.latent_dim)
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)
        if self.data_rep == 'rot_vel':
            self.velEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        bs, njoints, nfeats, nframes = x.shape
        x = x.permute((3, 0, 1, 2)).reshape(nframes, bs, njoints*nfeats)
        # bs, nfeats, nframes = x.shape
        # x = x.permute((2, 0, 1))
        # x = x.permute((2, 0, 1)).reshape(nframes*bs, nfeats)  # [seqlen*bs, d]

        if self.data_rep in ['rot6d', 'xyz', 'hml_vec', 'rotvec']:
            # print(f"InputProcess x shape: {x.shape}")
            x = self.poseEmbedding(x)  # [seqlen, bs, d]
            return x
        elif self.data_rep == 'rot_vel':
            first_pose = x[[0]]  # [1, bs, 150]
            first_pose = self.poseEmbedding(first_pose)  # [1, bs, d]
            vel = x[1:]  # [seqlen-1, bs, 150]
            vel = self.velEmbedding(vel)  # [seqlen-1, bs, d]
            return torch.cat((first_pose, vel), axis=0)  # [seqlen, bs, d]
        else:
            raise ValueError

class AccelerationProcess(nn.Module):
    def __init__(self, data_rep, input_feats, latent_dim):
        super().__init__()
        self.data_rep = data_rep
        self.input_feats = input_feats
        print("AccelerationProcess input_feats", self.input_feats)
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)
        if self.data_rep == 'rot_vel':
            self.velEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        bs, njoints, nfeats, nframes = x.shape # [bs, 267, 1, 2]
        # print(f"AccelerationProcess x shape: {x.shape}") 
        # joint velocity [201:267]
        acc = (x[:, 201:267, :, 1] - x[:, 201:267, :, 0]).unsqueeze(-1)  # [bs, 66, 1, 1]
        # print(f"AccelerationProcess acc shape: {acc.shape}")
        
        acc = acc.permute((3, 0, 1, 2)).reshape(1, bs, self.input_feats)

        if self.data_rep in ['rot6d', 'xyz', 'hml_vec', 'rotvec']:
            acc = self.poseEmbedding(acc)  # [seqlen, bs, d]
            # print(f"AccelerationProcess acc shape after poseEmbedding: {acc.shape}")
            return acc
        elif self.data_rep == 'rot_vel':
            first_pose = x[[0]]  # [1, bs, 150]
            first_pose = self.poseEmbedding(first_pose)  # [1, bs, d]
            vel = x[1:]  # [seqlen-1, bs, 150]
            vel = self.velEmbedding(vel)  # [seqlen-1, bs, d]
            return torch.cat((first_pose, vel), axis=0)  # [seqlen, bs, d]
        else:
            raise ValueError

class OutputProcess(nn.Module):
    def __init__(self, data_rep, input_feats, latent_dim, njoints, nfeats):
        super().__init__()
        self.data_rep = data_rep
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.njoints = njoints
        self.nfeats = nfeats
        self.poseFinal = nn.Linear(self.latent_dim, self.input_feats)
        if self.data_rep == 'rot_vel':
            self.velFinal = nn.Linear(self.latent_dim, self.input_feats)

    def forward(self, output):
        nframes, bs, d = output.shape
        # print(f"mdm.py OutputProcess output shape: {output.shape}")
        if self.data_rep in ['rot6d', 'xyz', 'hml_vec', 'rotvec']:
            output = self.poseFinal(output)  # [seqlen, bs, 150]
            # print(f"mdm.py OutputProcess output shape after poseFinal: {output.shape}")
        elif self.data_rep == 'rot_vel':
            first_pose = output[[0]]  # [1, bs, d]
            first_pose = self.poseFinal(first_pose)  # [1, bs, 150]
            vel = output[1:]  # [seqlen-1, bs, d]
            vel = self.velFinal(vel)  # [seqlen-1, bs, 150]
            output = torch.cat((first_pose, vel), axis=0)  # [seqlen, bs, 150]
        else:
            raise ValueError
        # print(f"njoints {self.njoints}, nfeats {self.nfeats}")
        # output = output.reshape(nframes, bs, self.njoints, self.nfeats)
        if self.input_feats == 267:
            output = output.reshape(nframes, bs, 267, 1)
        elif self.input_feats == 333:
            output = output.reshape(nframes, bs, 333, 1)
        output = output.permute(1, 2, 3, 0)  # [bs, njoints, nfeats, nframes]
        return output


class EmbedAction(nn.Module):
    def __init__(self, num_actions, latent_dim):
        super().__init__()
        self.action_embedding = nn.Parameter(torch.randn(num_actions, latent_dim))

    def forward(self, input):
        idx = input[:, 0].to(torch.long)  # an index array must be long
        output = self.action_embedding[idx]
        return output
    
class EmbedTargetLocSingle(nn.Module):
    def __init__(self, all_goal_joint_names, latent_dim, num_layers=1):
        super().__init__()
        self.extended_goal_joint_names = all_goal_joint_names + ['traj', 'heading']
        self.target_cond_dim = len(self.extended_goal_joint_names) * 4  # 4 => (x,y,z,is_valid)
        self.latent_dim = latent_dim
        _layers = [nn.Linear(self.target_cond_dim, self.latent_dim)]
        for _ in range(num_layers):
            _layers += [nn.SiLU(), nn.Linear(self.latent_dim, self.latent_dim)]
        self.mlp = nn.Sequential(*_layers)

    def forward(self, input, target_joint_names, target_heading):
        # TODO - generate validity from outside the model
        validity = torch.zeros_like(input)[..., :1]
        for sample_idx, sample_joint_names in enumerate(target_joint_names):
            sample_joint_names_w_heading = np.append(sample_joint_names, 'heading') if target_heading[sample_idx] else sample_joint_names
            for j in sample_joint_names_w_heading:
                validity[sample_idx, self.extended_goal_joint_names.index(j)] = 1.

        mlp_input = torch.cat([input, validity], dim=-1).view(input.shape[0], -1)
        return self.mlp(mlp_input)


class EmbedTargetLocSplit(nn.Module):
    def __init__(self, all_goal_joint_names, latent_dim, num_layers=1):
        super().__init__()
        self.extended_goal_joint_names = all_goal_joint_names + ['traj', 'heading']
        self.target_cond_dim = 4
        self.latent_dim = latent_dim
        self.splited_dim = self.latent_dim // len(self.extended_goal_joint_names)
        assert self.latent_dim % len(self.extended_goal_joint_names) == 0
        self.mini_mlps = nn.ModuleList()
        for _ in self.extended_goal_joint_names:
            _layers = [nn.Linear(self.target_cond_dim, self.splited_dim)]
            for _ in range(num_layers):
                _layers += [nn.SiLU(), nn.Linear(self.splited_dim, self.splited_dim)]
            self.mini_mlps.append(nn.Sequential(*_layers))

    def forward(self, input, target_joint_names, target_heading):
        # TODO - generate validity from outside the model
        validity = torch.zeros_like(input)[..., :1]
        for sample_idx, sample_joint_names in enumerate(target_joint_names):
            sample_joint_names_w_heading = np.append(sample_joint_names, 'heading') if target_heading[sample_idx] else sample_joint_names
            for j in sample_joint_names_w_heading:
                validity[sample_idx, self.extended_goal_joint_names.index(j)] = 1.

        mlp_input = torch.cat([input, validity], dim=-1)
        mlp_splits = [self.mini_mlps[i](mlp_input[:, i]) for i in range(mlp_input.shape[1])] 
        return torch.cat(mlp_splits, dim=-1)
  
class EmbedTargetLocMulti(nn.Module):
    def __init__(self, all_goal_joint_names, latent_dim):
        super().__init__()
        
        # todo: use a tensor of weight per joint, and another one for biases, then apply a selection in one go like we to for actions
        self.extended_goal_joint_names = all_goal_joint_names + ['traj', 'heading']
        self.extended_goal_joint_idx = {joint_name: idx for idx, joint_name in enumerate(self.extended_goal_joint_names)}
        self.n_extended_goal_joints = len(self.extended_goal_joint_names)
        self.target_loc_emb = nn.ParameterDict({joint_name: 
            nn.Sequential(
                nn.Linear(3, latent_dim),
                nn.SiLU(),
                nn.Linear(latent_dim, latent_dim)) 
            for joint_name in self.extended_goal_joint_names})  # todo: check if 3 works for heading and traj
            # nn.Linear(3, latent_dim) for joint_name in self.extended_goal_joint_names})  # todo: check if 3 works for heading and traj
        self.target_all_loc_emb = WeightedSum(self.n_extended_goal_joints) # nn.Linear(self.n_extended_goal_joints, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, input, target_joint_names, target_heading):
        output = torch.zeros((input.shape[0], self.latent_dim), dtype=input.dtype, device=input.device)
        
        # Iterate over the batch and apply the appropriate filter for each joint
        for sample_idx, sample_joint_names in enumerate(target_joint_names):
            sample_joint_names_w_heading = np.append(sample_joint_names, 'heading') if target_heading[sample_idx] else sample_joint_names
            output_one_sample = torch.zeros((self.n_extended_goal_joints, self.latent_dim), dtype=input.dtype, device=input.device)
            for joint_name in sample_joint_names_w_heading:
                layer = self.target_loc_emb[joint_name]
                output_one_sample[self.extended_goal_joint_idx[joint_name]] = layer(input[sample_idx, self.extended_goal_joint_idx[joint_name]])  
            output[sample_idx] = self.target_all_loc_emb(output_one_sample)
            # print(torch.where(output_one_sample.sum(axis=1)!=0)[0].cpu().numpy())
               
        return output
