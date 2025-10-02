# This code is based on https://github.com/Mathux/ACTOR.git
import torch
# import utils.rotation_conversions as geometry
import pytorch3d.transforms as geometry

from utils.plot_3d_motion import plot_3d_motion_smplx

from model.smpl import SMPL, JOINTSTYPE_ROOT, SMPLX
# from .get_model import JOINTSTYPES
JOINTSTYPES = ["a2m", "a2mpl", "smpl", "vibe", "vertices"]
from human_body_prior.body_model.body_model import BodyModel

class Rotation2xyz:
    def __init__(self, device, dataset='amass'):
        self.device = device
        print(f"[DEBUG] Initializing Rotation2xyz on device: {device}")
        self.dataset = dataset
        # self.smpl_model = SMPL().eval().to(device)
        # self.smpl_model = SMPLX().eval().to(device)
        self.body_models_by_gender = {
            'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx', num_betas=16).to(device),
            'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx', num_betas=16).to(device),
        }
        self.smpl_model = self.body_models_by_gender["male"]

    def __call__(self, x, mask, pose_rep, translation, glob,
                 jointstype, vertstrans, betas=None, beta=0,
                 glob_rot=None, get_rotations_back=False, **kwargs):
        
        # print(f"[DEBUG] x shape: {x.shape}")  # [600, 267, 1, 15]
        # xyz는 [100, 24, 3, 15]임
        
        if pose_rep == "xyz":
            return x

        if mask is None:
            mask = torch.ones((x.shape[0], x.shape[-1]), dtype=bool, device=x.device)
        # print(f"[DEBUG] mask shape: {mask.shape}")  # [100, 15]

        if not glob and glob_rot is None:
            raise TypeError("You must specify global rotation if glob is False")

        if jointstype not in JOINTSTYPES:
            raise NotImplementedError("This jointstype is not implemented.")

        if translation:
            # (B, J, F, T)
            x_translations = x[:,:3]
            x_rotations = x[:,3:135]
            # x_translations = x[:, -1, :3]
            # x_rotations = x[:, :-1]
        else:
            x_rotations = x

        x_rotations = x_rotations.permute(0, 3, 1, 2)
        x_trans = x_translations.clone().permute(0, 3, 1, 2)
        # print(f"[DEBUG] x_trans.shape: {x_trans.shape}")  # (B, T, 3, 1)
        # print(f"[DEBUG] x_trans : {x_trans[0, :, :, :]}")
        # x_translations = x_translations.permute(0, 3, 1, 2)
        nsamples, time, njoints, feats = x_rotations.shape

        # Compute rotations (convert only masked sequences output)
        if pose_rep == "rotvec":
            rotations = geometry.axis_angle_to_matrix(x_rotations[mask])
        elif pose_rep == "rotmat":
            rotations = x_rotations[mask].view(-1, njoints, 3, 3)
        elif pose_rep == "rotquat":
            rotations = geometry.quaternion_to_matrix(x_rotations[mask])
        elif pose_rep == "rot6d":
            if mask.dim() == 4:
                mask = mask.permute(0, 3, 1, 2)
            # print(f"[DEBUG] x_rotations shape: {x_rotations.shape}")  # (nsamples, time, 132, 1)
            # print(f"[DEBUG] x_rotations[mask] shape: {x_rotations[mask].shape}")  # (nsamples*time, 132, 1)
            x_rot = x_rotations[mask].reshape(-1,22,6)
            rotations = geometry.rotation_6d_to_matrix(x_rot)
            # rotations = geometry.matrix_to_axis_angle(rotations)
            # rotations = geometry.rotation_6d_to_matrix(x_rotations[mask])
            
            x_trans = x_trans[mask].reshape(-1, 3)
            # print(f"[DEBUG] x_trans shape: {x_trans.shape}")  # (nsamples, 3, time)
        else:
            raise NotImplementedError("No geometry for this one.")

        if not glob:
            global_orient = torch.tensor(glob_rot, device=x.device)
            global_orient = geometry.axis_angle_to_matrix(global_orient).view(1, 1, 3, 3)
            global_orient = global_orient.repeat(len(rotations), 1, 1, 1)
        else:
            # print(f"[DEBUG] rotations shape: {rotations.shape}")  # [1200, 22, 3, 3]
            global_orient = rotations[:, 0]
            rotations = rotations[:, 1:]
            
            global_orient = geometry.matrix_to_axis_angle(global_orient).view(-1, 3)
            rotations = geometry.matrix_to_axis_angle(rotations).view(-1, 21*3)

        # if betas is None:
        #     betas = torch.zeros([rotations.shape[0], self.smpl_model.num_betas],
        #                         dtype=rotations.dtype, device=rotations.device)
        #     betas[:, 1] = beta

        # out = self.smpl_model(body_pose=rotations, global_orient=global_orient, betas=betas)
        
        # print(f"[DEBUG] rotations shape: {rotations.shape}")  # [1200, 21, 3, 3]
        # out = self.smpl_model(body_pose=rotations, global_orient=global_orient, betas=betas, transl=x_trans)
        
        bodyconfig = {}
        bodyconfig['pose_body'] = rotations
        bodyconfig['trans'] = x_trans.to(rotations.device)
        bodyconfig['root_orient'] = global_orient.to(rotations.device)
        # print(f"[DEBUG] pose shape: {bodyconfig['pose_body'].shape}") # 1500, 63
        # print(f"[DEBUG] trans shape: {bodyconfig['trans'].shape}") # 1500, 3
        # print(f"[DEBUG] root_orient shape: {bodyconfig['root_orient'].shape}") # 1500, 3
        # bodyconfig['betas'] = betas.to(rotations.device)
        
        if betas is None:
            print("Beta is None, using random betas")
            shape_dim = 16
            betas = torch.randn(nsamples, shape_dim, device=rotations.device)
        betas_repeat = betas.unsqueeze(1).repeat(1, time, 1)
        beta_flat = betas_repeat.reshape(-1, 16)
        # beta_flat = betas.repeat_interleave(time, dim=0)
        # print(f"[DEBUG] betas_repeat shape: {betas_repeat.shape}") # [100, 15, 16]
        # print(f"[DEBUG] does betas_repeat[0, 0] and [0, 10] match? in rot2xyz {betas_repeat[0, 0] == betas_repeat[0, 10]}")

        bodyconfig['betas'] = beta_flat.to(rotations.device)
        # print(f"[DEBUG] betas shape: {bodyconfig['betas'].shape}")
        
        smplx_out = self.smpl_model(return_verts=True, **bodyconfig)
        joints = smplx_out.Jtr[:, :22, :]  # [B,55, 3]
        # print(f"[DEBUG] joints shape: {joints.shape}")  # [1200, 22, 3]
        
        # print(f"[DEBUG] out: {out.keys()}")  # out.keys() should contain 'joints', 'vertices', etc.
        # get the desirable joints
        # joints = out[jointstype]

        # print(f"[DEBUG] mask shape: {mask.shape}")  # (nsamples, time)
        x_xyz = torch.empty(nsamples, time, joints.shape[1], 3, device=x.device, dtype=x.dtype)
        x_xyz[~mask] = 0
        x_xyz[mask] = joints.to(x.device, x.dtype)
        # print(f"[DEBUG] x_xyz shape: {x_xyz.shape}") # 100, 15, 22, 3

        x_xyz = x_xyz.permute(0, 2, 3, 1).contiguous() # (nsamples, 24, 3, time)
        # print(f"[DEBUG] x_xyz shape: {x_xyz.shape}")  # 100, 22, 3, 15

        # the first translation root at the origin on the prediction
        if jointstype != "vertices":
            rootindex = JOINTSTYPE_ROOT[jointstype]
            # x_xyz = x_xyz - x_xyz[:, [rootindex], :, :]

        # if translation and vertstrans:
            # [100, 3, 1, 15]
            # the first translation root at the origin
            # x_translations = x_translations - x_translations[:, :, [0]]
            # 이거 빼니깐 되네?
            # x_translations = x_translations - x_translations[:, :, :, [0]] # (nsamples, 3, 1, time)

            # add the translation to all the joints
            # x_translations = x_translations.permute(0, 2, 1, 3)  
            # tmp = x_translations[:, None, :, :]     # → [B, 1, 3, 1, T]
            # tmp = tmp.squeeze(3)
            # x_xyz = x_xyz + tmp

        if get_rotations_back:
            return x_xyz, rotations, global_orient
        else:
            return x_xyz
            # return joints.reshape(nsamples, time, joints.shape[1], 3).permute(0, 2, 3, 1).contiguous()
