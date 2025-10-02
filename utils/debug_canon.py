import os
import numpy as np
import torch
from utils.canonicalize_humanml3d_smplx import canonicalize, decanonicalize, canonicalize_joints, decanonicalize_joints, canonicalize_velocities, decanonicalize_velocities
from human_body_prior.body_model.body_model import BodyModel
from pytorch3d.transforms import matrix_to_axis_angle, axis_angle_to_matrix, rotation_6d_to_matrix, matrix_to_rotation_6d

# make pseudo data for debugging
def main():
    # Set up the body model
    body_models_by_gender = {
        'male': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_MALE.npz', model_type='smplx'),
        'female': BodyModel(bm_fname='/scratch2/smsm0307/human_motion/models_lockedhead/smplx/SMPLX_FEMALE.npz', model_type='smplx'),
    }
    bm = body_models_by_gender['male']

    # Create a random 267-dim motion (root translation, root orientation, joint rotations, joint positions, and velocities)
    # motion representation has (1, 10, 267) shape
    B = 1  # batch size
    T = 10  # number of frames
    D = 267  # number of dimensions (root translation, root orientation, joint rotations
    motion = torch.randn(B, T, D)  # Random motion data
    trans = motion[:, :, :3]  # Root translation
    poses = motion[:, :, 3:135]  # Joint rotations
    position = motion[:, :, 135:201]  # Joint positions
    velocity = motion[:, :, 201:267]  # Joint velocities

    poses_aa = matrix_to_axis_angle(rotation_6d_to_matrix(poses.reshape(-1, 6)))
    poses_aa = poses_aa.reshape(B, T, -1)
    print(f"[DEBUG] trans shape: {trans.shape}") # [1, 10, 3]
    print(f"[DEBUG] poses_aa shape: {poses_aa.shape}") # [1, 10, 66]

    # Canonicalize the pose and shape
    canon_trans, canon_poses, transf_R, transf_t, delta_T = canonicalize(trans, poses, bm)
    print(f"[DEBUG] canon_trans shape: {canon_trans.shape}") # [1, 10, 3]
    print(f"[DEBUG] canon_poses shape: {canon_poses.shape}") # [1, 10, 132]
    print(f"[DEBUG] transf_R shape: {transf_R.shape}") # [1, 3, 3]
    print(f"[DEBUG] transf_t shape: {transf_t.shape}") # [1, 1, 3]

    can_joints = canonicalize_joints(position, transf_R, transf_t)
    can_velocities = canonicalize_velocities(velocity, transf_R)
    print(f"[DEBUG] can_joints shape: {can_joints.shape}") # [1, 10, 66]
    print(f"[DEBUG] can_velocities shape: {can_velocities.shape}") # [1, 10, 66]

    # Decanonicalize the pose and shape
    decanon_trans, decanon_poses = decanonicalize(transf_R, transf_t, canon_trans, canon_poses)
    print(f"[DEBUG] decanonical_trans shape: {decanon_trans.shape}") # [1, 10, 3]
    print(f"[DEBUG] decanonical_pose shape: {decanon_poses.shape}") # [1, 10, 132]
    can_joints = can_joints.reshape(B, T, -1, 3)
    can_velocities = can_velocities.reshape(B, T, -1, 3)
    decanon_joints = decanonicalize_joints(can_joints, transf_R, transf_t)
    decanon_velocities = decanonicalize_velocities(can_velocities, transf_R)
    print(f"[DEBUG] decanon_joints shape: {decanon_joints.shape}") # [1, 10, 22, 3]
    print(f"[DEBUG] decanon_velocities shape: {decanon_velocities.shape}") # [1, 10, 22, 3]
    
    if torch.allclose(decanon_trans, trans, atol=1e-4):
        print("Decanonicalized translation matches original translation")
    else:
        print("Decanonicalized translation does not match original translation")
    
    if torch.allclose(decanon_poses, poses, atol=1e-4):
        print("Decanonicalized poses match original poses")
    else:
        print("Decanonicalized poses do not match original poses")
    
    if torch.allclose(decanon_joints, position.reshape(B, T, -1, 3), atol=1e-4):
        print("Decanonicalized joints match original joints")
    else:
        print("Decanonicalized joints do not match original joints")
        print(f"[DEBUG] decanon_joints[0, 0, :, :]: {decanon_joints[0, 0, :, :]}")
        print(f"[DEBUG] position[0, 0, :, :]: {position.reshape(B, T, -1, 3)[0, 0, :, :]}")
    
    if torch.allclose(decanon_velocities, velocity.reshape(B, T, -1, 3), atol=1e-4):
        print("Decanonicalized velocities match original velocities")
    else:
        print("Decanonicalized velocities do not match original velocities")
        print(f"[DEBUG] decanon_velocities[0, 0, :, :]: {decanon_velocities[0, 0, :, :]}")
        print(f"[DEBUG] velocity[0, 0, :, :]: {velocity.reshape(B, T, -1, 3)[0, 0, :, :]}")
    
    # assert torch.allclose(decanon_joints, position.reshape(B, T, -1, 3)), "Decanonicalized joints do not match original joints"
    # assert torch.allclose(decanon_velocities, velocity.reshape(B, T, -1, 3)), "Decanonicalized velocities do not match original velocities"

    # print("Original Pose:", pose)
    # print("Canonical Pose:", canonical_pose)
    # print("Decanonicalized Pose:", decanonical_pose)
    
# execute the main function
if __name__ == "__main__":
    main()