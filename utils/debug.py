from utils import canonicalize_humanml3d_smplx
import numpy as np
import torch
import smplx
from human_body_prior.body_model.body_model import BodyModel
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle
from pytorch3d import transforms
def orthonormalize(R: torch.Tensor) -> torch.Tensor:
    """
    SVD-based orthonormalization to enforce R @ R^T = I and det = 1
    R: [..., 3, 3]
    """
    # print(f"[DEBUG] orthonormalize input shape: {R.shape}")
    orig_shape = R.shape
    R_flat = R.reshape(-1, 3, 3)
    U, _, V = torch.svd(R_flat)
    Rn = U @ V.transpose(-2, -1)
    return Rn.reshape(orig_shape)

if __name__ == "__main__":
    # random seed
    seed = 44
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_pytorch3d = True  # Use pytorch3d for rotation conversions
    T = 10
    rot_mat = torch.randn(1, 3, 3)
    rot_mat = orthonormalize(rot_mat)
    ori_aa = torch.randn(1, T, 3)
    if not use_pytorch3d:
        ori_mat = axis_angle_to_matrix(ori_aa) # (1,T, 3,3)
    else:
        ori_mat = transforms.axis_angle_to_matrix(ori_aa)  # (1,T,3,3)
    new_mat = torch.einsum('bij,btjk->btik', rot_mat.permute(0,2,1), ori_mat)  # [B,T,3,3]
    
    rec_mat = torch.einsum('bij,btjk->btik', rot_mat, new_mat)  # [B,T,3,3]
    if not use_pytorch3d:
        rec_aa = matrix_to_axis_angle(rec_mat)  # (1,T,3)
    else:
        rec_aa = transforms.matrix_to_axis_angle(rec_mat)  # (1,T,3)
    # check if the original and recovered matrices are close
    if torch.allclose(ori_mat, rec_mat, atol=1e-5):
        print("The original and recovered matrices are close.")
    else:
        print("The original and recovered matrices are NOT close.")
        print(f"Original matrix: {ori_mat}")
        print(f"Recovered matrix: {rec_mat}")
        # print the difference
        print(f"Difference: {torch.abs(ori_mat - rec_mat).max()}")
    
    # Check if the original and recovered axis angles are close
    if torch.allclose(ori_aa, rec_aa, atol=1e-5):
        print("The original and recovered axis angles are close.")
    else:
        print("The original and recovered axis angles are NOT close.")
        print(f"Original axis angles: {ori_aa}")
        print(f"Recovered axis angles: {rec_aa}")
        # print the difference
        print(f"Difference: {torch.abs(ori_aa - rec_aa).max()}")
        
    ori_mat_2 = axis_angle_to_matrix(rec_aa)  # (1,T,3,3)
    rec_mat_2 = axis_angle_to_matrix(ori_aa)  # (1,T,3,3)
    if torch.allclose(ori_mat_2, rec_mat_2, atol=1e-5):
        print("The original and recovered matrices from axis angles are close.")
    else:       
        print("The original and recovered matrices from axis angles are NOT close.")