
FOOT_JOINTS_IDX = [10, 11]  # left and right foot joints indices in the joints array
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
import json
import os
import argparse

def calc_jerk(joints, fps=20):
    """
    joints: B x T x 22 x 3 (torch tensor)
    """
    if isinstance(joints, np.ndarray):
        joints = torch.tensor(joints, dtype=torch.float32)
    assert joints.ndim == 4 and joints.shape[2] == 22 and joints.shape[3] == 3, "Joints should be of shape (B, T, 22, 3)"
    vel = joints[:, 1:] - joints[:, :-1]  # --> B x T-1 x 22 x 3
    vel = vel * fps
    acc = vel[:, 1:] - vel[:, :-1]  # --> B x T-2 x 22 x 3
    acc = acc * fps
    jerk = acc[:, 1:] - acc[:, :-1]  # --> B x T-3 x 22 x 3
    jerk = jerk * fps
    jerk = torch.sqrt((jerk ** 2).sum(dim=-1))  # --> B x T-3 x 22, compute L2 norm of jerk
    return jerk.mean()

def calc_skate(joints, foot_floor_thresh=0.03, fps=20):
    """
    joints: B x T x 22 x 3
    """
    if isinstance(joints, np.ndarray):
        joints = torch.tensor(joints, dtype=torch.float32)
    assert joints.ndim == 4 and joints.shape[2] == 22 and joints.shape[3] == 3, "Joints should be of shape (B, T, 22, 3)"
    foot_joints = joints[:, :, FOOT_JOINTS_IDX, :]
    # foot_joints_height = foot_joints[:, :, :, 2]  # [B, T, foot]
    foot_joints_height = foot_joints[:, :, :, 1]  # [B, T, foot] - using y-axis for height
    foot_joints_diff = torch.norm(foot_joints[:, 1:] - foot_joints[:, :-1], dim=-1, p=2)  # [B, T-1, foot]
    foot_joints_height_consecutive_max = torch.maximum(foot_joints_height[:, :-1],
                                                       foot_joints_height[:, 1:])  # maximum height of current or previous frame
    skate = foot_joints_diff * (
                2 - 2 ** (foot_joints_height_consecutive_max / foot_floor_thresh).clamp(min=0, max=1))  # [B, F, foot]
    return skate.mean() * fps


def calc_floor_projection(joints, foot_floor_thresh=0.02):
    """
    joints: B x T x 22 x 3
    """
    if isinstance(joints, np.ndarray):
        joints = torch.tensor(joints, dtype=torch.float32)
    assert joints.ndim == 4 and joints.shape[2] == 22 and joints.shape[3] == 3, "Joints should be of shape (B, T, 22, 3)"
    
    lowest_joint = joints[:, :, :, 1].min(dim=-1)[0]  # [B, T, 22] -> [B, T]
    # if lowest joint is below the threshold, we consider it as a floor projection
    floor_projection = (lowest_joint < -1 * foot_floor_thresh).float()  # [B, T]
    # Calculate the mean of the floor projection
    # This gives the proportion of frames where the lowest joint is below the threshold
    floor_projection = floor_projection.mean(dim=1)  # [B]
    return floor_projection.mean()

def calculate_skating_ratio(motions, fps=20.0, thresh_height=0.05, thresh_vel=0.50, avg_window=5):
    """
    # motons: [bs, 22, 3, max_len]  or [bs, T, 22, 3]
    """
    if isinstance(motions, np.ndarray):
        motions = torch.tensor(motions, dtype=torch.float32)
    assert motions.ndim == 4
    if motions.shape[2] == 22 and motions.shape[3] == 3:
        motions = motions.permute(0, 2, 3, 1)  # [bs, T, 22, 3] to [bs, 22, 3, T]

    batch_size = motions.shape[0]
    # 10 left, 11 right foot. XZ plane, y up
    # motions [bs, 22, 3, max_len]
    verts_feet = motions[:, FOOT_JOINTS_IDX, :, :].detach().cpu().numpy()  # [bs, 2, 3, max_len]
    verts_feet_plane_vel = np.linalg.norm(verts_feet[:, :, [0, 2], 1:] - verts_feet[:, :, [0, 2], :-1],  axis=2) * fps  # [bs, 2, max_len-1]
    # [bs, 2, max_len-1]
    vel_avg = uniform_filter1d(verts_feet_plane_vel, axis=-1, size=avg_window, mode='constant', origin=0)

    verts_feet_height = verts_feet[:, :, 1, :]  # [bs, 2, max_len]
    # If feet touch ground in agjecent frames
    feet_contact = np.logical_and((verts_feet_height[:, :, :-1] < thresh_height), (verts_feet_height[:, :, 1:] < thresh_height))  # [bs, 2, max_len - 1]
    # skate velocity
    skate_vel = feet_contact * vel_avg

    # it must both skating in the current frame
    skating = np.logical_and(feet_contact, (verts_feet_plane_vel > thresh_vel))
    # and also skate in the windows of frames
    skating = np.logical_and(skating, (vel_avg > thresh_vel))

    # Both feet slide
    # skating = np.logical_or(skating[:, 0, :], skating[:, 1, :]) # [bs, max_len -1]
    
    # when both foot joints are in contact with the ground (within a tolerance of 5cm) and their horizontal velocities are both above 15cm/s
    skating = np.logical_and(skating[:, 0, :], skating[:, 1, :])
    skating_ratio = np.sum(skating, axis=1) / skating.shape[1]
    
    return skating_ratio, skate_vel

def calc_metrics(motions, fps=20.0, thresh_height=0.05, thresh_vel=0.15, avg_window=5):
    """
    
    Calculate skating metrics from motion data.
    motions: [bs, T, 22, 3], z up!!!!!
    """
    # to y up
    if isinstance(motions, np.ndarray):
        motions = torch.tensor(motions, dtype=torch.float32)
    motions = motions[:, :, :, [0, 2, 1]]  # [B, T, 22, 3]
    motions = motions.unsqueeze(1)  # [B, 1, T, 22, 3]
    
    foot_skating_ration_list = []
    foot_skating_list = []
    floor_projection_list = []
    for i in range(motions.shape[0]):
        skating_ratio, skate_vel = calculate_skating_ratio(motions[i], fps=fps, thresh_height=thresh_height, thresh_vel=thresh_vel, avg_window=avg_window)
        foot_skating = calc_skate(motions[i], foot_floor_thresh=thresh_height, fps=fps)
        floor_projection = calc_floor_projection(motions[i], foot_floor_thresh=thresh_height)

        foot_skating_ration_list.append(skating_ratio)
        foot_skating_list.append(foot_skating)
        floor_projection_list.append(floor_projection)
    return {
        "skating_ratio": float(np.mean(foot_skating_ration_list)),
        "foot_skating": float(np.mean(foot_skating_list)),
        "floor_projection": float(np.mean(floor_projection_list))
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npy_path", type=str)
    args = parser.parse_args()

    FRAME = 240

    joint_list = np.load(args.npy_path, allow_pickle=True)
    joint_list = joint_list[:,:FRAME]
    print(f"Joint list shape: {joint_list.shape}")  # Debugging line to check the shape of joint_list 
    # Full sequences shape: (240, 240, 22, 3)
    # joint_list # (225, 180, 22, 3)
    
    # permute joint x,y,z 
    # y up to z up
    new_joint_list = joint_list[:, :, :, [0, 2, 1]]  # [B, T, 22, 3]
    
    # z up
    # new_joint_list = joint_list[:, :, :, [0, 1, 2]]  # [B, T, 22, 3]
    
    joint_list = np.expand_dims(new_joint_list, axis=1)
    metrics = {}
    skating_ratio_list = []
    foot_skating_list = []
    floor_projection_list = []
    for i in range(len(joint_list)):
        skating_ratio = calculate_skating_ratio(joint_list[i], fps=30,thresh_height=0.05, thresh_vel=0.15, avg_window=5)[0] # (1, 240, 22, 3)
        skating_ratio_list.append(skating_ratio)
  
        foot_skating = calc_skate(joint_list[i], foot_floor_thresh=0.05, fps=30)
        foot_skating_list.append(foot_skating)
        
        floor_projection = calc_floor_projection(joint_list[i], foot_floor_thresh=0.05)
        floor_projection_list.append(floor_projection)
        
    # skating_ratio = np.mean(skating_ratio_list)
    # foot_skating = np.mean(foot_skating_list)
    # floor_projection = np.mean(floor_projection_list)
    skating_ratio = np.array(skating_ratio_list).mean()
    foot_skating = np.array(foot_skating_list).mean()
    floor_projection = np.array(floor_projection_list).mean()

    metrics["skating_ratio"] = float(skating_ratio)
    metrics["foot_skating"] = float(foot_skating)
    metrics["floor_projection"] = float(floor_projection)

    print(f"Skating Ratio: {skating_ratio:.4f}")
    print(f"Foot Skating: {foot_skating:.4f}")
    print(f"Floor Projection: {floor_projection:.4f}")  
    

    save_dir = os.path.dirname(args.npy_path)
    with open(os.path.join(save_dir, "skating_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)