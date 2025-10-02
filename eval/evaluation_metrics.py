import os
import numpy as np
import torch

def load_samples_from_directory(directory):
    """
    Load all samples from a directory containing .npy files.
    Then, all samples are converted to a tensor and returned as one tensor.
    The subdirectory would be directories, so we need to load all files in the file of subdirectory.
    """

    FRAME = 240
    
    samples = []
    rotations = []
    # Iterate through all directories in the directory
    num = 0
    for subdir, dirs, files in os.walk(directory):
        for filename in files:
            if filename.endswith('.npy'):
                file_path = os.path.join(subdir, filename)
                sample = np.load(file_path, allow_pickle=True).item()
                print(f"[DEBUG] Loaded sample from {file_path}")
                print(f"[DEBUG] Sample shape: {sample['motion'].shape}")
                num += 1
                samples.append(sample['motion'])
                rotations.append(sample['samples'])
                print(f"[DEBUG] Loaded rotations shape: {sample['samples'].shape}")

    full_sequences = np.concatenate(samples, axis=0)
    full_sequences = np.transpose(full_sequences, (0, 3, 1, 2))
    full_sequences = full_sequences[:, :FRAME, :, :]
    print(f"[DEBUG] Full sequences shape: {full_sequences.shape}")
    print(f"[DEBUG] Total number of samples loaded: {num}")
    np.save(os.path.join(directory, 'full_sequences.npy'), full_sequences)

    full_rotations = np.concatenate(rotations, axis=0)
    # full_rotations = full_rotations.reshape(-1, 90, 21, 3) # (N, 90, 21, 3)
    full_rotations = np.transpose(full_rotations, (0, 3, 1, 2))
    full_rotations = full_rotations[:, :FRAME, :, :]
    print(f"[DEBUG] Full rotations shape: {full_rotations.shape}")
    np.save(os.path.join(directory, 'full_rotations.npy'), full_rotations)

    return torch.tensor(full_sequences, dtype=torch.float32)
    # return torch.tensor(np.concatenate(samples, axis=0)) if samples else torch.empty(0)

def ANCR(full_sequences):
    """
    Compute the Average Non-Collision Ratio (ANCR) for a set of full sequences.
    In paper, collision is defined as the case when the lowest body joint is deeper than 5cm below the ground plane.
    """
    ancr = 0.0
    for seq in full_sequences:
        lowest_joint = seq[:, 1, :].min(dim=1)[0]  # Get the lowest joint (y-axis)
        collisions = (lowest_joint < -0.05).float().mean()  # Check for collisions
        ancr += (1 - collisions)  # Compute non-collision ratio
    return ancr / len(full_sequences) if full_sequences else 0.0

def main(args=None):
    """
    Main function to evaluate perturbation velocity sampling.
    """
    # directory = '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/test_split'
    
    BASE_DIR = '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test'
    
    # BASE_DIR = '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/cfg'
    
    # dir_list = ['realism_acc_500k',
    #             'realism_indep_acc_500k',
    #             'realism_r1v1_500k',
    #             'realism_r1v5_500k',
    #             'realism_r5v1_500k',
    #             'realism_r5v5_500k']
    
    # dir_list = ['responsiveness_acc_500k',
    #             'responsiveness_indep_acc_500k',
    #             'responsiveness_r1v1_500k',
    #             'responsiveness_r1v5_500k',
    #             'responsiveness_r5v1_500k',
    #             'responsiveness_r5v5_500k']
    
    # dir_list = ['realism_v100_500k',
    #             'realism_v500_500k',
    #             'realism_v1000_500k']
    
    # dir_list = ['realism_v100_700k',
    #             'realism_v500_700k',
    #             'realism_v1000_700k']

    # dir_list = ['realism_v500_vel_cfg_2_5e-1_480k',
    #             'realism_v500_vel_cfg_15e-1_5e-1_480k',
    #             'realism_v500_vel_pos_cfg_2_5e-1_480k',
    #             'realism_v500_vel_pos_cfg_15e-1_5e-1_480k']
    
    dir_list = ['realism_vel_cfg_500k_2',
                # 'realism_vel+pos_cfg_500k_2',
                'realism_vel_cfg_500k_3',]
                # 'realism_vel+pos_cfg_500k_3']

    for subdir in dir_list:
        directory = os.path.join(BASE_DIR, subdir)
        full_sequences = load_samples_from_directory(directory)
        # print(f"[DEBUG] full_sequences.shape: {full_sequences.shape}")

if __name__ == "__main__":
    main()