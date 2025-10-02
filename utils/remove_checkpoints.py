import os
import re

# Remove specified checkpoint files if they exist
# Read the list of checkpoint files
BASE_DIR = './save'
# For remove previously saved checkpoints
# BASE_DIR = '/scratch2/smsm0307/human_motion/motion-diffusion-model/save'

# Under the BASE_DIR, we have multiple subdirectories
# Do not use non-meaningful variable name
subdirs = [d for d in os.listdir(BASE_DIR) if os.path.isdir(os.path.join(BASE_DIR, d))]

# Print list of subdirectories for debugging
print("Subdirectories found:", subdirs)

# Under each subdirectory, we have multiple checkpoint files
# Remain the biggest index checkpoint file and every 100_000 checkpoint file
# Remove all other checkpoint files in each subdirectory
for subdir in subdirs:
    subdir_path = os.path.join(BASE_DIR, subdir)
    checkpoint_files = [f for f in os.listdir(subdir_path) if f.endswith('.pt')]
    
    # Print list of checkpoint files for debugging
    print(f"Checkpoint files in {subdir}:", checkpoint_files)
    
    # Find the checkpoint file with the biggest index
    max_idx = -1
    max_ckpt_file = None
    idx_ckpt_map = {}
    for ckpt_file in checkpoint_files:
        match = re.findall(r'\d+', ckpt_file)
        if match:
            idx = int(match[0])
            idx_ckpt_map[ckpt_file] = idx
            if idx > max_idx:
                max_idx = idx
                max_ckpt_file = ckpt_file
                
    print(f"Max checkpoint file in {subdir}: {max_ckpt_file} with index {max_idx}")

    # Remove checkpoint files except those divisible by 100_000 and the biggest index file
    for ckpt_file in checkpoint_files:
        idx = idx_ckpt_map.get(ckpt_file)
        if idx is None:
            continue
        if idx % 100000 == 0 or idx == max_idx:
            print(f"Skipped: {ckpt_file}")
            continue
        ckpt_path = os.path.join(subdir_path, ckpt_file)
        print(f"Removing: {ckpt_path}")
        try:
            os.remove(ckpt_path)
            print(f"Removed: {ckpt_path}")
        except Exception as e:
            print(f"Error removing {ckpt_path}: {e}")