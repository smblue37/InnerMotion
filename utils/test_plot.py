from utils.plot_3d_motion import plot_3d_motion_smplx


with open('/scratch2/smsm0307/datasets/AMASS_30fps/SMPLX-G/ACCAD/Female1General_c3d/A1_-_Stand_stageii.npz', 'rb') as f:
    data = np.load(f)
    print(data.files)
    poses = data['poses']