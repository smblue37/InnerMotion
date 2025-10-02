from eval.eval_foot_skating_from_npy import *
from evaluation_metrics import load_samples_from_directory

# TODO
# 1. generate samples from SFU and HumanEva datasets for realism evaluation
# 2. calculate foot skating error

def evaluate_foot_skating(full_sequences_path):

    # TODO : 아래 코드를 이 메소드에 맞게 수정
    FRAME = 240
    joint_list = np.load(full_sequences_path, allow_pickle=True)
    joint_list = joint_list[:,:FRAME]
    print(f"Joint list shape: {joint_list.shape}")
    new_joint_list = joint_list[:, :, :, [0, 2, 1]]  # [B, T, 22, 3]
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

    skating_ratio = np.array(skating_ratio_list).mean()
    foot_skating = np.array(foot_skating_list).mean()
    floor_projection = np.array(floor_projection_list).mean()

    metrics["skating_ratio"] = float(skating_ratio)
    metrics["foot_skating"] = float(foot_skating)
    metrics["floor_projection"] = float(floor_projection)

    print(f"Skating Ratio: {skating_ratio:.4f}")
    print(f"Foot Skating: {foot_skating:.4f}")
    print(f"Floor Projection: {floor_projection:.4f}")

    save_dir = os.path.dirname(full_sequences_path)
    with open(os.path.join(save_dir, "skating_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    return metrics

def evaluate_nrdf(full_sequences_path):
    # TODO: Implement NRDF evaluation
    pass

def evaluation(sample_dir, log_file):
    # calculate metrics
    # this method is for gathering metrics
    # skating ratio, foot skating, floor projection, NRDF
    # eval_wrapper: EvaluatorMDMWrapper
    full_sequences = load_samples_from_directory(sample_dir)
    print(f"[DEBUG] Loaded full sequences shape: {full_sequences.shape}")
    full_sequences_path = os.path.join(sample_dir, 'full_sequences.npy')
    foot_skating_metrics = evaluate_foot_skating(full_sequences_path)
    # evaluate_nrdf(full_sequences_path)

    return foot_skating_metrics