# from utils.plot_3d_motion import plot_3d_motion_smplx
# from sample.perturb_vel_sample import main as perturb_vel
from sample.generate_test import main as generate_test
from utils.parser_util import generate_args, train_args
from utils.fixseed import fixseed
import os, sys
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--dir",
    type=str
)
# args = parser.parse_args()
args, remaining_args = parser.parse_known_args()
OUTPUT_DIR = args.dir

orig_argv = sys.argv
try:
    sys.argv = [orig_argv[0]] + remaining_args
    gen_args = generate_args()
finally:
    sys.argv = orig_argv
print(f"[DEBUG] orig_argv : {orig_argv}")


# MODEL_FILE_NAME = f'HumanEva_realism_samples_{i}'
gen_args.autoregressive = True
# gen_args.output_dir = os.path.join(OUTPUT_DIR, MODEL_FILE_NAME)
gen_args.output_dir = OUTPUT_DIR
gen_args.num_samples = 1
gen_args.motion_length = 8 # sampling 8 seconds of motion = 240 frames
gen_args.guidance_param = 5
gen_args.unconstrained = False
# gen_args.using_acceleration = True
# for indep_acc
# gen_args.using_acceleration_condition = True
gen_args.input_text = gen_args.text_prompt = gen_args.action_file = gen_args.action_name = gen_args.dynamic_text_path = ''
if gen_args.multi_target_cond:
    gen_args.sampling_mode = 'goal'
    gen_args.target_joint_source = 'data'
print(f'[DEBUG] gen_args: {gen_args}') 

gen_args.action_velocity_scale = 1
all_sample_save_path = generate_test(gen_args)

# sbatch --gres=gpu:1 -q big_qos --job-name=cfg_test --output=test_cfg.out --wrap="python sampling_cfg.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_dropout_250904/model000250000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/cfg/realism_v500"