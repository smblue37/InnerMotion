# from utils.plot_3d_motion import plot_3d_motion_smplx
# from sample.perturb_vel_sample import main as perturb_vel
from sample.generate_batch import main as generate_batch
from utils.parser_util import generate_args, train_args
from utils.fixseed import fixseed
import os, sys
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--dir",
    type=str
)
parser.add_argument(
    "--test_dataset",
    type=str
)
# args = parser.parse_args()
args, remaining_args = parser.parse_known_args()
OUTPUT_DIR = args.dir
DATASET_NAME = args.test_dataset

orig_argv = sys.argv
try:
    sys.argv = [orig_argv[0]] + remaining_args
    gen_args = generate_args()
finally:
    sys.argv = orig_argv
print(f"[DEBUG] orig_argv : {orig_argv}")

gen_args.autoregressive = True
gen_args.output_dir = OUTPUT_DIR
gen_args.num_samples = 20
gen_args.motion_length = 8 # sampling 8 seconds of motion = 240 frames

# gen_args.using_acceleration = True

# for indep_acc
# gen_args.using_acceleration_condition = True

gen_args.input_text = gen_args.text_prompt = gen_args.action_file = gen_args.action_name = gen_args.dynamic_text_path = ''
if gen_args.multi_target_cond:
    gen_args.sampling_mode = 'goal'
    gen_args.target_joint_source = 'data'
    
print(f'[DEBUG] gen_args: {gen_args}') 

gen_args.action_velocity_scale = 1

# gen_args.dropout_cond = 'none'
# gen_args.dropout_num = 0
gen_args.dropout_cond = 'vel'
gen_args.dropout_num = 1

gen_args.test_dataset = DATASET_NAME

# for cfg
gen_args.guidance_param = 5
gen_args.unconstrained = False

all_sample_save_path = generate_batch(gen_args)