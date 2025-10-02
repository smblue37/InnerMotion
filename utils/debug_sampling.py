# from utils.plot_3d_motion import plot_3d_motion_smplx
from sample.perturb_vel_sample import main as perturb_vel
from utils.parser_util import generate_args
from utils.fixseed import fixseed
import os

gen_args = generate_args()
fixseed(gen_args.seed)

# save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_250725/model000640000.pt
MODEL_DIR = '/scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_250725'
OUTPUT_DIR = '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/debug_sampling'
# MODEL_FILE_NAME = 'model000800000.pt'
MODEL_FILE_NAME = '250731_data_initial_state_with_perturb_scale_1_backflip2'
gen_args.autoregressive = True
# gen_args.model_path = os.path.join(MODEL_DIR, MODEL_FILE_NAME)
gen_args.output_dir = os.path.join(OUTPUT_DIR, f'{MODEL_FILE_NAME}_samples')
gen_args.num_samples = 5
# gen_args.autoregressive_include_prefix = True
gen_args.motion_length = 6  # sampling 0.5 seconds of motion
gen_args.input_text = gen_args.text_prompt = gen_args.action_file = gen_args.action_name = gen_args.dynamic_text_path = ''
if gen_args.multi_target_cond:
    gen_args.sampling_mode = 'goal'
    gen_args.target_joint_source = 'data'
print(f'[DEBUG] gen_args: {gen_args}') 

gen_args.action_velocity_scale = 1
all_sample_save_path = perturb_vel(gen_args)