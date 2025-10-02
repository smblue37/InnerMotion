#!/bin/bash

# '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_r1v1_500k'

# model list
# (1) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805/model000840000.pt
# (2) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805/model000840000.pt
# (3) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805/model000840000.pt
# (4) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805/model000580000.pt
# (5) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807/model000680000.pt
# (6) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807/model000640000.pt

sbatch --gres=gpu:1 -q big_qos --job-name=r1v1 --output=render_r1v1_250903.out --wrap="python evaluation_sampling.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/responsiveness_r1v1_500k"

sbatch --gres=gpu:1 -q big_qos --job-name=r5v5 --output=render_r5v5_250903.out --wrap="python evaluation_sampling.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/responsiveness_r5v5_500k"

sbatch --gres=gpu:1 -q big_qos --job-name=r1v5 --output=render_r1v5_250903.out --wrap="python evaluation_sampling.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/responsiveness_r1v5_500k"

sbatch --gres=gpu:1 -q big_qos --job-name=r5v1 --output=render_r5v1_250903.out --wrap="python evaluation_sampling.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/responsiveness_r5v1_500k"

sbatch --gres=gpu:1 -q big_qos --job-name=acc --output=render_acc_250903.out --wrap="python evaluation_sampling.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/responsiveness_acc_500k --using_acceleration"

sbatch --gres=gpu:1 -q big_qos --job-name=indep_acc --output=render_indep_acc_250903.out --wrap="python evaluation_sampling.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/responsiveness_indep_acc_500k --using_acceleration --using_acceleration_condition True"





sbatch --gres=gpu:1 -q big_qos --job-name=cfg_test --output=render_cfg_250908_responsiveness.out --wrap="python evaluation_sampling.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_dropout_250904/model000480000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/cfg/responsiveness_v500_480k"