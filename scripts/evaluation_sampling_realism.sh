#!/bin/bash

# '/scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_r1v1_500k'

# model list
# (1) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805/model000840000.pt
# (2) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805/model000840000.pt
# (3) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805/model000840000.pt
# (4) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805/model000580000.pt
# (5) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807/model000680000.pt
# (6) /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807/model000640000.pt

# r1v1
# sbatch --gres=gpu:1 -q big_qos --job-name=r1v1 --output=render_r1v1_250901.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_r1v1_500k"

# r5v5
# sbatch --gres=gpu:1 -q big_qos --job-name=r5v5 --output=render_r5v5_250901.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_r5v5_500k"

# r1v5
# sbatch --gres=gpu:1 -q big_qos --job-name=r1v5 --output=render_r1v5_250901.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_r1v5_500k"

# r5v1
# sbatch --gres=gpu:1 -q big_qos --job-name=r5v1 --output=render_r5v1_250901.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_r5v1_500k"

# acc
# sbatch --gres=gpu:1 -q big_qos --job-name=acc --output=render_acc_250901.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_acc_500k --using_acceleration"

# indep_acc
# sbatch --gres=gpu:1 -q big_qos --job-name=indep_acc --output=render_indep_acc_250901.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_indep_acc_500k --using_acceleration --using_acceleration_condition True"

# v100
# sbatch --gres=gpu:1 -q big_qos --job-name=v100 --output=render_v100_250908_700k.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_100_250901/model000700000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_v100_700k"

# v500
# sbatch --gres=gpu:1 -q big_qos --job-name=v500 --output=render_v500_250908.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_250901/model000700000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_v500_700k"

# v1000
# sbatch --gres=gpu:1 -q big_qos --job-name=v1000 --output=render_v1000_250908.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1000_250901/model000700000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_v1000_700k"


# v100 cfg
# -- 모델 학습 해야 함 --

# v500 cfg
sbatch --gres=gpu:1 -q big_qos --job-name=v500_cfg --output=render_v500_250908_vel_cfg_15e-1_5e-1_sfu.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_dropout_250904/model000480000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/cfg/realism_v500_vel_cfg_15e-1_5e-1_480k"

# v1000 cfg
# -- 모델 학습 해야 함 --

# v500 cfg (vel + pos)
# sbatch --gres=gpu:1 -q big_qos --job-name=v500_cfg_vp --output=render_v500_250908_vel_pos_cfg_2_5e-1_sfu.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_pos_dropout_250904/model000480000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/cfg/realism_v500_vel_pos_cfg_2_5e-1_480k"



# v10
sbatch --gres=gpu:1 -q big_qos --job-name=v10_ren --output=render_v10_500k_humaneva.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_10_250908/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_v10_500k"

# v20
sbatch --gres=gpu:1 -q big_qos --job-name=v20_ren --output=render_v20_500k_sfu.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_20_250908/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_v20_500k"

# v40
sbatch --gres=gpu:1 --job-name=v40_ren --output=render_v40_500k_sfu.out --wrap="python evaluation_sampling_realism.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_40_250908/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_v40_500k"

# vel drop

# vel+pos drop

# python evaluation_sampling_batch.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_10_250908/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/batch_test --test_dataset HumanEva

sbatch --gres=gpu:1 --job-name=vel_2 --output=render_vel_cfg_500k_2_humaneva.out --wrap="python evaluation_sampling_batch.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel_dropout_250912/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_vel_cfg_500k_2 --test_dataset HumanEva --eval_boolean True"

sbatch --gres=gpu:1 --job-name=vp_cfg_ren --output=render_vel+pos_cfg_500k_15e-1_5e-1_sfu.out --wrap="python evaluation_sampling_batch.py --model_path /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel+pos_dropout_250912/model000500000.pt --dir /scratch2/smsm0307/human_motion/motion-diffusion-model/output/evaluation/fixed_random_test/realism_vel+pos_cfg_500k_15e-1_5e-1 --test_dataset SFU"