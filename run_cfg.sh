#!/bin/bash

# --unconstrained : 있으면 dropout 적용 안 함, 없으면 cond_mode가 inner-guidance로 적용됨
# --dropout_cond : none, vel, vel_pos, vel_pos_acc
# --dropout_num : 0 ~ 2
# -- resume_checkpoint : 이어서 학습할 모델 경로
# v1 모델을 base로 해서, cfg 적용한 모델들

# case 0: no dropout (in run.sh)
    # dropout_cond = 'none'
    # dropout_num = 0

# case 1: vel non-dropout, prefix non-dropout
    # dropout_cond = 'vel'
    # dropout_num = 0

# case 2: vel dropout, prefix non-dropout
    # dropout_cond = 'vel'
    # dropout_num = 1
    # no unconstrained
    # rdps3hyx

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg_2 --output=250912_r1_v1_cfg_vel_dropout.out ./run_cfg.sh
python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel_dropout_250912 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --dropout_cond vel --dropout_num 1 --overwrite --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel_dropout_250912/model000550000.pt --wandb_id rdps3hyx --eval_during_training --eval_interval 50000

# case 3: vel dropout, prefix dropout
    # dropout_cond = 'vel'
    # dropout_num = 2
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg_3 --output=250912_r1_v1_cfg_vel_prefix_dropout.out ./run_cfg.sh
python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel_prefix_dropout_250916 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --dropout_cond vel --dropout_num 2 --overwrite --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel_prefix_dropout_250916/model000250000.pt --wandb_id 9nfiiy2n --eval_during_training --eval_interval 50000

# case 4: vel+pos non-dropout, prefix non-dropout
    # dropout_cond = 'vel_pos'
    # dropout_num = 0

# case 5: vel+pos dropout, prefix non-dropout
    # dropout_cond = 'vel_pos'
    # dropout_num = 1
    # otlw1l9e
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg_5 --output=250912_r1_v1_cfg_vel+pos_dropout.out ./run_cfg.sh
python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel+pos_dropout_250912 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --dropout_cond vel_pos --dropout_num 1 --overwrite --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel+pos_dropout_250912/model000550000.pt --wandb_id otlw1l9e --eval_during_training --eval_interval 50000

# case 6: vel+pos dropout, prefix dropout
    # dropout_cond = 'vel_pos'
    # dropout_num = 2
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg_6 --output=250912_r1_v1_cfg_vel+pos_prefix_dropout.out ./run_cfg.sh
python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel+pos_prefix_dropout_250916 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --dropout_cond vel_pos --dropout_num 2 --overwrite --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel+pos_prefix_dropout_250916/model000250000.pt --wandb_id 03wwt9x5 --eval_during_training --eval_interval 50000





# 250903 vel loss weight을 높여 놓고, conditional masking 추가한 모델
# 1. DiP_amass_batch700_rcxyz_1_velrcxyz_500_250903

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg_0 --output=250904_r1_v500_cond.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_cond_250903 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 500 --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256

# 250904 vel loss weight을 높여 놓고, 새로운 방법으로 vel만 분기해서 dropout 적용한 모델
# 1. DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_dropout_250904
# rt3ooxkz

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg --output=250904_r1_v500_vel_dropout.out ./run.sh 
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_dropout_250904 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 5 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 500 --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_dropout_250904/model000000000.pt --overwrite

# 250904 vel loss weight을 높여 놓고, vel+pos 분기해서 dropout 적용한 모델
# 1. DiP_amass_batch700_rcxyz_1_velrcxyz_500_pos_dropout_250904

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg_pos --output=250904_r1_v500_vel_pos_dropout.out ./run.sh 
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_pos_dropout_250904 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 5 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 500 --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256


# 250906 for test
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg_test --output=250906_r1_v500_vel_dropout_test.out ./run.sh 
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_vel_pos_dropout_test --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 5 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 500 --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256


















# case 2 test

# sbatch --gres=gpu:1 --job-name=cfg_test --output=250912_r1_v1_cfg_vel_dropout_test.out --wrap="python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel_dropout_test --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --dropout_cond vel --dropout_num 1 --overwrite"