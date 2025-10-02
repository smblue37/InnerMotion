#!/bin/bash

# -------------------------------
# (1)
# Model Name : R1 V1 (DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805)
# Run ID : a28pl4up
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v1 --output=250813_r1_v1.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 1 --lambda_vel_rcxyz 1 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_guidance_param 1 --gen_num_samples 5 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000460000.pt \
    --overwrite --unconstrained
# -------------------------------

# -------------------------------
# (2)
# Model Name : R5 V5 (DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805)
# Run ID : 00inmbm0
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r5v5 --output=250813_r5_v5.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 0.5 --lambda_vel_rcxyz 0.5 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000460000.pt \
    --overwrite --unconstrained
# -------------------------------

# -------------------------------
# (3)
# Model Name : R1 V5 (DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805) 
# Run ID : b6smzuy3
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v5 --output=250813_r1_v5.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 1 --lambda_vel_rcxyz 0.5 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000460000.pt --overwrite --unconstrained 
# -------------------------------

# -------------------------------
# (4)
# Model Name : R5 V1 (DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805)
# Run ID : gv2b3r3d
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r5v1 --output=250813_r5_v1.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 0.5 --lambda_vel_rcxyz 1 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000450000.pt \
    --overwrite --unconstrained 
# -------------------------------

# -------------------------------
# (5)
# Model Name : R1 V1 acc (DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807)
# Run ID : js4i8koj
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v1a --output=250813_r1_v1_acc.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 1 --lambda_vel_rcxyz 1 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000210000.pt \
    --overwrite --unconstrained --using_acceleration
# -------------------------------

# -------------------------------
# (6)
# Model Name : R1 V1 indep acc (DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807)
# Run ID : 7ar0aejf
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v1ia --output=250813_r1_v1_indep_acc.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 1 --lambda_vel_rcxyz 1 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000170000.pt \
    --overwrite --unconstrained \
    --using_acceleration --using_acceleration_condition True \
# -------------------------------

# -------------------------------
# (7)
# Model Name : R1 V10 (DiP_amass_batch700_rcxyz_1_velrcxyz_10_250908)
# Run ID : 9tul8dex
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v10 --output=250917_r1_v10.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_1_velrcxyz_10_250908

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 1 --lambda_vel_rcxyz 10 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000590000.pt \
    --overwrite --unconstrained \
    --wandb_id 9tul8dex
# -------------------------------

# -------------------------------
# (8)
# Model Name : R1 V20 (DiP_amass_batch700_rcxyz_1_velrcxyz_20_250908)
# Run ID : k1ok4lu5
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v20 --output=250917_r1_v20.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_1_velrcxyz_20_250908

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 1 --lambda_vel_rcxyz 20 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000470000.pt \
    --overwrite --unconstrained \
    --wandb_id k1ok4lu5
# -------------------------------

# -------------------------------
# (9)
# Model Name : R1 V40 (DiP_amass_batch700_rcxyz_1_velrcxyz_40_250908)
# Run ID : ai3bkdql
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v40 --output=250917_r1_v40.out ./run.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_1_velrcxyz_40_250908

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 --layers 10 --latent_dim 256 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 1 --lambda_vel_rcxyz 40 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000470000.pt \
    --overwrite --unconstrained \
    --wandb_id ai3bkdql
# -------------------------------

# below are for cfg with dropout (base model is v1 model)
# --unconstrained : 있으면 dropout 적용 안 함, 없으면 cond_mode가 inner-guidance로 적용됨
# --dropout_cond : none, vel, vel_pos, vel_pos_acc
# --dropout_num : 0 ~ 2
# -- resume_checkpoint : 이어서 학습할 모델 경로

# -------------------------------
# (10)
# Model Name : Vel drop, Prefix non-drop (DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel_dropout_250912)
# Run ID : rdps3hyx
# Specifics : 
    # dropout_cond = 'vel'
    # dropout_num = 1
    # no unconstrained
# Command : sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=cfg_2 --output=250912_r1_v1_cfg_vel_dropout.out ./run_cfg.sh

SAVE_DIR=save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_cfg_vel_dropout_250912

python -m train.train_mdm \
    --dataset amass --arch trans_enc --diffusion_steps 50 \
    --context_len 1 --pred_len 15 \
    --mask_frames --use_ema --cond_mask_prob 0 \
    --lambda_rcxyz 1 --lambda_vel_rcxyz 1 \
    --train_platform_type WandBPlatform --batch_size 700 \
    --log_interval 200 --save_interval 10000 --num_steps 840000 \
    --gen_during_training --gen_num_repetitions 1 \
    --gen_num_samples 5 --gen_guidance_param 1 \
    --layers 10 --latent_dim 256 \
    --dropout_cond vel --dropout_num 1 \
    --save_dir $SAVE_DIR --resume_checkpoint $SAVE_DIR/model000550000.pt --overwrite \
    --wandb_id rdps3hyx \
    --eval_during_training --eval_interval 50000
# -------------------------------

# -------------------------------
# (11)
