#!/bin/bash


# 8391 seqs

####################################################################
####################################################################

# 1. DiP_amass_batch600_diff50_rcxyz_1_velrcxyz_1
# run id = r4q4uhs8

# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:1 --job-name=r1v1 --output=250614_d50_r1_v1.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_diff50_rcxyz_1_velrcxyz_1 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 100 --save_interval 5000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --resume_checkpoint save/DiP_amass_batch600_diff50_rcxyz_1_velrcxyz_1/model000035000.pt --overwrite

# adaju9xi

# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:1 --job-name=11ema --output=250617_r1_v1_ema_2.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --overwrite --resume_checkpoint save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema/model000020000.pt

####################################################################
####################################################################

# 2. DiP_amass_batch600_diff50_rcxyz_5e-1_velrcxyz_5e-1
# run id = 61wkn8cm

# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:1 --job-name=r5v5 --output=250614_d50_r5_v5.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_diff50_rcxyz_5e-1_velrcxyz_5e-1 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 100 --save_interval 5000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --resume_checkpoint save/DiP_amass_batch600_diff50_rcxyz_5e-1_velrcxyz_5e-1/model000030000.pt --overwrite

# run id = 432mcijz

# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:1 --job-name=55ema --output=250617_r5_v5_ema.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ema --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --overwrite --resume_checkpoint save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ema/model000010000.pt

####################################################################
####################################################################

# 3. DiP_amass_batch600_diff50_rcxyz_5e-1_velrcxyz_1
# run id = y1qfq779

# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:1 --job-name=r5v1 --output=250614_d50_r5_v1.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_diff50_rcxyz_5e-1_velrcxyz_1 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 100 --save_interval 5000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --resume_checkpoint save/DiP_amass_batch600_diff50_rcxyz_5e-1_velrcxyz_1/model000030000.pt --overwrite

# run id = 5vwllri3

# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:1 --job-name=51ema --output=250617_r5_v1_ema.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ema --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1

####################################################################
####################################################################

# 4. DiP_amass_batch600_diff50_rcxyz_1_velrcxyz_5e-1
# run id = j8vhijm0

# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:1 --job-name=r1v5 --output=250611_d50_r1_v5.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_diff50_rcxyz_1_velrcxyz_5e-1 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 100 --save_interval 5000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --resume_checkpoint save/DiP_amass_batch600_diff50_rcxyz_1_velrcxyz_5e-1/model000015000.pt --overwrite

# run id = 8yuxaz3z

# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:1 --job-name=15ema --output=250617_r1_v5_ema.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ema --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1

# python -m train.train_mdm --save_dir save/DiP_amass_test_2 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1  --unconstrained --overwrite --batch_size 1 --log_interval 5 --save_interval 10 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --layers 10 --latent_dim 256



####################################################################
####################################################################
####################################################################
####################################################################

# 10 transformer blocks --layers 10
# dropout ratio 0.1 ( 걍 냅두면 됨 )
# 256 latent dimension --latent_dim 256
# 8 head 
# feed-forward layer 2048 dimension
# SiLU activation function ( 코드 내부에서 내가 설정 )


# thrf8ncp
# 1. DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=11ema --output=250618_r1_v1_ema.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --resume_checkpoint save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000260000.pt --overwrite --latent_dim 512 --layers 8

# xgqpscxs

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=11silu --output=250707_r1_v1_silu.out ./run.sh
# --layers 10 --latent_dim 256
# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ld256_silu --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 1000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ld256_silu/model000643000.pt --overwrite

####################################################################
####################################################################

# 8pahwf8r

# 2. DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ema_250619
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=55ema --output=250619_r5_v5_ema.out ./run.sh
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=55ema --output=250623_r5_v5_ema.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ema_250619 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 0.5 --lambda_vel_rcxyz 0.5 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --resume_checkpoint save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ema_250619/model000320000.pt --overwrite --latent_dim 512 --layers 8

# 84gpsi62

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=55silu --output=250707_r5_v5_silu.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ld256_silu --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 0.5 --lambda_vel_rcxyz 0.5 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ld256_silu/model000640000.pt --overwrite

####################################################################
####################################################################

# q4w3vwbu

# 3. DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ema_250619
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=51ema --output=250618_r5_v1_ema.out ./run.sh
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=51ema --output=250623_r5_v1_ema.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ema_250619 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 0.5 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --resume_checkpoint save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ema_250619/model000330000.pt --overwrite --latent_dim 512 --layers 8


# r6lb8ozv
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=51silu --output=250707_r5_v1_silu.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ld256_silu --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 0.5 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ld256_silu/model000640000.pt --overwrite


####################################################################
####################################################################

# n6pr3k3i

# 4. DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ema_250619
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=15ema --output=250618_r1_v5_ema.out ./run.sh
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=15ema --output=250623_r1_v5_ema.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ema_250619 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 0.5 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 420000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --resume_checkpoint save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ema_250619/model000320000.pt --overwrite --latent_dim 512 --layers 8


# 5pfsw9df

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=15silu --output=250707_r1_v5_silu.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ld256_silu --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 0.5 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ld256_silu/model000640000.pt --overwrite


################################
# acceleration
# uo1h5vny
# 원래 480000step이 끝

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=11acc --output=250707_r1_v1_acc.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch550_rcxyz_1_velrcxyz_1_acc --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1  --unconstrained --train_platform_type WandBPlatform --overwrite --batch_size 550 --log_interval 200 --save_interval 10000 --num_steps 960000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --layers 10 --latent_dim 256 --using_acceleration --resume_checkpoint save/DiP_amass_batch550_rcxyz_1_velrcxyz_1_acc/model000500000.pt


########################################
# in-context conditioning with acceleration

# 60j5pv5t

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=11ic --output=250707_r1_v1_incontext_acc.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_incontext_acc --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1  --unconstrained --train_platform_type WandBPlatform --overwrite --batch_size 550 --log_interval 200 --save_interval 10000 --num_steps 960000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --using_acceleration_condition True --resume_checkpoint save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_incontext_acc/model000360000.pt


#########################################################################
#########################################################################
## 250725 version (bodymodel 통일, rot2xyz 변경, pytorch3d 적용)

# 1. DiP_amass_batch600_rcxyz_1_velrcxyz_1_250725 (지금 결과 뽑은건 이거임 !!)
# 302r6105

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v1 --output=250728_r1_v1_2.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_250725 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_250725/model000640000.pt --overwrite

# sampler 방법 바꾼 버전임
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v1_do --output=250728_r1_v1_decanon_once.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_decanon_once --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 600 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256

#########################################################################
#########################################################################

# 원래 480000step이 끝
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=11acc --output=250801_r1_v1_acc.out ./run.sh

# python -m train.train_mdm --save_dir save/DiP_amass_batch550_rcxyz_1_velrcxyz_1_acc_250801 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1  --unconstrained --train_platform_type WandBPlatform --batch_size 550 --log_interval 200 --save_interval 10000 --num_steps 960000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 1 --layers 10 --latent_dim 256 --using_acceleration


#########################################################################
#########################################################################

# GT beta, new mean / std 적용한 버전 (loss weight을 조정해서 4가지 돌려둘 것)

# 1. r1 v1 
# DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805 (a28pl4up)

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v1 --output=250813_r1_v1.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_250805/model000460000.pt --overwrite

# DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807 (js4i8koj)
# in-context conditioning with acceleration
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v1a --output=250813_r1_v1_acc.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --using_acceleration --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_acc_250807/model000210000.pt --overwrite

# DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807 (7ar0aejf)
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v1ia --output=250813_r1_v1_indep_acc.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --using_acceleration --using_acceleration_condition True --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_1_indep_acc_250807/model000170000.pt --overwrite

# 2. r5 v5
# DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805 (00inmbm0)

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r5v5 --output=250813_r5_v5.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 0.5 --lambda_vel_rcxyz 0.5 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_5_velrcxyz_5_250805/model000460000.pt --overwrite

# 3. r1 v5
# DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805 (b6smzuy3)

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r1v5 --output=250813_r1_v5.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 0.5 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_5_250805/model000460000.pt --overwrite

# 4. r5 v1
# DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805 (gv2b3r3d)

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=r5v1 --output=250813_r5_v1.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 0.5 --lambda_vel_rcxyz 1 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_5_velrcxyz_1_250805/model000450000.pt --overwrite


#################################################################
#################################################################
# 250901 vel loss weight을 높인 버전 (100, 500, 1000)
# 1. DiP_amass_batch700_rcxyz_1_velrcxyz_100_250901
# 3r8unvdh

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v100 --output=250904_r1_v100.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_100_250901 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 100 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_100_250901/model000490000.pt --overwrite

# 2. DiP_amass_batch700_rcxyz_1_velrcxyz_500_250901

# 6v067fak
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v500 --output=250904_r1_v500.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_250901 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 500 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_500_250901/model000240000.pt --overwrite

# 3. DiP_amass_batch700_rcxyz_1_velrcxyz_1000_250901

# duugity3
# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v1000 --output=250904_r1_v1000.out ./run.sh
# python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_1000_250901 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1000 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_1000_250901/model000240000.pt --overwrite


# 4. DiP_amass_batch700_rcxyz_1_velrcxyz_10_250908

# 9tul8dex

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v10 --output=250917_r1_v10.out ./run.sh
python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_10_250908 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 10 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_10_250908/model000590000.pt --overwrite --wandb_id 9tul8dex

# 5. DiP_amass_batch700_rcxyz_1_velrcxyz_20_250908

# k1ok4lu5

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v20 --output=250917_r1_v20.out ./run.sh
python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_20_250908 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 20 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_20_250908/model000470000.pt --overwrite --wandb_id k1ok4lu5

# 6. DiP_amass_batch700_rcxyz_1_velrcxyz_40_250908

# ai3bkdql

# sbatch -p suma_rtx4090 --gres=gpu:1 --job-name=v40 --output=250917_r1_v40.out ./run.sh
python -m train.train_mdm --save_dir save/DiP_amass_batch700_rcxyz_1_velrcxyz_40_250908 --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 40 --unconstrained --train_platform_type WandBPlatform --batch_size 700 --log_interval 200 --save_interval 10000 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch700_rcxyz_1_velrcxyz_40_250908/model000470000.pt --overwrite --wandb_id ai3bkdql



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




# test
# python -m train.train_mdm --save_dir save/250715_test --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 0.5 --unconstrained --batch_size 600 --log_interval 10 --save_interval 10 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --resume_checkpoint save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ld256_silu/model000640000.pt --overwrite

# 250806 acc 333 test
# python -m train.train_mdm --save_dir save/DiP_250806_test --dataset amass --arch trans_enc --diffusion_steps 50 --context_len 1 --pred_len 15 --mask_frames --use_ema --gen_guidance_param 1 --cond_mask_prob 0 --lambda_rcxyz 1 --lambda_vel_rcxyz 1 --unconstrained --batch_size 100 --log_interval 10 --save_interval 10 --num_steps 840000 --gen_during_training --gen_num_repetitions 1 --gen_num_samples 5 --layers 10 --latent_dim 256 --using_acceleration --using_acceleration_condition True