#!/bin/bash

action="forward_roll"
action_scale=1

# python -m sample.perturb_vel \
# --model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000420000.pt \
# --autoregressive --guidance_param 7.5 \
# --output_dir save/my_samples_4 \
# --layers 8 --latent_dim 512 \
# --action_velocity $action --action_velocity_scale $action_scale

# python -m sample.perturb_vel \
# --model_path save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ema_250619/model000420000.pt \
# --autoregressive --guidance_param 7.5 \
# --output_dir save/my_samples_4 \
# --layers 8 --latent_dim 512 \
# --action_velocity $action --action_velocity_scale $action_scale

# python -m sample.perturb_vel \
# --model_path save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ema_250619/model000420000.pt \
# --autoregressive --guidance_param 7.5 \
# --output_dir save/my_samples_4 \
# --layers 8 --latent_dim 512 \
# --action_velocity $action --action_velocity_scale $action_scale

# python -m sample.perturb_vel \
# --model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ema_250619/model000420000.pt \
# --autoregressive --guidance_param 7.5 \
# --output_dir save/my_samples_4 \
# --layers 8 --latent_dim 512 \
# --action_velocity $action --action_velocity_scale $action_scale

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ld256_silu/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity $action --action_velocity_scale $action_scale

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ld256_silu/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity $action --action_velocity_scale $action_scale

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ld256_silu/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity $action --action_velocity_scale $action_scale

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ld256_silu/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity $action --action_velocity_scale $action_scale


# 11ema
# /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000420000.pt

# 55ema
# /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ema_250619/model000420000.pt

# 51ema
# /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ema_250619/model000420000.pt

# 15ema
# /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ema_250619/model000420000.pt

# 11silu
# /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ld256_silu/model000420000.pt

# 55silu
# /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_5e-1_ld256_silu/model000420000.pt

# 51silu
# /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_5e-1_velrcxyz_1_ld256_silu/model000420000.pt

# 15silu
# /scratch2/smsm0307/human_motion/motion-diffusion-model/save/DiP_amass_batch600_rcxyz_1_velrcxyz_5e-1_ld256_silu/model000420000.pt