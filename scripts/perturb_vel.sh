#!/bin/bash

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity forward_run --action_velocity_scale 10

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity forward_roll --action_velocity_scale 10

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity backflip --action_velocity_scale 10

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity left_kick --action_velocity_scale 10

python -m sample.perturb_vel \
--model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000420000.pt \
--autoregressive --guidance_param 7.5 \
--output_dir save/my_samples_4 \
--layers 8 --latent_dim 512 \
--action_velocity right_kick --action_velocity_scale 10




# python -m sample.perturb_vel --model_path save/DiP_amass_batch600_rcxyz_1_velrcxyz_1_ema_250618/model000420000.pt --autoregressive --guidance_param 7.5 --output_dir save/my_samples_4 --layers 8 --latent_dim 512 --action_velocity forward_run --action_velocity_scale 20