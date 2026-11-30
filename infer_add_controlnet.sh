export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# GoPro
torchrun --nproc-per-node 8 --master_port=29510 inference_add_controlnet.py \
    -i /data1/dataset/GoPro/test/input \
    -o results/GoPro \
    --pretrained_model_name_or_path /data/pretrained/stable-diffusion-2-1-base \
    --align_method adain \
    --upscale 2 \
    --ckpt_path pretrained/full_tm_unet.pth \
    --embd_ckpt_path pretrained/full_tm_embed.pth \
    --no_prompt \
    --mixed_precision bf16 \
    --condition_type blur_kernel \
    --test_timesteps 200 \
    --controlnet_path pretrained/controlnet

# HIDE
torchrun --nproc-per-node 8 --master_port=29510 inference_add_controlnet.py \
    -i /data1/dataset/HIDE_test/input \
    -o results/HIDE \
    --pretrained_model_name_or_path /data/pretrained/stable-diffusion-2-1-base \
    --align_method adain \
    --upscale 2 \
    --ckpt_path pretrained/full_tm_unet.pth \
    --embd_ckpt_path pretrained/full_tm_embed.pth \
    --no_prompt \
    --mixed_precision bf16 \
    --condition_type blur_kernel \
    --test_timesteps 200 \
    --controlnet_path pretrained/controlnet

# RealBlur_J
torchrun --nproc-per-node 8 --master_port=29510 inference_add_controlnet.py \
    -i /data1/dataset/RealBlur/test/RealBlur_J/input \
    -o results/RealBlur_J \
    --pretrained_model_name_or_path /data/pretrained/stable-diffusion-2-1-base \
    --align_method adain \
    --upscale 2 \
    --ckpt_path pretrained/full_tm_unet.pth \
    --embd_ckpt_path pretrained/full_tm_embed.pth \
    --no_prompt \
    --mixed_precision bf16 \
    --condition_type blur_kernel \
    --test_timesteps -1 \
    --controlnet_path pretrained/controlnet

# RealBlur_R
torchrun --nproc-per-node 8 --master_port=29510 inference_add_controlnet.py \
    -i /data1/dataset/RealBlur/test/RealBlur_R/input \
    -o results/RealBlur_R \
    --pretrained_model_name_or_path /data/pretrained/stable-diffusion-2-1-base \
    --align_method adain \
    --upscale 2 \
    --ckpt_path pretrained/full_tm_unet.pth \
    --embd_ckpt_path pretrained/full_tm_embed.pth \
    --no_prompt \
    --mixed_precision bf16 \
    --condition_type blur_kernel \
    --test_timesteps -1 \
    --timestep_bias -150 \
    --controlnet_path pretrained/controlnet

# for other datasets (fixed timestep = 200 for stable performance)
torchrun --nproc-per-node 8 --master_port=29510 inference_add_controlnet.py \
    -i path/to/lq \
    -o path/to/out \
    --pretrained_model_name_or_path /data/pretrained/stable-diffusion-2-1-base \
    --align_method adain \
    --upscale 2 \
    --ckpt_path pretrained/full_tm_unet.pth \
    --embd_ckpt_path pretrained/full_tm_embed.pth \
    --no_prompt \
    --mixed_precision bf16 \
    --condition_type blur_kernel \
    --test_timesteps 200 \
    --controlnet_path pretrained/controlnet

# for other datasets (adaptive timestep for radical performance, timestep_bias for manual adjustment)
torchrun --nproc-per-node 8 --master_port=29510 inference_add_controlnet.py \
    -i path/to/lq \
    -o path/to/out \
    --pretrained_model_name_or_path /data/pretrained/stable-diffusion-2-1-base \
    --align_method adain \
    --upscale 2 \
    --ckpt_path pretrained/full_tm_unet.pth \
    --embd_ckpt_path pretrained/full_tm_embed.pth \
    --no_prompt \
    --mixed_precision bf16 \
    --condition_type blur_kernel \
    --test_timesteps -1 \
    --timestep_bias 0 \
    --controlnet_path pretrained/controlnet