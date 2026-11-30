import os
import sys
sys.path.append(os.getcwd())
import glob
import argparse
import torch
from torchvision import transforms
import torchvision.transforms.functional as FU
import numpy as np
from PIL import Image, ImageOps
import random
from safetensors.torch import load_file

from utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix

import os, sys, math, time, random, datetime, functools
import torch.distributed as dist
import torch.multiprocessing as mp


tensor_transforms = transforms.Compose([
                transforms.ToTensor(),
            ])

ram_transforms = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPTextModel
from diffusers import DDIMScheduler, AutoencoderKL, UNet2DConditionModel, StableDiffusionPipeline

from utils.vaehook import VAEHook, perfcount
from utils.others import get_x0_from_noise
import torch.nn as nn


from models.my_controlnet import ControlNetModel as MyControlNetModel
from basicsr.utils.options import parse_kernel
from basicsr.models.archs import define_network

from utils.common import instantiate_from_config
from torch.nn.parallel import DataParallel, DistributedDataParallel
from copy import deepcopy


############################
def get_bare_model(net):
    """Get bare model, especially under wrapping with
    DistributedDataParallel or DataParallel.
    """
    if isinstance(net, (DataParallel, DistributedDataParallel)):
        net = net.module
    return net

def _print_different_keys_loading(crt_net, load_net, strict=True):
    """Print keys with differnet name or different size when loading models.

    1. Print keys with differnet names.
    2. If strict=False, print the same key but with different tensor size.
        It also ignore these keys with different sizes (not load).

    Args:
        crt_net (torch model): Current network.
        load_net (dict): Loaded network.
        strict (bool): Whether strictly loaded. Default: True.
    """
    crt_net = get_bare_model(crt_net)
    crt_net = crt_net.state_dict()
    crt_net_keys = set(crt_net.keys())
    load_net_keys = set(load_net.keys())

    # check the size for the same keys
    if not strict:
        common_keys = crt_net_keys & load_net_keys
        for k in common_keys:
            if crt_net[k].size() != load_net[k].size():
                load_net[k + '.ignore'] = load_net.pop(k)

def load_network(net, load_path, strict=True, param_key='params'):   # previous model is: None; this model is: 'params'
    """Load network.

    Args:
        load_path (str): The path of networks to be loaded.
        net (nn.Module): Network.
        strict (bool): Whether strictly loaded.
        param_key (str): The parameter key of loaded network. If set to
            None, use the root 'path'.
            Default: 'params'.
    """
    net = get_bare_model(net)
    load_net = torch.load(
        load_path, map_location=lambda storage, loc: storage)
    if param_key is not None:
        load_net = load_net[param_key]
    print(' load net keys', load_net.keys)
    # remove unnecessary 'module.'
    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)
    _print_different_keys_loading(net, load_net, strict)
    net.load_state_dict(load_net, strict=strict)

def zero_module(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module

class kernel_net(nn.Module):
    def __init__(self, opt):
        super(kernel_net, self).__init__()
        self.net_g = define_network(deepcopy(opt['network_g']))
        load_path = opt['path'].get('pretrain_network_g', None)
        assert load_path is not None
        load_network(self.net_g, load_path,
                     opt['path'].get('strict_load_g', True))
        self.degradation_model = None
        
        self.conv_out = nn.Conv2d(361, 361, kernel_size=8, stride=8, padding=0, bias=False)

    def forward(self, x, gt=None):
        # print(f"x_size:{x.shape}") # [4,3,512,512]
        B, C, H, W = x.shape
        kernel = self.net_g(x)
        # print(f"kernel_size:{kernel.shape}") # [4,19*19,512,512]
        reblurred = None
        if gt is not None:
            reblurred = self.degradation_model(gt, kernel.flatten(2).permute(0, 2, 1)) # [4,3,512,512]
        out = self.conv_out(kernel) # [4,361,64,64]
        return out, reblurred
    
############################

class VAECondEmbedding(nn.Module):
    def __init__(self, in_ch=4, out_ch=320):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)
    def forward(self, x):
        return self.proj(x)
    
class ZeroEmbedding(nn.Module):
    """将输入的文本嵌入映射为零向量，作为条件输入"""
    def __init__(self, out_ch=320):
        super().__init__()
        self.out_ch = out_ch

    def forward(self, x):
        B, C, H, W = x.shape
        return torch.zeros((B, self.out_ch, H, W), device=x.device, dtype=x.dtype)
    

class OSEDiff_test(torch.nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.device =  torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="text_encoder")
        self.noise_scheduler = DDIMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
        self.alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(self.device)
        
        self.vae = AutoencoderKL.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="unet")

        # vae tile
        self._init_tiled_vae(encoder_tile_size=args.vae_encoder_tiled_size, decoder_tile_size=args.vae_decoder_tiled_size)
        
        if args.condition_type == 'zero':
            raise NotImplementedError("Zero condition type is not implemented.")
        elif args.condition_type == "blur_kernel":
            self.controlnet = MyControlNetModel.from_unet(self.unet, load_weights_from_unet=False)
            opt = parse_kernel(args.kernel_opt,is_train=False)
            self.controlnet.controlnet_cond_embedding = kernel_net(opt)
            print(f"[Controlnet Embedding] Using kernel_net for controlnet_cond_embedding with config: {opt}")
        else:
            raise NotImplementedError(f"Condition type {args.condition_type} is not implemented.")

        self.weight_dtype = torch.float32
        if args.mixed_precision == "fp16":
            self.weight_dtype = torch.float16
        elif args.mixed_precision == "bf16":
            self.weight_dtype = torch.bfloat16

        self.load_ckpt(args.ckpt_path, args.controlnet_path)
        # self.load_ckpt_full(args.ckpt_path)

        self.controlnet.to("cuda").to(dtype=self.weight_dtype).eval()
        self.unet.to(dtype=self.weight_dtype).to(self.device)
        self.vae.to(dtype=self.weight_dtype).to(self.device)
        self.text_encoder.to("cuda", dtype=self.weight_dtype)
        
        self.timesteps = args.test_timesteps
        self.fixed_timestep_flag = args.test_timesteps > 0
        self.controlnet.fixed_timestep_flag = self.fixed_timestep_flag
        self.controlnet.timestep_bias = args.timestep_bias
        self.noise_scheduler.alphas_cumprod = self.noise_scheduler.alphas_cumprod.cuda()

    # 只是挂上lora适配器,不会把低秩更新到原始权重中
    def load_ckpt(self, ckpt_path, controlnet_path=None):
        # load unet
        self.unet.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
        
        # load controlnet
        if controlnet_path is not None:
            state_path = os.path.join(controlnet_path, "diffusion_pytorch_model.safetensors")
            sd = load_file(state_path)
            missing, unexpected = self.controlnet.load_state_dict(sd, strict=False)
            print(f"[ControlNet] missing={len(missing)}, unexpected={len(unexpected)}") # 0 0

    def encode_prompt(self, prompt_batch):
        prompt_embeds_list = []
        with torch.no_grad():
            for caption in prompt_batch:
                text_input_ids = self.tokenizer(
                    caption, max_length=self.tokenizer.model_max_length,
                    padding="max_length", truncation=True, return_tensors="pt"
                ).input_ids
                prompt_embeds = self.text_encoder(
                    text_input_ids.to(self.text_encoder.device),
                )[0]
                prompt_embeds_list.append(prompt_embeds)
        prompt_embeds = torch.concat(prompt_embeds_list, dim=0)
        return prompt_embeds

    # @perfcount
    @torch.no_grad()
    # 新加入control_image
    def forward(self, lq, prompt=None, text_embedding=None, control_image=None):
        assert (prompt is None) != (text_embedding is None)

        if prompt is not None:
            prompt_embeds = self.encode_prompt([prompt])
        else:
            # print(text_embedding.shape)
            prompt_embeds = text_embedding.repeat(lq.shape[0], 1, 1) # [B, L=77, D=1024]
        # print(f"lq shape: {lq.shape}") # [1, 3, 1440, 2560]
        lq = lq.to(self.weight_dtype)
        lq_latent = self.vae.encode(lq).latent_dist.sample() * self.vae.config.scaling_factor # [B, 4, H/8, W/8]的[-1,1]潜在空间张量
        ## add tile function
        _, _, h, w = lq_latent.size()
        tile_size, tile_overlap = (self.args.latent_tiled_size, self.args.latent_tiled_overlap)

        if control_image is None:
            control_image = lq 

        if h * w <= tile_size * tile_size:
            print(f"[Tiled Latent]: the input size is tiny and unnecessary to tile.")
            # model_pred = self.unet(lq_latent, self.timesteps, encoder_hidden_states=prompt_embeds).sample
            # print(f"lq_latent shape1{lq_latent.shape}")
            if self.args.condition_type == "blur_kernel":
                ctrl_out, _, time_pred = self.controlnet(
                    lq_latent, self.timesteps, encoder_hidden_states=prompt_embeds.to(self.weight_dtype),
                    controlnet_cond=lq * 0.5 + 0.5,
                )
                if not self.fixed_timestep_flag:
                    self.timesteps = time_pred
            elif self.args.condition_type == "zero":
                ctrl_out = self.controlnet(
                    lq_latent, self.timesteps, encoder_hidden_states=prompt_embeds.to(self.weight_dtype),
                    controlnet_cond=lq_latent,
                )
            else:
                raise NotImplementedError(f"Condition type {self.args.condition_type} is not implemented.")
            # for s in ctrl_out.down_block_res_samples:
            #     print(f"s size:{s.size}")
            model_pred = self.unet(
                lq_latent,
                self.timesteps,
                encoder_hidden_states=prompt_embeds.to(self.weight_dtype),
                down_block_additional_residuals=[s.to(self.weight_dtype) for s in ctrl_out.down_block_res_samples],
                mid_block_additional_residual=ctrl_out.mid_block_res_sample.to(self.weight_dtype),
            ).sample
        else:
            print(f"[Tiled Latent]: the input size is {lq.shape[-2]}x{lq.shape[-1]}, need to tiled") # 1440*2560
            tile_weights = self._gaussian_weights(tile_size, tile_size, 1)
            tile_size = min(tile_size, min(h, w))
            tile_weights = self._gaussian_weights(tile_size, tile_size, 1)

            grid_rows = 0
            cur_x = 0
            while cur_x < lq_latent.size(-1):
                cur_x = max(grid_rows * tile_size-tile_overlap * grid_rows, 0)+tile_size
                grid_rows += 1

            grid_cols = 0
            cur_y = 0
            while cur_y < lq_latent.size(-2):
                cur_y = max(grid_cols * tile_size-tile_overlap * grid_cols, 0)+tile_size
                grid_cols += 1

            input_list = []
            noise_preds = []
            for row in range(grid_rows):
                noise_preds_row = []
                for col in range(grid_cols):
                    if col < grid_cols-1 or row < grid_rows-1:
                        # extract tile from input image
                        ofs_x = max(row * tile_size-tile_overlap * row, 0)
                        ofs_y = max(col * tile_size-tile_overlap * col, 0)
                        # input tile area on total image
                    if row == grid_rows-1:
                        ofs_x = w - tile_size
                    if col == grid_cols-1:
                        ofs_y = h - tile_size

                    input_start_x = ofs_x
                    input_end_x = ofs_x + tile_size
                    input_start_y = ofs_y
                    input_end_y = ofs_y + tile_size

                    # input tile dimensions 裁剪
                    input_tile = lq_latent[:, :, input_start_y:input_end_y, input_start_x:input_end_x]
                    input_list.append(input_tile)

                    if len(input_list) == 1 or col == grid_cols-1:
                        # print(f"input_list shape: {input_list.shape}") 这是一个列表,没有shape属性
                        input_list_t = torch.cat(input_list, dim=0)
                        # predict the noise residual
                        # model_out = self.unet(input_list_t, self.timesteps, encoder_hidden_states=prompt_embeds.to(self.weight_dtype),).sample
                        # print("controlnet cond shape: ", lq_latent.shape) # [1, 4, 180, 320]
                        # print(f"input_list_t shape: {input_list_t.shape}") # [1,4,128,128]
                        # 每个分辨率的残差特征 (list, tensor)结构
                        ctrl_out = self.controlnet(
                            input_list_t, self.timesteps, encoder_hidden_states=prompt_embeds.to(self.weight_dtype),
                            controlnet_cond=input_list_t
                        )
                        # for s in ctrl_out.down_block_res_samples:
                        #     print(f"s size{s.size()}")
                        model_out = self.unet(
                            input_list_t,
                            self.timesteps,
                            encoder_hidden_states=prompt_embeds.to(self.weight_dtype),
                            down_block_additional_residuals=[s.to(self.weight_dtype) for s in ctrl_out.down_block_res_samples],
                            mid_block_additional_residual=ctrl_out.mid_block_res_sample.to(self.weight_dtype),
                        ).sample
                        input_list = []
                    noise_preds.append(model_out)

            # Stitch noise predictions for all tiles
            noise_pred = torch.zeros(lq_latent.shape, device=lq_latent.device)
            contributors = torch.zeros(lq_latent.shape, device=lq_latent.device)
            # Add each tile contribution to overall latents
            for row in range(grid_rows):
                for col in range(grid_cols):
                    if col < grid_cols-1 or row < grid_rows-1:
                        # extract tile from input image
                        ofs_x = max(row * tile_size-tile_overlap * row, 0)
                        ofs_y = max(col * tile_size-tile_overlap * col, 0)
                        # input tile area on total image
                    if row == grid_rows-1:
                        ofs_x = w - tile_size
                    if col == grid_cols-1:
                        ofs_y = h - tile_size

                    input_start_x = ofs_x
                    input_end_x = ofs_x + tile_size
                    input_start_y = ofs_y
                    input_end_y = ofs_y + tile_size

                    noise_pred[:, :, input_start_y:input_end_y, input_start_x:input_end_x] += noise_preds[row*grid_cols + col] * tile_weights
                    contributors[:, :, input_start_y:input_end_y, input_start_x:input_end_x] += tile_weights
            # Average overlapping areas with more than 1 contributor
            noise_pred /= contributors
            model_pred = noise_pred

        x_0 = get_x0_from_noise(
            lq_latent.double(),
            model_pred.double(), self.alphas_cumprod.double(), self.timesteps
        ).float()
        output_image = (self.vae.decode(x_0.to(self.weight_dtype) / self.vae.config.scaling_factor).sample).clamp(-1, 1)

        return output_image

    def _init_tiled_vae(self,
            encoder_tile_size = 256,
            decoder_tile_size = 256,
            fast_decoder = False,
            fast_encoder = False,
            color_fix = False,
            vae_to_gpu = True):
        # save original forward (only once)
        if not hasattr(self.vae.encoder, 'original_forward'):
            setattr(self.vae.encoder, 'original_forward', self.vae.encoder.forward)
        if not hasattr(self.vae.decoder, 'original_forward'):
            setattr(self.vae.decoder, 'original_forward', self.vae.decoder.forward)

        encoder = self.vae.encoder
        decoder = self.vae.decoder

        self.vae.encoder.forward = VAEHook(
            encoder, encoder_tile_size, is_decoder=False, fast_decoder=fast_decoder, fast_encoder=fast_encoder, color_fix=color_fix, to_gpu=vae_to_gpu)
        self.vae.decoder.forward = VAEHook(
            decoder, decoder_tile_size, is_decoder=True, fast_decoder=fast_decoder, fast_encoder=fast_encoder, color_fix=color_fix, to_gpu=vae_to_gpu)

    def _gaussian_weights(self, tile_width, tile_height, nbatches):
        """Generates a gaussian mask of weights for tile contributions"""
        from numpy import pi, exp, sqrt
        import numpy as np

        latent_width = tile_width
        latent_height = tile_height

        var = 0.01
        midpoint = (latent_width - 1) / 2  # -1 because index goes from 0 to latent_width - 1
        x_probs = [exp(-(x-midpoint)*(x-midpoint)/(latent_width*latent_width)/(2*var)) / sqrt(2*pi*var) for x in range(latent_width)]
        midpoint = latent_height / 2
        y_probs = [exp(-(y-midpoint)*(y-midpoint)/(latent_height*latent_height)/(2*var)) / sqrt(2*pi*var) for y in range(latent_height)]

        weights = np.outer(y_probs, x_probs)
        return torch.tile(torch.tensor(weights, device=self.device), (nbatches, self.unet.config.in_channels, 1, 1))


def get_validation_prompt(args, image, model, device='cuda'):
    validation_prompt = ""
    lq = tensor_transforms(image).unsqueeze(0).to(device)
    lq = ram_transforms(lq).to(dtype=weight_dtype)
    captions = inference(lq, model)
    validation_prompt = f"{captions[0]}, {args.prompt},"
    
    return validation_prompt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--controlnet_path', type=str, default=None, help='path to the controlnet model')

    parser.add_argument('--input_image', '-i', type=str, required=True, help='input image or image directory')
    parser.add_argument('--output_dir', '-o', type=str, default='output', help='the directory to save the output')
    parser.add_argument('--pretrained_model_name_or_path', type=str,
                        default='pretrained/stable-diffusion-2-1-base', help='Stable Diffusion 2.1 Base path')
    
    parser.add_argument('--seed', type=int, default=114, help='Random seed to be used')
    parser.add_argument("--process_size", type=int, default=512)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--align_method", type=str, choices=['wavelet', 'adain', 'nofix'], default='nofix')
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--embd_ckpt_path", type=str, default=None)
    parser.add_argument("--no_prompt", action="store_true")
    parser.add_argument('--prompt', type=str, default='', help='user prompts')
    parser.add_argument('--ram_path', type=str, default="preset/models/ram_swin_large_14m.pth")
    parser.add_argument('--ram_ft_path', type=str, default="preset/models/DAPE.pth")
    parser.add_argument('--save_prompts', type=bool, default=True)
    # precision setting
    parser.add_argument("--mixed_precision", type=str, choices=['fp16', 'fp32', 'bf16'], default="fp32")
    # merge lora
    # parser.add_argument("--merge_and_unload_lora", default=False) # merge lora weights before inference
    # tile setting
    parser.add_argument("--vae_decoder_tiled_size", type=int, default=8000) 
    parser.add_argument("--vae_encoder_tiled_size", type=int, default=8000) 
    parser.add_argument("--latent_tiled_size", type=int, default=2256) 
    parser.add_argument("--latent_tiled_overlap", type=int, default=32) 
    parser.add_argument("--kernel_opt", type=str, default="kernel/UFPNet-GoPro.yml")
    parser.add_argument("--test_timesteps", type=int, default=100)
    parser.add_argument("--timestep_bias", type=int, default=0)

    parser.add_argument(
        "--condition_type", type=str, choices=['blur_kernel'], default='blur_kernel',
    )

    args = parser.parse_args()

    # start distributed for faster generating images
    num_gpus = torch.cuda.device_count()
    rank = 0

    if num_gpus > 1:
        if mp.get_start_method(allow_none=True) is None:
            mp.set_start_method('spawn')
        rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(rank % num_gpus)
        dist.init_process_group(
                timeout=datetime.timedelta(seconds=300),
                backend='nccl',
                init_method='env://',
                )
    else:
        rank = 0
        num_gpus = 1
        torch.cuda.set_device(rank)

    # initialize the model
    model = OSEDiff_test(args)

    # get all input images
    if os.path.isdir(args.input_image):
        image_names = sorted(glob.glob(f'{args.input_image}/*.[jpJP][pnPN]*[gG]'))
    else:
        image_names = [args.input_image]

    # random.shuffle(image_names)

    # weight type
    weight_dtype = torch.float32
    if args.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # set weight type
    # DAPE = DAPE.to(dtype=weight_dtype)
    DAPE = None
    
    if args.save_prompts and not args.no_prompt:
        txt_path = os.path.join(args.output_dir, 'txt')
        os.makedirs(txt_path, exist_ok=True)

    file_cnt = -1
    
    # make the output dir
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'metrics'), exist_ok=True)
    print(f'There are {len(image_names)} images.')

    exist_images = sorted(glob.glob(f'{args.output_dir}/*.[jpJP][pnPN]*[gG]'))
    exist_image_names = [os.path.basename(img) for img in exist_images]
    print("Exist image names: ", '\n', exist_image_names)

    for image_name in image_names:
        file_cnt += 1
        if file_cnt % num_gpus != rank:
            continue
        exist_images = sorted(glob.glob(f'{args.output_dir}/*.[jpJP][pnPN]*[gG]'))
        exist_image_names = [os.path.basename(img) for img in exist_images]
        if os.path.basename(image_name) in exist_image_names:
            print(f'Skipping {os.path.basename(image_name)} as it already exists in the output directory.')
            continue
        # make sure that the input image is a multiple of 8
        input_image = Image.open(image_name).convert('RGB')
        # print(f"input image size: {input_image.size}") # (1280, 720)
        ori_width, ori_height = input_image.size
        rscale = args.upscale
        resize_flag = False
        if ori_width < args.process_size//rscale or ori_height < args.process_size//rscale:
            scale = (args.process_size//rscale)/min(ori_width, ori_height)
            input_image = input_image.resize((int(scale*ori_width), int(scale*ori_height)), Image.BICUBIC)
            resize_flag = True
        input_image = input_image.resize((input_image.size[0]*rscale, input_image.size[1]*rscale), Image.BICUBIC)

        crop_flag = False
        # 保证尺寸是32的倍数
        if input_image.width % 32 > 0 or input_image.height % 32 > 0:
            crop_flag = True
            crop_width, crop_height = input_image.size
            new_width = (input_image.width + 31) // 32 * 32
            new_height = (input_image.height + 31) // 32 * 32

            pad_width = new_width - input_image.width
            pad_height = new_height - input_image.height

            input_image = ImageOps.expand(input_image, (0, 0, pad_width, pad_height), fill=(0, 0, 0))

        bname = os.path.basename(image_name)

        # get caption
        if args.no_prompt:
            text_embedding = torch.load(args.embd_ckpt_path, map_location="cpu", weights_only=False)
            # text_embedding = text_embedding.module
            text_embedding = text_embedding.weight if hasattr(text_embedding, 'weight') else text_embedding
            text_embedding = text_embedding.to(device=model.device).to(dtype=weight_dtype)
            # text_embedding = text_embedding = load_file(args.embd_ckpt_path)['weight'].cuda()
            validation_prompt = None
            print(f"process {image_name}")
        else:
            validation_prompt = get_validation_prompt(args, input_image, DAPE)
            text_embedding = None
            if args.save_prompts:
                txt_save_path = f"{txt_path}/{bname.split('.')[0]}.txt"
                with open(txt_save_path, 'w', encoding='utf-8') as f:
                    f.write(validation_prompt)
                    f.close()
            print(f"process {image_name}, tag: {validation_prompt}".encode('utf-8'))

        # translate the image
        with torch.no_grad():
            # print(f"input image shape: {input_image.size}") # (2560, 1440)
            lq = FU.to_tensor(input_image).unsqueeze(0).cuda()*2-1 # [BCHW]的[-1,1]像素域张量
            # print(f"lq shape: {lq.shape}") # [1, 3, 1440, 2560]
            # TODO:这里要加control_image条件
            output_image = model(lq, prompt=validation_prompt, text_embedding=text_embedding)
            output_pil = transforms.ToPILImage()(output_image[0].float().cpu() * 0.5 + 0.5)
            with open(os.path.join(args.output_dir, 'metrics', 'time_step.log'), 'a') as f:
                f.write(f"{bname}: {model.timesteps}\n")
            if args.align_method == 'adain':
                output_pil = adain_color_fix(target=output_pil, source=input_image)
            elif args.align_method == 'wavelet':
                output_pil = wavelet_color_fix(target=output_pil, source=input_image)
            else:
                pass
            if crop_flag:
                output_pil = output_pil.crop((0, 0, crop_width, crop_height))
            if resize_flag:
                output_pil = output_pil.resize((int(args.upscale*ori_width), int(args.upscale*ori_height)), Image.LANCZOS)
            if args.upscale > 1:
                output_pil = output_pil.resize((int(ori_width), int(ori_height)), Image.LANCZOS)

        output_pil.save(os.path.join(args.output_dir, bname))

