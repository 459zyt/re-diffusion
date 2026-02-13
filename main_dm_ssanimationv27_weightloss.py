import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 全局镜像源，优先走国内镜像
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'  # 关闭遥测，避免额外请求
from collections import OrderedDict
import glob
import math

import random
import operator
import sys
import time

# sys.path.append("/home/LAB/lufh/adapoly_optimizer/py")
import torchvision
from torchvision.datasets import CIFAR10,CIFAR100
from util.visualizer import Visualizer
from resnet import BasicBlock, ResNetOrigin
from unet import UNet, UNetforMNIST, ConditionUNet,TextToImageModel
from util.estimate_utils import cal_sim_norm_model, record_param_name
from cifar10_pair_sim import CIFAR10SimPair
from adam_sldn import Adam_s_ldn, Adam_s
from util.condition_engine5 import ConditionDDIMSampler
from util.engine3 import DDPMSampler, DDIMSampler
from util.tools import save_sample_image, save_image
from tqdm import tqdm  # 导入tqdm库

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

from PIL import Image
import numpy as np

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
# from torchvision.utils import save_image
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict  # 用于按t分组存储损失
from custom_dataset import VideoFrameDataset, ConsecutiveVideoFrameDataset, Text2VideoFrameDataset, Text2VideoDataset

seed=0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
random.seed(seed)
np.random.seed(seed)
# 固定优化结果
torch.backends.cudnn.deterministic = True
# 加速库 会导致优化随机不固定
torch.backends.cudnn.benchmark = False

import torchvision.models as models
from torchvision import transforms
import torch.nn as nn
from torch.utils.data.dataset import Dataset
import pandas as pd
import torch.nn.functional as F

# hyper-parameter

alpha = 1
beta = 1
gamma = 1
use_cuda = True
nThreads = 1
lr = 5e-3
server_mode = True
epoch_num = 500
batch_size = 16
token_seq_len = 500
dataset_name = 'yzmissdumb'
model_name = 'unet_ssanimationv27_weightloss'# res18vconv13x3 vgg16bn vits
opt_name = 'adasldn'#sgdwnormandsumadam sgdwredistribution8andnorm adacertaintywoadd
account = "/home/wangjzh"
# 设备配置：优先使用GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

class LinearNoiseScheduler(nn.Module):
    """线性噪声调度器（β从0.0001到0.02，对应DDPM原始配置）"""
    def __init__(self, timesteps=1000, beta_start=0.0001, beta_end=0.02):
        super().__init__()  # 必须调用父类初始化
        self.timesteps = timesteps  # 总时间步T=1000
        # 生成线性变化的β序列：β_1~β_T从0.0001到0.02
        beta_init = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32, requires_grad=False)
        # self.strength = torch.cat([torch.linspace(0.8, 1., int(timesteps*0.4), dtype=torch.float32),torch.ones(timesteps-int(timesteps*0.4), dtype=torch.float32)],dim=0).to(device)
        self.betas = beta_init.to(device)
        # self.betas = nn.Parameter(beta_init.to(device))  # 转为可学习参数
        # 预计算扩散过程所需的关键参数
        self.alphas = 1. - self.betas  # α_t = 1 - β_t
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏₁ᵗ α_i
        # self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])  # ᾱ_{t-1}
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)  # √ᾱ_t
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)  # √(1-ᾱ_t)
        # self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)  # 后验方差

    def resume(self):
        
        self.betas_mag = torch.abs(self.betas) / torch.mean(torch.abs(self.betas)) * 0.01
        # print("min betas:",torch.min(torch.abs(self.betas)).item(), "betas_mag sum:",torch.sum(betas_mag).item())
        self.alphas = 1. - self.betas_mag  # α_t = 1 - β_t
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏₁ᵗ α_i
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)  # √ᾱ_t
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)  # √(1-ᾱ_t)
        
    def squeeze_timestep(self):
        mask = self.betas_mag >= 5e-6  # 形状：(原timesteps,)，True表示保留，False表示移除
        # 打印过滤信息（可选，验证过滤效果）
        # removed_num = torch.sum(~mask).item()  # 被移除的元素数量
        self.timesteps = int(torch.sum(mask).item())
        # print(f"过滤前self.betas尺寸：{self.betas.shape}")
        # print(f"被移除的元素数量：{removed_num}（对应betas_mag < 5e-6）")
        
        # 4. 应用掩码过滤self.betas，重新封装为nn.Parameter（关键！）
        self.betas = nn.Parameter(self.betas[mask].to(device))
        print(f"过滤后self.betas尺寸：{self.betas.shape}")  # 如1000→999

    
    def forward_diffusion(self, x_0, t):
        """
        前向扩散过程：从原始图像x0生成带噪声的xt
        Args:
            x_0: 原始图像 [B, C, H, W]
            t: 随机时间步 [B]
            scheduler: 噪声调度器
        Returns:
            xt: 带噪声的图像
            noise: 真实噪声（模型需要预测的目标）
        """
        # 1. 生成标准高斯噪声（真实噪声）
        noise = torch.randn_like(x_0).to(device)
        
        # self.betas_mag = torch.abs(self.betas) / torch.mean(torch.abs(self.betas)) * 0.01
        # # print("min betas:",torch.min(torch.abs(self.betas)).item(), "betas_mag sum:",torch.sum(betas_mag).item())
        # self.alphas = 1. - self.betas_mag  # α_t = 1 - β_t
        # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏₁ᵗ α_i
        # # self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])  # ᾱ_{t-1}
        # self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)  # √ᾱ_t
        # self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)  # √(1-ᾱ_t)
        # # self.posterior_variance = betas_mag * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)  # 后验方差
        # 2. 提取对应时间步的ᾱ_t（注意索引匹配）
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        # strength = self.strength[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # 3. 计算xt = √ᾱ_t · x0 + √(1-ᾱ_t) · 噪声（DDPM核心公式）
        # xt = strength * (sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        xt = (sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        
        return xt, noise

    def sym_forward_diffusion(self, x_0, t):
        """
        前向扩散过程：从原始图像x0生成带噪声的xt
        Args:
            x_0: 原始图像 [B, C, H, W]
            t: 随机时间步 [B]
            scheduler: 噪声调度器
        Returns:
            xt: 带噪声的图像
            noise: 真实噪声（模型需要预测的目标）
        """
        # 1. 生成标准高斯噪声（真实噪声）
        noise = torch.randn_like(x_0).to(device)
        
        # self.betas_mag = torch.abs(self.betas) / torch.mean(torch.abs(self.betas)) * 0.01
        # # print("min betas:",torch.min(torch.abs(self.betas)).item(), "betas_mag sum:",torch.sum(betas_mag).item())
        # self.alphas = 1. - self.betas_mag  # α_t = 1 - β_t
        # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏₁ᵗ α_i
        # # self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])  # ᾱ_{t-1}
        # self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)  # √ᾱ_t
        # self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)  # √(1-ᾱ_t)
        # # self.posterior_variance = betas_mag * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)  # 后验方差
        # 2. 提取对应时间步的ᾱ_t（注意索引匹配）
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        # strength = self.strength[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # 3. 计算xt = √ᾱ_t · x0 + √(1-ᾱ_t) · 噪声（DDPM核心公式）
        # xt = strength * (sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        xt = (sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        xt2 = (sqrt_alphas_cumprod_t * x_0 - sqrt_one_minus_alphas_cumprod_t * noise)
        
        return xt, xt2, noise
    
    def forward_diffusion_w_noise(self, x_0, t, noise):
        """
        前向扩散过程：从原始图像x0生成带噪声的xt
        Args:
            x_0: 原始图像 [B, C, H, W]
            t: 随机时间步 [B]
            scheduler: 噪声调度器
        Returns:
            xt: 带噪声的图像
            noise: 真实噪声（模型需要预测的目标）
        """
        
        # self.betas_mag = torch.abs(self.betas) / torch.mean(torch.abs(self.betas)) * 0.01
        # # print("min betas:",torch.min(torch.abs(self.betas)).item(), "betas_mag sum:",torch.sum(betas_mag).item())
        # self.alphas = 1. - self.betas_mag  # α_t = 1 - β_t
        # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏₁ᵗ α_i
        # # self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])  # ᾱ_{t-1}
        # self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)  # √ᾱ_t
        # self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)  # √(1-ᾱ_t)
        # # self.posterior_variance = betas_mag * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)  # 后验方差
        # 2. 提取对应时间步的ᾱ_t（注意索引匹配）
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        # strength = self.strength[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # 3. 计算xt = √ᾱ_t · x0 + √(1-ᾱ_t) · 噪声（DDPM核心公式）
        # xt = strength * (sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        xt = (sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        
        return xt

    def pair_forward_diffusion(self, x_0, x_0_near, t):
        """
        前向扩散过程：从原始图像x0生成带噪声的xt
        Args:
            x_0: 原始图像 [B, C, H, W]
            t: 随机时间步 [B]
            scheduler: 噪声调度器
        Returns:
            xt: 带噪声的图像
            noise: 真实噪声（模型需要预测的目标）
        """
        # 1. 生成标准高斯噪声（真实噪声）
        noise = torch.randn_like(x_0).to(device)
        
        # self.betas_mag = torch.abs(self.betas) / torch.mean(torch.abs(self.betas)) * 0.01
        # # print("min betas:",torch.min(torch.abs(self.betas)).item(), "betas_mag sum:",torch.sum(betas_mag).item())
        # self.alphas = 1. - self.betas_mag  # α_t = 1 - β_t
        # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏₁ᵗ α_i
        # # self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])  # ᾱ_{t-1}
        # self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)  # √ᾱ_t
        # self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)  # √(1-ᾱ_t)
        # # self.posterior_variance = betas_mag * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)  # 后验方差
        # 2. 提取对应时间步的ᾱ_t（注意索引匹配）
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # 3. 计算xt = √ᾱ_t · x0 + √(1-ᾱ_t) · 噪声（DDPM核心公式）
        xt = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
        # xt_near = sqrt_alphas_cumprod_t * x_0_near + sqrt_one_minus_alphas_cumprod_t * noise
        
        return xt, noise, (xt - sqrt_alphas_cumprod_t * x_0_near) / (sqrt_one_minus_alphas_cumprod_t)

    def get_noise(self, x_0, x_t, t):
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return (x_t - sqrt_alphas_cumprod_t * x_0) / (sqrt_one_minus_alphas_cumprod_t)
    
    def condition_forward_diffusion(self, x_0, x_tmax, t, t_max):
        """
        前向扩散过程：从原始图像x0生成带噪声的xt
        Args:
            x_0: 原始图像 [B, C, H, W]
            t: 随机时间步 [B]
            scheduler: 噪声调度器
        Returns:
            xt: 带噪声的图像
            noise: 真实噪声（模型需要预测的目标）
        """
        # 1. 生成标准高斯噪声（真实噪声）
        noise = torch.randn_like(x_0).to(device)
        
        # betas_mag = torch.abs(self.betas) / torch.mean(torch.abs(self.betas)) * 0.01
        # # print("min betas:",torch.min(torch.abs(self.betas)).item(), "betas_mag sum:",torch.sum(betas_mag).item())
        # self.alphas = 1. - betas_mag  # α_t = 1 - β_t
        # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏₁ᵗ α_i
        # # self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])  # ᾱ_{t-1}
        # self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)  # √ᾱ_t
        # self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)  # √(1-ᾱ_t)
        # # self.posterior_variance = betas_mag * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)  # 后验方差
        # 2. 提取对应时间步的ᾱ_t（注意索引匹配）
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_alphas_cumprod_tmax = self.sqrt_alphas_cumprod[t_max].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_tmax = self.sqrt_one_minus_alphas_cumprod[t_max].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        # xt = (x_tmax - (sqrt_one_minus_alphas_cumprod_tmax - sqrt_one_minus_alphas_cumprod_t) * noise)*((sqrt_alphas_cumprod_t+sqrt_one_minus_alphas_cumprod_t)/(1e-8+sqrt_alphas_cumprod_tmax+sqrt_one_minus_alphas_cumprod_tmax-sqrt_one_minus_alphas_cumprod_t))
        noise_02tmax = (x_tmax - sqrt_alphas_cumprod_tmax * x_0) / (sqrt_one_minus_alphas_cumprod_tmax)
        dyn_x_0 = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise_02tmax
        xt = (sqrt_alphas_cumprod_t * dyn_x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        # if not torch.isfinite((xt - sqrt_alphas_cumprod_t * x_0) / sqrt_one_minus_alphas_cumprod_t).all():
        #         print(sqrt_one_minus_alphas_cumprod_t)
        #         raise Exception
        # return xt, noise
        return xt, (xt - sqrt_alphas_cumprod_t * x_0) / (sqrt_one_minus_alphas_cumprod_t)

    def sym_condition_forward_diffusion(self, x_0, x_tmax, t, t_max):
        """
        前向扩散过程：从原始图像x0生成带噪声的xt
        Args:
            x_0: 原始图像 [B, C, H, W]
            t: 随机时间步 [B]
            scheduler: 噪声调度器
        Returns:
            xt: 带噪声的图像
            noise: 真实噪声（模型需要预测的目标）
        """
        # 1. 生成标准高斯噪声（真实噪声）
        noise = torch.randn_like(x_0).to(device)
        
        # betas_mag = torch.abs(self.betas) / torch.mean(torch.abs(self.betas)) * 0.01
        # # print("min betas:",torch.min(torch.abs(self.betas)).item(), "betas_mag sum:",torch.sum(betas_mag).item())
        # self.alphas = 1. - betas_mag  # α_t = 1 - β_t
        # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏₁ᵗ α_i
        # # self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])  # ᾱ_{t-1}
        # self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)  # √ᾱ_t
        # self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)  # √(1-ᾱ_t)
        # # self.posterior_variance = betas_mag * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)  # 后验方差
        # 2. 提取对应时间步的ᾱ_t（注意索引匹配）
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_alphas_cumprod_tmax = self.sqrt_alphas_cumprod[t_max].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_tmax = self.sqrt_one_minus_alphas_cumprod[t_max].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        # xt = (x_tmax - (sqrt_one_minus_alphas_cumprod_tmax - sqrt_one_minus_alphas_cumprod_t) * noise)*((sqrt_alphas_cumprod_t+sqrt_one_minus_alphas_cumprod_t)/(1e-8+sqrt_alphas_cumprod_tmax+sqrt_one_minus_alphas_cumprod_tmax-sqrt_one_minus_alphas_cumprod_t))
        noise_02tmax = (x_tmax - sqrt_alphas_cumprod_tmax * x_0) / (sqrt_one_minus_alphas_cumprod_tmax)
        dyn_x_0 = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise_02tmax
        xt = (sqrt_alphas_cumprod_t * dyn_x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        # if not torch.isfinite((xt - sqrt_alphas_cumprod_t * x_0) / sqrt_one_minus_alphas_cumprod_t).all():
        #         print(sqrt_one_minus_alphas_cumprod_t)
        #         raise Exception
        # return xt, noise
        real_noise = (xt - sqrt_alphas_cumprod_t * x_0) / (sqrt_one_minus_alphas_cumprod_t)
        return xt, sqrt_alphas_cumprod_t * x_0 - sqrt_one_minus_alphas_cumprod_t*real_noise,real_noise
    
    def condition_forward_diffusion2(self, x_tmin, x_tmax, t, t_min, t_max):

        # 1. 生成标准高斯噪声（真实噪声）
        noise = torch.randn_like(x_tmin).to(device)
        
        sqrt_alphas_cumprod_t = (self.sqrt_alphas_cumprod[t]-self.sqrt_alphas_cumprod[t_min]).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_alphas_cumprod_tmax = (self.sqrt_alphas_cumprod[t_max]-self.sqrt_alphas_cumprod[t_min]).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = (self.sqrt_one_minus_alphas_cumprod[t]-self.sqrt_one_minus_alphas_cumprod[t_min]).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_tmax = (self.sqrt_one_minus_alphas_cumprod[t_max]-self.sqrt_one_minus_alphas_cumprod[t_min]).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        noise_02tmax = (x_tmax - sqrt_alphas_cumprod_tmax * x_tmin) / (sqrt_one_minus_alphas_cumprod_tmax)
        dyn_x_0 = sqrt_alphas_cumprod_t * x_tmin + sqrt_one_minus_alphas_cumprod_t * noise_02tmax
        xt = (sqrt_alphas_cumprod_t * dyn_x_0 + sqrt_one_minus_alphas_cumprod_t * noise)
        return xt, (xt - sqrt_alphas_cumprod_t * x_tmin) / (sqrt_one_minus_alphas_cumprod_t)
    
    def get_t_from_alphas_cumprod(self, target_alphas_cumprod):
        """
        高效版：从批量ᾱ_t反向求时间步t（仅支持批量张量）
        Args: 
            target_alphas_cumprod: 批量ᾱ_t，支持 [B] / [B,1,1,1] 形状
        Returns:
            t: 对应的时间步，形状 [B]
        """
        # 1. 极简维度统一：所有批量张量转为[B]（仅需3次squeeze，无视原维度）
        target_flat = target_alphas_cumprod.squeeze(-1).squeeze(-1).squeeze(-1).unsqueeze(1)  # [B，1]
        
        alphas_expanded = self.alphas_cumprod.unsqueeze(0)  # [1, T]
        abs_diff = torch.abs(target_flat - alphas_expanded)  # [B, T]
        
        # 3. 找每行差值最小的索引（即最接近的t）
        t = torch.argmin(abs_diff, dim=1)  # [B]，每行最小差值的列索引
        # 4. 边界限制（兜底，确保t在0~T-1范围内）
        t = torch.clamp(t, 0, len(self.alphas_cumprod)-1)
        return t.to(device)

    def get_scalar_t_from_alphas_cumprod(self, target_alphas_cumprod):
        """
        从已知的ᾱ_t（alphas_cumprod_t）反向求对应的时间步t
        Args:
            target_alphas_cumprod: 输入的ᾱ_t，支持两种格式：
                - 单值张量/标量：单个ᾱ_t值
                - 批量张量：[B] 或 [B,1,1,1] 形状（匹配forward_diffusion的输出维度）
        Returns:
            t: 对应的时间步，形状与输入批量维度一致（[B] 或 标量）
        """
        # 步骤1：统一输入形状（展平为一维，方便匹配）
        # 处理[B,1,1,1] → [B]，处理标量→[1]
        input_shape = target_alphas_cumprod.shape
        if len(input_shape) > 1:
            target_flat = target_alphas_cumprod.flatten()  # [B]
        else:
            target_flat = target_alphas_cumprod.unsqueeze(0) if target_alphas_cumprod.dim() == 0 else target_alphas_cumprod
        
        # 步骤2：计算目标值与self.alphas_cumprod所有元素的差值（找最接近的）
        # self.alphas_cumprod: [T] → 扩展为 [T, B]，target_flat: [B] → 扩展为 [1, B]
        alphas_cumprod_expanded = self.alphas_cumprod.unsqueeze(1)  # [T, 1]
        target_expanded = target_flat.unsqueeze(0)  # [1, B]
        # 计算差值的绝对值（浮点数避免直接相等，用最接近匹配）
        diff = torch.abs(alphas_cumprod_expanded - target_expanded)  # [T, B]
        
        # 步骤3：找到每个目标值对应的最小差值索引（即时间步t）
        t = torch.argmin(diff, dim=0)  # [B]（每个批量的最小差值索引）
        
        # 步骤4：恢复输出形状（标量/[B]）
        if len(input_shape) == 0:  # 输入是标量
            t = t.item()  # 返回整数
        elif len(input_shape) == 1:  # 输入是[B]
            t = t.to(device)
        else:  # 输入是[B,1,1,1]，返回[B]（符合时间步t的原始形状）
            t = t.to(device)
        
        return t
    
    def static_forward_diffusion(self, x_0, t,noise):
        """
        前向扩散过程：从原始图像x0生成带噪声的xt
        Args:
            x_0: 原始图像 [B, C, H, W]
            t: 随机时间步 [B]
            scheduler: 噪声调度器
        Returns:
            xt: 带噪声的图像
            noise: 真实噪声（模型需要预测的目标）
        """
        # 1. 生成标准高斯噪声（真实噪声）
        # noise = torch.randn_like(x_0).to(device)
        
        # 2. 提取对应时间步的ᾱ_t（注意索引匹配）
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # 3. 计算xt = √ᾱ_t · x0 + √(1-ᾱ_t) · 噪声（DDPM核心公式）
        xt = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
        
        return xt, noise

def ddim_sample1(model, scheduler, image_size=32, num_samples=16, timesteps=1000, ddim_steps=200, eta=0.0, save_path="./generated_images"):
    """
    DDIM采样过程（核心区别于DDPM的部分）
    Args:
        model: 训练好的UNet模型
        scheduler: 噪声调度器
        image_size: 图像尺寸（cifar=32）
        num_samples: 生成样本数
        timesteps: 原始扩散时间步（1000）
        ddim_steps: DDIM采样步数（远小于1000，如50）
        eta: 随机性控制参数（0=完全确定，1=等价DDPM）
    Returns:
        生成的图像 [num_samples, 3, 32, 32]
    """
    model.eval()  # 评估模式
    with torch.no_grad():
        # 1. 初始化：从纯噪声x_T开始
        x = torch.randn((num_samples, 3, image_size, image_size)).to(device)
        
        # 2. 选择DDIM稀疏时间步（如1000→980→960→...→0）
        ddim_timesteps = torch.linspace(0, timesteps-1, ddim_steps).long().to(device)
        ddim_timesteps = ddim_timesteps.flip(0)  # 倒序：从T到0
        ddim_timestep_indices = {v.item(): i for i, v in enumerate(ddim_timesteps)}
        
        # 3. DDIM反向采样循环
        for i, t in enumerate(ddim_timesteps):
            # 获取当前时间步和前一时间步
            t_prev = ddim_timesteps[i+1] if i < len(ddim_timesteps)-1 else 0
            
            t1 = t * torch.ones(num_samples).to(device)
            # 4. 模型预测当前噪声ε_θ(x_t, t)
            noise_pred = model(x, t1)
            
            # 5. 计算DDIM核心参数
            # 提取ᾱ_t和ᾱ_{t-1}
            alpha_cumprod_t = scheduler.alphas_cumprod[t]
            # alpha_cumprod_t_prev = scheduler.alphas_cumprod[t_prev] if t_prev > 0 else torch.tensor(1.0).to(device)
            if t_prev > 0:
                alpha_cumprod_t_prev = scheduler.alphas_cumprod[t_prev]
            else:
                alpha_cumprod_t_prev = torch.ones_like(alpha_cumprod_t)  # 核心修改1：维度匹配
            
            # 预测原始图像x̂₀
            x0_pred = (x - torch.sqrt(1 - alpha_cumprod_t) * noise_pred) / torch.sqrt(alpha_cumprod_t)
            
            # 计算DDIM的方差项
            # sigma_t = eta * torch.sqrt((1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t)) * torch.sqrt(1 - alpha_cumprod_t / alpha_cumprod_t_prev)
            sigma_t = eta * torch.sqrt((1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t) * (1 - alpha_cumprod_t / alpha_cumprod_t_prev))
            
            # 6. 计算x_{t-1}（DDIM核心公式）
            # 确定性项
            # x_prev = torch.sqrt(alpha_cumprod_t_prev) * x0_pred + torch.sqrt(1 - alpha_cumprod_t_prev - sigma_t**2) * noise_pred
            # 计算缺失的系数项
            coeff = torch.sqrt((alpha_cumprod_t_prev * (1 - alpha_cumprod_t)) / alpha_cumprod_t)
            # 正确的确定性项 = √α_{t-1}x0_pred + [√(1-α_{t-1}-σ_t²) - coeff] * noise_pred
            x_prev = torch.sqrt(alpha_cumprod_t_prev) * x0_pred + (torch.sqrt(1 - alpha_cumprod_t_prev - sigma_t**2) - coeff) * noise_pred
            # 随机项（eta=0时无）
            if eta > 0:
                noise = torch.randn_like(x)
                x_prev += sigma_t * noise
            
            # 更新x为x_{t-1}
            x = x_prev
        
        # 7. 归一化到[0,1]范围
        # x_min = x.min(dim=1, keepdim=True)[0].min(dim=2, keepdim=True)[0].min(dim=3, keepdim=True)[0]
        # x_max = x.max(dim=1, keepdim=True)[0].max(dim=2, keepdim=True)[0].max(dim=3, keepdim=True)[0]
        # x = (x - x_min) / (x_max) 
        x = x * 0.5 + 0.5
        x = x.add_(0.5).clamp_(0, 255)
         # 8. 保存生成的图像
        save_generated_images(x, save_path=save_path)
        
        return x

def ddim_sample2(model, scheduler, image_size=32, num_samples=16, timesteps=1000, ddim_steps=200, eta=0.0, save_path="./generated_images"):
    """
    DDIM采样过程（核心区别于DDPM的部分）
    Args:
        model: 训练好的UNet模型
        scheduler: 噪声调度器
        image_size: 图像尺寸（cifar=32）
        num_samples: 生成样本数
        timesteps: 原始扩散时间步（1000）
        ddim_steps: DDIM采样步数（远小于1000，如50）
        eta: 随机性控制参数（0=完全确定，1=等价DDPM）
    Returns:
        生成的图像 [num_samples, 3, 32, 32]
    """
    model.eval()  # 评估模式
    scheduler.eval()
    only_return_x = True
    
    with torch.no_grad():
        sampler = DDIMSampler(model, betas = scheduler.betas_mag).to(device)
        # 1. 初始化：从纯噪声x_T开始
        z_t = torch.randn((num_samples, 3, image_size, image_size)).to(device)
        extra_param = dict(steps=ddim_steps, eta=eta, method="linear")
        x = sampler(z_t, only_return_x_0=only_return_x, interval=20, **extra_param)

    if only_return_x:
        save_image(x, nrow=4, show=False, path=save_path, to_grayscale=False)
    else:
        save_sample_image(x, show=False, path=save_path, to_grayscale=False)

def repeat_list_to_length(original_list, target_length):
    """
    将列表元素循环重复，直至列表长度达到指定的目标长度
    
    参数：
        original_list: 原始列表（可空，需配合目标长度使用）
        target_length: 目标长度（非负整数）
    
    返回：
        new_list: 长度严格等于target_length的新列表，由原列表元素循环构成
    
    异常：
        ValueError: 原始列表为空但目标长度>0，或目标长度为负数
    """
    # 1. 边界条件校验（避免逻辑错误）
    if target_length < 0:
        raise ValueError("目标长度不能为负数！")
    if not original_list:  # 原始列表为空
        if target_length == 0:
            return []  # 空列表+目标长度0，返回空
        else:
            raise ValueError("无法重复空列表以达到非零的目标长度！")
    
    # 2. 核心逻辑：计算重复次数 + 剩余元素数
    list_len = len(original_list)
    # 完整重复的次数（比如原列表长度3，目标7 → 完整重复2次）
    repeat_times = target_length // list_len
    # 剩余需要补充的元素个数（7%3=1 → 再补1个元素）
    remainder = target_length % list_len
    
    # 3. 构建新列表（列表乘法+切片，高效无循环）
    new_list = original_list * repeat_times + original_list[:remainder]
    
    return new_list

def ddim_sample(model, ss_model, temp_model, scheduler, image_size=(9,16), num_samples=16, timesteps=1000, ddim_steps=200, eta=0.0, save_path="./generated_images", token_seq_len=1000):
    """
    DDIM采样过程（核心区别于DDPM的部分）
    Args:
        model: 训练好的UNet模型
        scheduler: 噪声调度器
        image_size: 图像尺寸（cifar=32）
        num_samples: 生成样本数
        timesteps: 原始扩散时间步（1000）
        ddim_steps: DDIM采样步数（远小于1000，如50）
        eta: 随机性控制参数（0=完全确定，1=等价DDPM）
    Returns:
        生成的图像 [num_samples, 3, 32, 32]
    """
    model.eval()  # 评估模式
    ss_model.eval()  # 评估模式
    temp_model.eval()  # 评估模式
    scheduler.eval()
    only_return_x = True
    
    # with torch.no_grad():
    sampler = ConditionDDIMSampler(model, betas = scheduler.betas_mag,token_seq_len=token_seq_len,img_shape=(144,256)).to(device)
    temp_sampler = ConditionDDIMSampler(temp_model, betas = scheduler.betas_mag,token_seq_len=token_seq_len,img_shape=(144,256)).to(device)
    ss_sampler = DDIMSampler(ss_model, betas = scheduler.betas_mag,img_shape=(144,256)).to(device)
    # 1. 初始化：从纯噪声x_T开始
    z_t = torch.randn((num_samples, 3, image_size[0], image_size[1])).to(device)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('/home/wangjzh/unsup_rep_learning/bert-base-chinese')
    text = repeat_list_to_length(["萧凡为主体的常规风格，坐上车","萧凡与群演为主体的常规风格，群演司机踩油门出发","萧凡与收银人员为主体的常规风格，萧凡掏出银行卡","萧凡与工作人员为主体的常规风格，工作人员引入萧凡去VIP室","萧凡与群演为主体的常规风格，萧凡去到网吧","萧凡与群演为主体的常规风格，萧凡围观看游戏","萧凡、范雅柔与群演为主体的常规风格，看见范雅柔用引流之主放技能","萧凡、范雅柔与群演为主体的常规风格，范雅柔击杀了对方","萧凡、范雅柔与群演为主体的常规风格，萧凡面对青发少女","萧凡、范雅柔与群演为主体的常规风格，对方没回话"],num_samples)
    tokenized = tokenizer(
            text,
            padding="max_length",    # 填充到max_length
            truncation=True,         # 超过max_length则截断
            max_length=token_seq_len,  # 目标长度
            return_tensors="pt",     # 返回torch张量
            add_special_tokens=True  # 包含CLS/SEP等特殊token（可选，根据需求关闭）
        )
    token_ids = tokenized["input_ids"].squeeze(0).to(z_t.device)
    # unconditiontxt = torch.zeros_like(token_ids)
    # z_t = t2imodel(token_ids)#+torch.randn((num_samples, 3, image_size[0], image_size[1])).to(device)
    # diff_mean = torch.mean(z_t, dim=(1,2,3), keepdim=True)
    # diff_std = torch.std(z_t, dim=(1,2,3), keepdim=True)
    # # 归一化：方差=1，均值=0；加1e-8防止除以0报错（扩散模型必加防坑）
    # z_t = (z_t - diff_mean) / (diff_std + 1e-8)
    z_t = z_t.repeat(1,3,1,1)
    extra_param = dict(steps=ddim_steps, eta=eta, method="linear")
    x = sampler(z_t, repeat_list_to_length(["萧凡为主体的常规风格，无字幕，坐上车","萧凡与群演为主体的常规风格，群演司机踩油门出发","萧凡与收银人员为主体的常规风格，萧凡掏出银行卡","萧凡与工作人员为主体的常规风格，工作人员引入萧凡去VIP室","萧凡与群演为主体的常规风格，萧凡去到网吧","萧凡与群演为主体的常规风格，萧凡围观看游戏","萧凡、范雅柔与群演为主体的常规风格，看见范雅柔用引流之主放技能","萧凡、范雅柔与群演为主体的常规风格，范雅柔击杀了对方","萧凡、范雅柔与群演为主体的常规风格，萧凡面对青发少女","萧凡、范雅柔与群演为主体的常规风格，对方没回话"],z_t.shape[0]),tmaxs=[1000], only_return_x_0=only_return_x, interval=20, **extra_param)
    x_pie = sampler(x, repeat_list_to_length(["萧凡为主体的常规风格，无字幕，坐上车","萧凡与群演为主体的常规风格，群演司机踩油门出发","萧凡与收银人员为主体的常规风格，萧凡掏出银行卡","萧凡与工作人员为主体的常规风格，工作人员引入萧凡去VIP室","萧凡与群演为主体的常规风格，萧凡去到网吧","萧凡与群演为主体的常规风格，萧凡围观看游戏","萧凡、范雅柔与群演为主体的常规风格，看见范雅柔用引流之主放技能","萧凡、范雅柔与群演为主体的常规风格，范雅柔击杀了对方","萧凡、范雅柔与群演为主体的常规风格，萧凡面对青发少女","萧凡、范雅柔与群演为主体的常规风格，对方没回话"],z_t.shape[0]),tmaxs=[100,100,100,100,100,100,100,100], only_return_x_0=only_return_x, interval=20, **extra_param)#,200,200,200,200,200,200,200,200,200,200,200
    x = torch.cat([x,x_pie],dim=0)
    # x = z_t
    if only_return_x:
        x2 = ss_sampler(x[:,3:6,:,:], tmaxs=[106,83,72,62,54,54,54,54], start_ss=-5, only_return_x_0=only_return_x, interval=20, **extra_param) ##105,82,71,64,54,54,54
    else:
        x2 = ss_sampler(x[:,-1,3:6,:,:], tmaxs=[105,82,71,64,54,54,54], start_ss=-5, only_return_x_0=only_return_x, interval=20, **extra_param)
    down_x = F.interpolate(torch.clip(x, -1.0, 1.0),
                                size=(9,16),  
                                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                                align_corners=False  # 避免边缘像素失真，默认False即可
                            )
    # x2 = temp_sampler(down_x, repeat_list_to_length(["上下踮脚","右脚微弯","手臂微弯","身体打平"],down_x.shape[0]), tmaxs=[200], only_return_x_0=only_return_x, interval=20, **extra_param)
    # x2 = temp_sampler(down_x.repeat(1,3,1,1), repeat_list_to_length([""],down_x.shape[0]), tmaxs=[200], only_return_x_0=only_return_x, interval=20, **extra_param)
    # if only_return_x:
    #     x2 = ss_sampler(x2[:,3:6,:,:], tmaxs=[27,21,17,12], start_ss=1, only_return_x_0=only_return_x, interval=20, **extra_param)
    # else:
    #     x2 = ss_sampler(x2[:,-1,3:6,:,:], tmaxs=[27,21,17,12], start_ss=1, only_return_x_0=only_return_x, interval=20, **extra_param)
    
    x = F.interpolate(torch.clip(x[:,3:6,:,:], -1.0, 1.0),
                        size=(144,256),  
                        mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                        align_corners=False  # 避免边缘像素失真，默认False即可
                    )
    x = torch.cat([x,x2],dim=0)
    
    x = x * 0.25 + 0.5
    x2 = F.interpolate(torch.clip(x, -1.0, 1.0),
                            size=(144,256),  
                            mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                            align_corners=False  # 避免边缘像素失真，默认False即可
                        )
    if only_return_x:
        save_image(x, nrow=4, show=False, path=save_path, to_grayscale=False)
    else:
        save_sample_image(x, show=False, path=save_path, to_grayscale=False)

def ddim_sample4(model, ss_model, scheduler, image_size=32, num_samples=16, timesteps=1000, ddim_steps=200, eta=0.0, save_path="./generated_images", token_seq_len=1000):
    """
    DDIM采样过程（核心区别于DDPM的部分）
    Args:
        model: 训练好的UNet模型
        scheduler: 噪声调度器
        image_size: 图像尺寸（cifar=32）
        num_samples: 生成样本数
        timesteps: 原始扩散时间步（1000）
        ddim_steps: DDIM采样步数（远小于1000，如50）
        eta: 随机性控制参数（0=完全确定，1=等价DDPM）
    Returns:
        生成的图像 [num_samples, 3, 32, 32]
    """
    model.eval()  # 评估模式
    ss_model.eval()  # 评估模式
    scheduler.eval()
    only_return_x = True
    row_num = 4
    standard_variance = 0.5
    scale_factor = 2
    
    # with torch.no_grad():
    sampler = ConditionDDIMSampler(model, betas = scheduler.betas_mag, token_seq_len=token_seq_len).to(device)
    ss_sampler = DDIMSampler(ss_model, betas = scheduler.betas_mag).to(device)
    base_noise = torch.randn((1, 3, image_size, image_size)).to(device)
    add_noises = torch.randn((row_num-1, 3, image_size, image_size)).to(device) * standard_variance
    # 叠加到基础噪声上（广播：base_noise(1,C,H,W) → 扩展为(7,C,H,W)后相加）
    noise_row1 = (base_noise + add_noises)*1/(1+standard_variance**2)**0.5
    z_base = torch.cat([base_noise,noise_row1],dim=0)
    z_base = z_base.repeat(1,3,1,1)
    z_t = z_base
    
    for i in range(num_samples//row_num-1):
        noise_variance = scale_factor**i * standard_variance
        add_noise = torch.randn((row_num, 3, image_size, image_size)).to(device)
        add_noise = add_noise.repeat(1,3,1,1)
        scaled_add_noise = add_noise * noise_variance
        z_t = torch.cat([z_t,(z_base+scaled_add_noise)*1/(1+noise_variance**2)**0.5],dim=0)
    extra_param = dict(steps=ddim_steps, eta=eta, method="linear")
    x = sampler(z_t, repeat_list_to_length(["两个二次元高中女生穿着体操服在粉红色背景下跳舞，无字幕，双手抱头","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，双手抱头","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无字幕，托马斯回旋","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，托马斯回旋"],z_t.shape[0]), tmaxs=[1000], only_return_x_0=only_return_x, interval=20, **extra_param)
    x = ss_sampler(x[:,3:6,:,:], tmaxs=[82,71,64,54], start_ss=1, only_return_x_0=only_return_x, interval=20, **extra_param)
    
    x = x * 0.25 + 0.5
    if only_return_x:
        save_image(x, nrow=4, show=False, path=save_path, to_grayscale=False)
    else:
        save_sample_image(x, show=False, path=save_path, to_grayscale=False)

def insert_at_odd_positions(src_tensor, insert_tensor):
    """
    核心功能：将insert_tensor的元素，依次插入到src_tensor的dim=0维度的【1,3,5,...】奇数索引位置
    :param src_tensor: 原始张量，shape [B, 3, H, W]
    :param insert_tensor: 待插入的张量，shape [B-1, 3, H, W]
    :return: 插入后的新张量，shape [2*B - 1, 3, H, W]
    """
    B = src_tensor.shape[0]
    output = []
    # 遍历原始张量，依次拼接【原样本+插入样本】，实现奇数位置插入
    for i in range(B):
        output.append(src_tensor[i:i+1])  # 先加原样本
        if i < B - 1:                     # 最后一个样本后不插入
            output.append(insert_tensor[i:i+1]) # 再加插入样本（对应奇数位置）
    return torch.cat(output, dim=0)
    
def generate_video3(model, ss_model, scheduler, image_size=32, num_frames=16, timesteps=1000, ddim_steps=200, eta=0.0, save_path="./generated_images", token_seq_len=1000):
    
    model.eval()  # 评估模式
    ss_model.eval()  # 评估模式
    scheduler.eval()
    only_return_x = True
    row_num = 1
    H, W = 9, 16
    # with torch.no_grad():
    sampler = ConditionDDIMSampler(model, betas = scheduler.betas_mag, token_seq_len=token_seq_len,img_shape=(144,256)).to(device)
    ss_sampler = DDIMSampler(ss_model, betas = scheduler.betas_mag,img_shape=(144,256)).to(device)
    extra_param = dict(steps=ddim_steps, eta=eta, method="linear")


    #✅✅✅ 分段处理核心配置 + 初始化 ✅✅✅
    chunk_size = 2  # 每次固定处理80帧，核心参数，按你的需求设定
    final_result_list = []  # 存放每个分段的最终处理结果
    
    # ✅ 提前生成完整的文本token_ids（和你原代码完全一致，不做任何修改）
    text_list = repeat_list_to_length(["萧凡为主体的常规风格，坐上车","萧凡与群演为主体的常规风格，群演司机踩油门出发","萧凡与收银人员为主体的常规风格，萧凡掏出银行卡","萧凡与工作人员为主体的常规风格，工作人员引入萧凡去VIP室","萧凡与群演为主体的常规风格，萧凡去到网吧","萧凡与群演为主体的常规风格，萧凡围观看游戏","萧凡、范雅柔与群演为主体的常规风格，看见范雅柔用引流之主放技能","萧凡、范雅柔与群演为主体的常规风格，范雅柔击杀了对方","萧凡、范雅柔与群演为主体的常规风格，萧凡面对青发少女","萧凡、范雅柔与群演为主体的常规风格，对方没回话"], num_frames//8)
    # 核心实现逻辑：首尾不变，中间元素逐个复制一次
    token_ids_chunks = []  # 第一步：添加第一个元素，不处理
    for i in range(len(text_list)-1):
        token_ids_chunks.append([text_list[i],text_list[i+1]]) 
    
    for token_ids_chunk in token_ids_chunks:
        z_t_chunk = torch.randn(2, 3, H, W).to(device)
        z_t_chunk = z_t_chunk.repeat(1,3,1,1)
        x = sampler(z_t_chunk, token_ids_chunk, tmaxs=[1000], only_return_x_0=only_return_x, interval=20,**extra_param)
        x=torch.clip(x[:,3:6,::],-1.,1.)
        # x2 = ss_sampler(x, tmaxs=[82,71,64,54,54], start_ss=-4, only_return_x_0=only_return_x, interval=20, **extra_param)
        # x2 = x2 * 0.25 + 0.5
        # save_image(x2, nrow=4, show=False, path=account + '/unsup_rep_learning/submit/generatedv22_video.png', to_grayscale=False)

        for _ in range(3):
            inserted_list = []
            for i in range(x.shape[0] - 1):
                x_i = x[i:i+1, :, :, :]
                x_j = x[i+1:i+2, :, :, :]
                noise = torch.randn_like(x_i)
                inserted_list.extend([x_i, noise, x_j])
            inserted_tensor = torch.cat(inserted_list, dim=0)
            gen_x = inserted_tensor.reshape(-1, 9, H, W)
            gen_x = sampler(gen_x, repeat_list_to_length([""], gen_x.shape[0]), tmaxs=[1000], only_return_x_0=only_return_x, interval=20,text_condition=False, **extra_param)
            gen_x = sampler(gen_x, repeat_list_to_length([""], gen_x.shape[0]), tmaxs=[50,50,50,50,50,50,50,50,50,50,50,50,50,50,50,50,50,50,50,50,50], only_return_x_0=only_return_x, interval=20,text_condition=True, **extra_param)
            
            # ========== 核心新增-将有效张量插入原张量的【1,3,5...奇数位置】 ==========
            x = insert_at_odd_positions(x, gen_x[:, 3:6, :, :])
        x = ss_sampler(x, tmaxs=[82,71,64,54,54], start_ss=-4, only_return_x_0=only_return_x, interval=20, **extra_param)
        # 将当前分段的处理结果加入列表
        final_result_list.append(torch.clip(x,-1.,1.).cpu())
    # ✅✅✅ 拼接所有分段结果：恢复原始总帧数维度，返回格式和原代码完全一致 ✅✅✅
    x = torch.cat(final_result_list, dim=0)
    
    x = x * 0.25 + 0.5
    # tensor_to_video_cv2(x, save_path, fps=8)
    tensor_to_video_imageio(x, save_path, fps=2)

def generate_video2(model, ss_model, scheduler, image_size=32, num_frames=16, timesteps=1000, ddim_steps=200, eta=0.0, save_path="./generated_images", token_seq_len=1000):
    
    model.eval()  # 评估模式
    ss_model.eval()  # 评估模式
    scheduler.eval()
    only_return_x = True
    row_num = 1
    standard_variance = 0.1
    
    # with torch.no_grad():
    sampler = ConditionDDIMSampler(model, betas = scheduler.betas_mag, token_seq_len=token_seq_len).to(device)
    ss_sampler = DDIMSampler(ss_model, betas = scheduler.betas_mag).to(device)
    # base_noise = torch.randn((1, 3, image_size, image_size)).to(device)
    
    # z_ts = [base_noise]
    
    # for i in range(num_frames//30-1):
    #     add_noise = torch.randn((1, 3, image_size, image_size)).to(device)
    #     # noise_variance = standard_variance
        
    #     # scaled_add_noise = add_noise * noise_variance
    #     # base_noise = (base_noise+scaled_add_noise)*1/(1+noise_variance**2)**0.5
    #     # z_ts.append(base_noise)
    #     z_ts.append(add_noise)
    #     # cur_noise = (base_noise * (1-(i+1)/num_frames)**0.5 + add_noise * ((i+1)/num_frames)**0.5)
    #     # z_ts.append(cur_noise)
    # z_t = torch.cat(z_ts,dim=0)
    extra_param = dict(steps=ddim_steps, eta=eta, method="linear")
    # x = sampler(z_t, repeat_list_to_length(["两个二次元高中女生穿着体操服在粉红色背景下跳舞，无字幕，双手抱头","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，准备换下一个动作","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无字幕，托马斯回旋","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，顺时针旋转","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，以左手为支撑","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，准备起跳","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无字幕，空中全身舒展","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，摆出小天鹅姿势","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无字幕，准备倒立动作","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，倒立","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，倒立","两个二次元高中女生穿着体操服在粉红色背景下跳舞，无任何字幕，保持倒立"],z_t.shape[0]), tmaxs=[1000], only_return_x_0=only_return_x, interval=20, interpolate_num=10,**extra_param)
    # x = sampler(z_t, repeat_list_to_length(["两个二次元高中女生穿着体操服在粉红色背景下跳舞，无字幕，双手抱头","无字幕，托马斯回旋","无任何字幕，顺时针旋转","无任何字幕，以左手为支撑","无任何字幕，准备起跳","无字幕，空中全身舒展","无任何字幕，摆出小天鹅姿势","无字幕，准备倒立动作","无任何字幕，倒立","无任何字幕，倒立","无任何字幕，保持倒立"],z_t.shape[0]), tmaxs=[1000], only_return_x_0=only_return_x, interval=20,  interpolate_num=20,**extra_param)
    # x = ss_sampler(x, tmaxs=[27,21,17,12], start_ss=1, only_return_x_0=only_return_x, interval=20, **extra_param)

    #✅✅✅ 分段处理核心配置 + 初始化 ✅✅✅
    chunk_size = 2  # 每次固定处理80帧，核心参数，按你的需求设定
    final_result_list = []  # 存放每个分段的最终处理结果
    
    # ✅ 提前生成完整的文本token_ids（和你原代码完全一致，不做任何修改）
    text_list = repeat_list_to_length(["萧凡为主体的常规风格，无字幕，双手抱头","萧凡为主体的常规风格，托马斯回旋","萧凡为主体的常规风格，顺时针旋转","无任何字幕，萧凡为主体的常规风格","萧凡为主体的常规风格，准备起跳","萧凡为主体的常规风格，空中全身舒展","萧凡为主体的常规风格，摆出小天鹅姿势","萧凡为主体的常规风格，准备倒立动作","萧凡为主体的常规风格，倒立","无任何字幕，倒立","萧凡为主体的常规风格，保持倒立"], num_frames//30)
    # 核心实现逻辑：首尾不变，中间元素逐个复制一次
    token_ids_chunks = []  # 第一步：添加第一个元素，不处理
    for i in range(len(text_list)-1):
        token_ids_chunks.append([text_list[i],text_list[i+1]]) 
    
    for token_ids_chunk in token_ids_chunks:
        z_t_chunk = torch.randn(2, 9, image_size, image_size).to(device)
        x = sampler(z_t_chunk, token_ids_chunk, tmaxs=[1000], only_return_x_0=only_return_x, interval=20,  interpolate_num=30,**extra_param)
        x = ss_sampler(x, tmaxs=[27,21,17,12], start_ss=1, only_return_x_0=only_return_x, interval=20, **extra_param)
        
        # 将当前分段的处理结果加入列表
        final_result_list.append(x.cpu())
    
    # ✅✅✅ 拼接所有分段结果：恢复原始总帧数维度，返回格式和原代码完全一致 ✅✅✅
    x = torch.cat(final_result_list, dim=0)
    
    x = x * 0.25 + 0.5
    # tensor_to_video_cv2(x, save_path, fps=8)
    tensor_to_video_imageio(x, save_path, fps=20)

#sudo apt update && sudo apt install -y libgl1-mesa-glx   sudo pip install opencv-python
def generate_video(model, ss_model, temp_model, scheduler, image_size=32, num_frames=16, timesteps=1000, ddim_steps=200, eta=0.0, save_path="./generated_images", token_seq_len=1000):
    
    model.eval()  # 评估模式
    ss_model.eval()  # 评估模式
    temp_model.eval()  # 评估模式
    scheduler.eval()
    only_return_x = True
    row_num = 1
    standard_variance = 0.005
    fps = 8
    
    with torch.no_grad():
        sampler = ConditionDDIMSampler(model, betas = scheduler.betas_mag, token_seq_len=token_seq_len).to(device)
        temp_sampler = ConditionDDIMSampler(temp_model, betas = scheduler.betas_mag, token_seq_len=token_seq_len).to(device)
        ss_sampler = DDIMSampler(ss_model, betas = scheduler.betas_mag).to(device)
        base_noise = torch.randn((1, 3, image_size, image_size)).to(device)
        extra_param = dict(steps=ddim_steps, eta=eta, method="linear")
        x = sampler(base_noise, ["两个二次元高中女生穿着体操服在粉红色背景下跳舞，无字幕，双手抱头"],tmaxs=[1000], only_return_x_0=only_return_x, interval=20, **extra_param)
        # x = x.repeat_interleave(repeats=fps, dim=0)
        z_ts = [x]
        xs=[]
        for j in range(num_frames//fps):
            add_noise = torch.randn((1, 3, image_size, image_size)).to(device)
            scale = (torch.ones((1,), device=x.device)*(500/fps)).long() 
            motions =  repeat_list_to_length(["无字幕","无字幕，上下踮脚","无字幕，继续水波抖动","无字幕，向右僵尸漫步","无字幕，收脚出脚连续踢腿","无字幕，换边踢脚","无字幕，开始铁板桥","无字幕，衣服套头"],num_frames//fps)
            for i in range(fps):
                # add_noise = torch.randn((1, 3, image_size, image_size)).to(device)
                # add_noise = add_noise.repeat_interleave(repeats=fps, dim=0)
                
                # scaled_add_noise = add_noise * noise_variance
                # base_noise = (base_noise+scaled_add_noise)*1/(1+noise_variance**2)**0.5
                # z_ts.append(base_noise)

                # x2, cur_noise = scheduler.static_forward_diffusion(x, scale, add_noise)
                # x2 = temp_sampler(x2, tmaxs=[(scale).item()], only_return_x_0=only_return_x, interval=20, **extra_param)
                x2, cur_noise = scheduler.static_forward_diffusion(x, scale*(i+1),add_noise)
                if i == 0:
                    x2 = temp_sampler(x2, [motions[j]], tmaxs=[(scale*(i+1)).item()], only_return_x_0=only_return_x, interval=20, **extra_param)
                else:
                    x2 = temp_sampler(x2, ["无字幕，无任何字幕"], tmaxs=[(scale*(i+1)).item()], only_return_x_0=only_return_x, interval=20, **extra_param)
                z_ts.append(x)
            x = x2
            if (j+1) % 5==0 or j == num_frames//fps-1:
                z_t = torch.cat(z_ts,dim=0)
                z_ts = []
                x_result = ss_sampler(z_t, tmaxs=[27,21,17,12], start_ss=1, only_return_x_0=only_return_x, interval=20, **extra_param)
                xs.append(x_result.cpu())
                del x_result, z_t  # 解除GPU张量引用，让GC可回收
                torch.cuda.empty_cache()  # 释放缓存
        x = torch.cat(xs,dim=0)
    x = x * 0.25 + 0.5
    # tensor_to_video_cv2(x, save_path, fps=8)
    tensor_to_video_imageio(x, save_path, fps=20)

def tensor_to_video_cv2(tensor, save_path, fps=8):
    """
    用OpenCV将 (B,3,H,W) 张量转为视频
    :param tensor: 输入PyTorch张量，shape (B,3,H,W)
    :param save_path: 视频保存路径（如 "output.mp4"）
    :param fps: 帧率，默认8
    """
    import cv2
    # 1. 预处理张量为视频帧（RGB格式）
    frames_rgb = preprocess_tensor_to_frames(tensor)
    B, H, W, C = frames_rgb.shape
    
    # 2. 定义视频编码器（MP4格式推荐mp4v/libx264）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 等价于 cv2.VideoWriter_fourcc('m','p','4','v')
    # fourcc = cv2.VideoWriter_fourcc(*'avc1')  # libx264编码器，兼容性更好
    
    # 3. 创建VideoWriter对象
    video_writer = cv2.VideoWriter(
        save_path,
        fourcc,
        fps,
        (W, H)  # 注意：这里是 (宽度, 高度)，与张量 (H,W) 相反
    )
    
    # 4. 逐帧写入视频（OpenCV默认BGR格式，需转换RGB→BGR）
    if not video_writer.isOpened():
        raise RuntimeError(f"无法创建视频写入对象，请检查保存路径：{save_path}")
    
    for i in range(B):
        frame_rgb = frames_rgb[i]
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)  # 关键：通道转换
        video_writer.write(frame_bgr)
    
    # 5. 释放资源
    video_writer.release()
    cv2.destroyAllWindows()
    
    print(f"视频保存成功！路径：{save_path}，总帧数：{B}，时长：{B/fps:.2f}秒")

#sudo pip install imageio imageio-ffmpeg
def tensor_to_video_imageio(tensor, save_path, fps=8):
    """
    用imageio将 (B,3,H,W) 张量转为视频
    :param tensor: 输入PyTorch张量，shape (B,3,H,W)
    :param save_path: 视频保存路径（如 "output.mp4"）
    :param fps: 帧率，默认8
    """
    import imageio
    # 1. 预处理张量为视频帧
    frames = preprocess_tensor_to_frames(tensor)
    
    # 2. 写入视频（编码器libx264，支持.mp4格式，质量高）
    # writer = imageio.get_writer(save_path, fps=fps, codec="libx264", quality=10)
    # 简化写法（自动适配编码器）
    imageio.mimsave(save_path, frames, fps=fps, codec="libx264")
    
    print(f"视频保存成功！路径：{save_path}，总帧数：{len(frames)}，时长：{len(frames)/fps:.2f}秒")

def preprocess_tensor_to_frames(tensor):
    """
    将 (B, 3, H, W) 张量预处理为 (B, H, W, 3) 的 uint8 帧列表/数组
    :param tensor: 输入PyTorch张量，shape (B, 3, H, W)，范围 [-1,1] 或 [0,1]
    :return: frames: numpy数组，shape (B, H, W, 3)，dtype uint8，范围 0~255
    """
    # 1. 若张量在GPU上，先转到CPU
    if tensor.is_cuda:
        tensor = tensor.cpu()
    
    # 2. 转换为numpy数组
    frames_np = tensor.numpy()
    
    # 3. 维度转换：(B, C, H, W) → (B, H, W, C)
    frames_np = np.transpose(frames_np, (0, 2, 3, 1))
    
    # 4. 数据范围映射：[-1,1] → [0,1] → [0,255]（兼容[0,1]输入）
    if np.min(frames_np) < 0:  # 若输入是[-1,1]范围（扩散模型常见输出）
        frames_np = (frames_np + 1.0) / 2.0  # 先映射到[0,1]
    frames_np = (frames_np * 255).astype(np.uint8)  # 映射到0~255，转为uint8
    
    return frames_np
    
def train1(train_loader, model, criterion, optimizer,mean_loss=100):
    model.train()
    train_loss = []
    flag = 0
    for i, (input, target) in enumerate(train_loader):
        if use_cuda:
            input = input.cuda()
            # target = torch.normal(mean=torch.zeros(input.size(0), 128), std=torch.ones(input.size(0), 128)).to(input.device)
            # target = target.cuda()
        x_0 = (input - 0.5) * 2.0  # MNIST默认[0,1] → [-1,1]
            
        # 随机采样时间步t（每个样本一个时间步）
        t = torch.randint(0, scheduler.timesteps, (x_0.shape[0],)).to(device)
        # 前向扩散：生成xt和真实噪声
        xt, noise_true = scheduler.forward_diffusion(x_0, t)
        noise_pred = model(xt, t)
        # 计算损失（核心：预测噪声与真实噪声的MSE）
        loss = criterion(noise_pred, noise_true)
        # 打印进度
        if i % 100 == 0:
            print(f"Batch [{i}/{len(train_loader)}], Loss: {loss.item():.6f}")
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
         
        train_loss.append(loss.item())
    return np.mean(train_loss)

def calculate_tmaxs(train_loader):
    # 初始化：按图像尺寸存储t_hat均值的字典（键=(H,W)，值=该尺寸下所有t_hat均值的列表）
    size_t_hat_means = defaultdict(list)  # 无需手动初始化键，更便捷
    orig_size = 256
    target_size = 8
    down_num = int(np.log2(orig_size / target_size))
    assert orig_size / (2**down_num) == target_size
    for i, (input, _, input1, input2, spacing, basetxt, motiontxt) in enumerate(tqdm(train_loader, desc="Training")):
        if i>100:
            break
        if use_cuda:
            input = input.cuda()
        x_0 = (input - 0.5) * 4.0  # MNIST默认[0,1] → [-1,1]
        x_0_downs = [x_0]
        down_sizes = []
        for _ in range(down_num):
            down_size = x_0_downs[-1].shape[-2:]  # 格式：(H, W)
            down_sizes.append(down_size)
            x_0_down = F.interpolate(
                x_0_downs[-1],
                scale_factor=0.5,  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
            x_0_downs.append(x_0_down)
            
        x_0_ups = [x_0_down]
        for i in range(down_num):
            x_0_up = F.interpolate(
                x_0_downs[-i-1],
                size=down_sizes[-i-1],  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
            x_0_ups.append(x_0_up)
        # ========== 列表逆序（两种方法任选其一） ==========
        # 方法1：切片逆序（推荐，生成新列表，不修改原列表，更安全）
        # x_0_ups_reversed = x_0_ups[::-1]
        
        # 方法2：原地逆序（直接修改原列表，节省内存）
        x_0_ups.reverse()  # 执行后x_0_ups本身就是逆序的
        # 随机采样时间步t（每个样本一个时间步）
        t = torch.randint(0, scheduler.timesteps, (x_0.shape[0],)).to(device)
        # 前向扩散：生成xt和真实噪声
        x_0_ups.pop()
        previous_alphas_cumprod_t=1
        for x_0_down, x_0_up in zip(x_0_downs, x_0_ups):
            # 1. 获取当前图像尺寸（H,W），作为统计的键
            img_size = (x_0_down.shape[2], x_0_down.shape[3])  # 如(256,256)、(128,128)
            each_data_mean_diff = torch.mean(torch.abs(x_0_down - x_0_up),dim=(1,2,3))
            each_data_mean = torch.mean(torch.abs(x_0_down),dim=(1,2,3))
            alphas_cumprod_t = 1/(1+(each_data_mean_diff / each_data_mean)**2)
            with torch.no_grad():
                # t_hat = scheduler.get_t_from_alphas_cumprod(alphas_cumprod_t*previous_alphas_cumprod_t)
                t_hat = scheduler.get_t_from_alphas_cumprod(alphas_cumprod_t)
                # print(t_hat)
                # 计算当前batch下该尺寸的t_hat均值（转float避免整数误差）
                t_hat_batch_mean = t_hat.float().mean().item()
                # 将该均值添加到对应尺寸的列表中
                size_t_hat_means[img_size].append(t_hat_batch_mean)
            previous_alphas_cumprod_t=alphas_cumprod_t


    # 转换字典键为字符串（json不支持tuple键）
    tmaxs_dict = {f"{w}x{h}": {"mean": float(np.mean(v)), "std": float(np.std(v))} for (h,w), v in size_t_hat_means.items()}##, "count": len(v)
    # 2. 初始化一个空列表，用于存储所有均值
    mean_list = []
    
    # 3. 遍历字典的值，提取mean并添加到列表
    for val_dict in tmaxs_dict.values():
        mean_val = val_dict["mean"]  # 提取每个键对应的均值
        mean_list.append(mean_val)   # 存入列表
        # mean_list.insert(0, mean_val)
    return mean_list, tmaxs_dict

def info_nce_contrastive_loss_flat(x0_pred: torch.Tensor, 
                                   noise_true: torch.Tensor, 
                                   temperature: float = 0.1) -> torch.Tensor:
    """
    先将B×C×H×W展平为B×-1，再计算对比学习InfoNCE损失
    正例：x0_pred[i] ↔ noise_true[i]（同批次索引）
    负例：x0_pred[i] ↔ noise_true[j]（j≠i，批次内异索引）
    :param x0_pred: 预测张量，形状(B, C, H, W)
    :param noise_true: 真实噪声张量，形状(B, C, H, W)
    :param temperature: 温度系数，控制相似度区分度，常规0.05~0.5
    :return: 标量张量，批次平均InfoNCE损失（支持梯度反向传播）
    """
    # 1. 核心维度校验：形状完全一致+4维(B,C,H,W)
    assert x0_pred.shape == noise_true.shape, \
        f"张量形状不匹配：{x0_pred.shape} vs {noise_true.shape}"
    assert x0_pred.dim() == 4, \
        f"输入必须为4维(B,C,H,W)，当前x0_pred为{x0_pred.dim()}维"
    B = x0_pred.shape[0]
    # 批次容错：B<2时无负例，返回0损失（避免训练报错）
    if B < 2:
        return torch.tensor(0.0, device=x0_pred.device, requires_grad=True)
    
    # 2. 核心操作：将B×C×H×W展平为B×D（D=C*H*W）
    x0_pred_flat = x0_pred.reshape(B, -1)  # [B, C, H, W] → [B, D]，D=C*H*W
    noise_true_flat = noise_true.reshape(B, -1)  # [B, C, H, W] → [B, D]
    x0_pred_flat = F.normalize(x0_pred_flat, dim=1, p=2)
    noise_true_flat = F.normalize(noise_true_flat, dim=1, p=2)
    
    # 3. 计算全局特征的余弦相似度矩阵 [B, B]（无额外维度聚合，直接计算）
    sim_matrix = F.cosine_similarity(
        x0_pred_flat.unsqueeze(1),  # [B, 1, D] → 广播为[B, B, D]
        noise_true_flat.unsqueeze(0),# [1, B, D] → 广播为[B, B, D]
        dim=2  # 对展平后的特征维D计算余弦相似度，直接得到[B, B]
    )  # 展平后无H/W维，无需mean，一步得到相似度矩阵，计算更高效
    
    # 4. 区分正负例：对角线=正例，非对角线=负例
    pos_sim = torch.diag(sim_matrix)  # [B] → 同索引正例相似度
    # 5. 计算经典InfoNCE损失，加1e-8避免除0
    exp_pos = torch.exp(pos_sim / temperature)  # [B]
    exp_all = torch.exp(sim_matrix / temperature).sum(dim=1)  # [B] → 每个样本的正+负例指数和
    loss_per_sample = -torch.log(exp_pos / (exp_all + 1e-8))  # [B]
    loss = loss_per_sample.mean()  # 批次平均损失
    
    return loss
    
def train4model(train_loader, model, ssmodel, tempmodel, criterion, optimizer, mean_loss=100, progress = 1,tmaxs = [12,17,21,27]):
    # 关键：初始化字典，存储每个t的损失列表（key=t值，value=该t对应的所有样本损失）
    t_loss_dict = defaultdict(list)
    model.train()
    train_loss = []
    # 初始化：按图像尺寸存储t_hat均值的字典（键=(H,W)，值=该尺寸下所有t_hat均值的列表）
    size_t_hat_means = defaultdict(list)  # 无需手动初始化键，更便捷
    orig_size = 256
    target_size = 9
    target_size_w = 16
    down_num = int(np.log2(orig_size / target_size_w))
    assert orig_size / (2**down_num) == target_size_w
    for i, (input, cinput,input1, input2, spacing, basetxt, motiontxt) in enumerate(tqdm(train_loader, desc="Training")):
    # for i, (input, target) in enumerate(train_loader):
        if use_cuda:
            input = input.cuda()
            input1 = input1.cuda()
            input2 = input2.cuda()
            basetxt = basetxt.cuda()
            unconditiontxt = torch.zeros_like(basetxt)
        x_0 = (input - 0.5) * 4.0  
        x_1 = (input1 - 0.5) * 4.0  
        x_2 = (input2 - 0.5) * 4.0  
        img_size = (target_size, target_size_w)  # 如(256,256)、(128,128)
        target_size_x0 = x_0
        # target_size_x0 = F.interpolate(
        #         x_0,
        #         size=(target_size,target_size_w),  
        #         mode="bilinear",  # 插值方式：双线性（适合图片，保留细节） nearest
        #         align_corners=False  # 避免边缘像素失真，默认False即可
        #     )
        # target_size_x1 = F.interpolate(
        #         x_0,
        #         size=(target_size,target_size_w),  
        #         mode="bilinear",  # 插值方式：双线性（适合图片，保留细节） nearest
        #         align_corners=False  # 避免边缘像素失真，默认False即可
        #     )
        # target_size_x2 = F.interpolate(
        #         x_2,
        #         size=(target_size,target_size_w),  
        #         mode="bilinear",  # 插值方式：双线性（适合图片，保留细节） nearest
        #         align_corners=False  # 避免边缘像素失真，默认False即可
        #     )
        t = torch.randint(0, scheduler.timesteps, (x_0.shape[0],)).to(device)
        # t2 = torch.randint(800, 1000, (x_0.shape[0],)).to(device)
        # t2=torch.full((x_0.shape[0],),999,dtype=torch.long).to(device)
        with torch.no_grad():
            xt, sym_xt, noise_true = scheduler.sym_forward_diffusion(target_size_x0, t)#x_0_downs[down_num]
            # pair_xt, noise_true_pie,pair_noise_true = scheduler.pair_forward_diffusion(target_size_x0, target_size_x2, t2)#x_0_downs[down_num]
            
            # xt1, noise_true2 = scheduler.forward_diffusion(target_size_x1, t)#x_0_downs[down_num]
            # xt2, noise_true3 = scheduler.forward_diffusion(target_size_x2, t)#x_0_downs[down_num]
            # xt1_next = scheduler.forward_diffusion_w_noise(xt1, t, target_size_x2)#x_0_downs[down_num]
            # xt1_prev = scheduler.forward_diffusion_w_noise(xt1, t, target_size_x1)#x_0_downs[down_num]
            # x123 = torch.cat([xt1_prev,xt1,xt1_next],dim=1)
        noise_pred = model(xt.repeat(1,3,1,1), basetxt, t)
        sym_noise_pred = model(sym_xt.repeat(1,3,1,1), basetxt, t)
        # noise_pred_pie = model(pair_xt.repeat(1,3,1,1), basetxt, t2)
        # pair_noise_pred = model(pair_xt.repeat(1,3,1,1), basetxt, t2)
        # noise_pred2 = model(x123, unconditiontxt, t)
        x0_pred = tempmodel(basetxt)

        sample_loss = criterion(noise_pred[:,3:6,:,:], noise_true).mean(dim=[1,2,3])
        sample_loss += criterion(sym_noise_pred[:,3:6,:,:], -noise_true).mean(dim=[1,2,3])
        # sample_loss += criterion(noise_pred_pair[:,3:6,:,:], noise_true_pair).mean(dim=[1,2,3])
        # sample_loss += criterion(noise_pred2[:,3:6,:,:], noise_true2).mean(dim=[1,2,3])
        # sample_loss += criterion(x0_pred, target_size_x0).mean(dim=[1,2,3])
        # sample_loss += criterion(noise_pred_pie[:,3:6,:,:], noise_true_pie).mean(dim=[1,2,3])
        # sample_loss += criterion(pair_noise_pred[:,3:6,:,:], pair_noise_true).mean(dim=[1,2,3])
        clamp_betas = torch.abs(scheduler.betas)
        beta_t = clamp_betas[t]  # scheduler.betas是[1000]张量，索引t([B])得到[B]
        dm_loss = (sample_loss * (beta_t/torch.mean(clamp_betas))).mean()+info_nce_contrastive_loss_flat(x0_pred, xt, temperature=0.1)
        train_loss.append(dm_loss.item())
    
        optimizer.zero_grad()
        dm_loss.backward()
        optimizer.step()
        # 计算总平均损失（与原返回值一致）
    total_avg_loss = np.mean(train_loss) if train_loss else 0.0
    # 转换字典键为字符串（json不支持tuple键）
    save_dict = {"1": 1}
    return total_avg_loss, save_dict

def train(train_loader, model, ssmodel, tempmodel, criterion, optimizer, mean_loss=100, progress = 1,tmaxs = [12,17,21,27]):
    # 关键：初始化字典，存储每个t的损失列表（key=t值，value=该t对应的所有样本损失）
    t_loss_dict = defaultdict(list)
    model.train()
    ssmodel.train()
    tempmodel.train()
    train_loss = []
    # 初始化：按图像尺寸存储t_hat均值的字典（键=(H,W)，值=该尺寸下所有t_hat均值的列表）
    size_t_hat_means = defaultdict(list)  # 无需手动初始化键，更便捷
    orig_size = 256
    target_size = 4
    target_size_w = 8
    down_num = int(np.log2(orig_size / target_size_w))
    assert orig_size / (2**down_num) == target_size_w
    for i, (input, cinput,input1, input2, spacing, basetxt, motiontxt) in enumerate(tqdm(train_loader, desc="Training")):
    # for i, (input, target) in enumerate(train_loader):
        if use_cuda:
            input = input.cuda()
            cinput = cinput.cuda()
            input1 = input1.cuda()
            input2 = input2.cuda()
            spacing = spacing.to(device=input2.device, dtype=torch.float32).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            basetxt = basetxt.cuda()
            unconditiontxt = torch.zeros_like(basetxt)
            motiontxt = motiontxt.cuda()
            # target = torch.normal(mean=torch.zeros(input.size(0), 128), std=torch.ones(input.size(0), 128)).to(input.device)
            # target = target.cuda()
        x_0 = (input - 0.5) * 4.0  
        cx_0 = (cinput - 0.5) * 4.0  
        x_1 = (input1 - 0.5) * 4.0  
        x_2 = (input2 - 0.5) * 4.0  
        # x_0 = x_0.repeat(1,3,1,1)
        x_0_downs = [x_0]
        cx_0_downs = [cx_0]
        down_sizes=[]
        for _ in range(down_num):
            down_size = x_0_downs[-1].shape[-2:]  # 格式：(H, W)
            down_sizes.append(down_size)
            x_0_down = F.interpolate(
                x_0_downs[-1],
                scale_factor=0.5,  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
            x_0_downs.append(x_0_down)
        x_0_ups = [x_0_down]
        for i in range(down_num):
            x_0_up = F.interpolate(
                x_0_downs[-i-1],
                size=down_sizes[-i-1],  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
            x_0_ups.append(x_0_up)
        for _ in range(down_num):
            cx_0_down = F.interpolate(
                cx_0_downs[-1],
                scale_factor=0.5,  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
            cx_0_downs.append(cx_0_down)
        cx_0_ups = [cx_0_down]
        for i in range(down_num):
            cx_0_up = F.interpolate(
                cx_0_downs[-i-1],
                size=down_sizes[-i-1],  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
            cx_0_ups.append(cx_0_up)
        # ========== 列表逆序（两种方法任选其一） ==========
        # 方法1：切片逆序（推荐，生成新列表，不修改原列表，更安全）
        # x_0_ups_reversed = x_0_ups[::-1]
        
        # 方法2：原地逆序（直接修改原列表，节省内存）
        x_0_ups.reverse()  # 执行后x_0_ups本身就是逆序的
        cx_0_ups.reverse()  # 执行后x_0_ups本身就是逆序的
        # 随机采样时间步t（每个样本一个时间步）左闭右开
        t = torch.randint(0, scheduler.timesteps, (x_0.shape[0],)).to(device)
        # t2 = torch.randint(800, 1000, (x_0.shape[0],)).to(device)
        t2=torch.full((x_0.shape[0],),999,dtype=torch.long).to(device)
        # t = torch.randint(0, max(int(scheduler.timesteps * progress), 1), (x_0.shape[0],)).to(device)
        # 前向扩散：生成xt和真实噪声
        x_0_ups.pop()
        cx_0_ups.pop()
        cx_0_downs.pop()
        img_size = (target_size, target_size_w)  # 如(256,256)、(128,128)
        target_size_x1 = F.interpolate(
                x_1,
                size=(target_size,target_size_w),  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节） nearest
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
        target_size_x2 = F.interpolate(
                x_2,
                size=(target_size,target_size_w),  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节） nearest
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
        
        with torch.no_grad():  # 采样/前向扩散的固定部分禁用梯度（仅betas保留梯度）
            # 前向扩散（生成xt/noise_true，无梯度依赖）
            xt, sym_xt, noise_true = scheduler.sym_forward_diffusion(x_0_downs[down_num], t)#x_0_downs[down_num]
            # pair_xt, noise_true_pie,pair_noise_true = scheduler.pair_forward_diffusion(x_0_downs[down_num], target_size_x2, t2)#x_0_downs[down_num]
            # xt_pair, noise_true_pair = scheduler.forward_diffusion(x_0_downs[down_num], t2)#x_0_downs[down_num]
            xt1, noise_true2 = scheduler.forward_diffusion(target_size_x1, t)#x_0_downs[down_num]
            xt2, noise_true3 = scheduler.forward_diffusion(target_size_x2, t)#x_0_downs[down_num]
            xt1_next = scheduler.forward_diffusion_w_noise(xt1, t, target_size_x2)#x_0_downs[down_num]
            xt1_prev = scheduler.forward_diffusion_w_noise(xt1, t, x_0_downs.pop())#x_0_downs[down_num]
            
            # x12 = torch.cat([x_0_downs.pop(),xt2.repeat(1,2,1,1)],dim=1)
            x123 = torch.cat([xt1_prev,xt1,xt1_next],dim=1)
            # noise_true2 = scheduler.get_noise(target_size_input2,xt,t)
            # noise = torch.randn_like(target_size_input2).to(device)
            # xt_pair, noise_true2 = scheduler.static_forward_diffusion(target_size_input2, t,noise_true*(1-spacing)+noise*spacing)
            # xt_pair, noise_true2 = scheduler.forward_diffusion(x_0_downs.pop(), (400*spacing).long())
            
            # xt, xt_pair, noise_true = scheduler.pair_forward_diffusion(x_0_downs.pop(), target_size_input2, t)
            # t_hat = torch.full((spacing.shape[0],), 100, device=spacing.device, dtype=torch.long)
            # xt_pair, noise_true2 = scheduler.condition_forward_diffusion(target_size_input2,x_0_downs.pop(), (100*spacing).long()+1,t_hat)
        # x0_pred = tempmodel(basetxt)
        # res_noise_pred = model(x0_pred.repeat(1,3,1,1), basetxt,t2)
        noise_pred = model(xt.repeat(1,3,1,1), basetxt, t)
        sym_noise_pred = model(sym_xt.repeat(1,3,1,1), basetxt, t)
        # pair_noise_pred = model(pair_xt.repeat(1,3,1,1), basetxt, t2)
        # noise_pred_pie = model(pair_xt.repeat(1,3,1,1), basetxt, t2)
        # noise_pred_pair = model(xt_pair.repeat(1,3,1,1), basetxt, t)
        # noise_pred3 = model(x12, motiontxt, t)
        noise_pred2 = model(x123, unconditiontxt, t)
        # noise_pred2 = model(xt_pair, basetxt, t)
        # noise_pred2 = model(xt_pair, blanktxt, t)
        # with torch.no_grad():
        #     condition_noise_pred = model(xt, basetxt, t)
        #     xt2 = scheduler.forward_diffusion_w_noise(x_0_downs.pop(), t-1, (2**0.5)*condition_noise_pred-noise_pred)
        # # noise_pred2 = tempmodel(xt_pair, motiontxt, t)
        # 计算损失（核心：预测噪声与真实噪声的MSE）
        # criterion.reduction = 'none'  # 输出形状[B, C, H, W]
        sample_loss = criterion(noise_pred[:,3:6,:,:], noise_true).mean(dim=[1,2,3])
        sample_loss += criterion(sym_noise_pred[:,3:6,:,:], -noise_true).mean(dim=[1,2,3])
        # sample_loss += criterion(noise_pred_pair[:,3:6,:,:], noise_true_pair).mean(dim=[1,2,3])
        sample_loss += criterion(noise_pred2[:,3:6,:,:], noise_true2).mean(dim=[1,2,3])
        # sample_loss += criterion(res_noise_pred[:,3:6,:,:], scheduler.get_noise(x_0_downs.pop(),x0_pred,t2).detach()).mean(dim=[1,2,3])
        # sample_loss += criterion(pair_noise_pred[:,3:6,:,:], pair_noise_true).mean(dim=[1,2,3])
        # sample_loss += criterion(noise_pred_pie[:,3:6,:,:], noise_true_pie).mean(dim=[1,2,3])
        # sample_loss += criterion(noise_pred3[:,3:6,:,:], noise_true3).mean(dim=[1,2,3])
        
        # sample_loss += criterion(model(xt2, unconditiontxt, t-1), model(xt2, basetxt, t-1)).mean(dim=[1,2,3])
        # sample_loss += criterion(noise_pred2, noise_true2).mean(dim=[1,2,3])
        # criterion.reduction = original_reduction  # 恢复原reduction模式

        clamp_betas = torch.abs(scheduler.betas)
        beta_t = clamp_betas[t]  # scheduler.betas是[1000]张量，索引t([B])得到[B]
        weighted_per_sample_loss = sample_loss * (beta_t/torch.mean(clamp_betas))#+criterion(x0_pred, x_0_downs.pop()).mean()
        # print("loss:",torch.mean(weighted_per_sample_loss))

        # for k,(x_0_down, x_0_up) in enumerate(zip(x_0_downs, x_0_ups)):
        for k,(x_0_down, x_0_up,cx_0_down, cx_0_up) in enumerate(zip(x_0_downs, x_0_ups,cx_0_downs, cx_0_ups)):
            # 1. 获取当前图像尺寸（H,W），作为统计的键
            img_size = (x_0_down.shape[2], x_0_down.shape[3])  # 如(256,256)、(128,128)
            # print(f"尺寸{img_size} - diff: {each_data_mean_diff.mean().item():.6f}, mean: {each_data_mean.mean().item():.6f}, alpha: {alphas_cumprod_t.mean().item():.6f}")
            with torch.no_grad():
                t_hat = torch.full((x_0_down.shape[0],), tmaxs[k], device=x_0_down.device, dtype=torch.long)
                # t_hat = torch.full((x_0_down.shape[0],), new_tmaxs[k+1]-new_tmaxs[k], device=x_0_down.device, dtype=torch.long)
                # t_min = torch.full((x_0_down.shape[0],), new_tmaxs[k], device=x_0_down.device, dtype=torch.long)
                t_hat_batch_mean = tmaxs[k]
                # 将该均值添加到对应尺寸的列表中
                size_t_hat_means[img_size].append(t_hat_batch_mean)
                rand_float = torch.rand_like(t_hat, dtype=torch.float32)
                # 步骤2：缩放为[0, t_max]的浮点数 → 取整得到整数
                # rand_t = (rand_float * t_hat+t_min).long() + 1
                rand_t = (rand_float * t_hat).long() + 1
                xt, sym_xt, noise_true = scheduler.sym_condition_forward_diffusion(x_0_down, x_0_up, rand_t, t_hat)
                cxt, sym_cxt, cnoise_true = scheduler.sym_condition_forward_diffusion(cx_0_down, cx_0_up, rand_t, t_hat)
                # xt, noise_true = scheduler.condition_forward_diffusion(x_0_down, x_0_up, rand_t, t_min,t_hat+t_min)
            # if not torch.isfinite(noise_true).all():
            #     print(f"493尺寸{img_size} - diff: {each_data_mean_diff.mean().item():.6f}, mean: {each_data_mean.mean().item():.6f}, alpha: {alphas_cumprod_t.mean().item():.6f}")
            #     raise Exception
            noise_pred = ssmodel(xt, rand_t)
            sym_noise_pred = ssmodel(sym_xt, rand_t)
            cnoise_pred = ssmodel(cxt, rand_t)
            sym_cnoise_pred = ssmodel(sym_cxt, rand_t)
            sample_loss = criterion(noise_pred, noise_true).mean(dim=[1,2,3])
            sample_loss += criterion(sym_noise_pred, -noise_true).mean(dim=[1,2,3])
            sample_loss += criterion(cnoise_pred, cnoise_true).mean(dim=[1,2,3])
            sample_loss += criterion(sym_cnoise_pred, -cnoise_true).mean(dim=[1,2,3])
    
            beta_t = clamp_betas[rand_t]  # scheduler.betas是[1000]张量，索引t([B])得到[B]
            weighted_per_sample_loss += sample_loss * (beta_t/torch.mean(clamp_betas))
            # print("img_size:",img_size,"loss:",torch.mean(weighted_per_sample_loss))
        # 单样本损失：对通道/空间维度求平均，得到[B]形状的每个样本损失
        # sample_loss = sample_loss.mean(dim=[1,2,3])  # [B]

        # # 提取每个样本t对应的β_t → [B]
        # clamp_betas = torch.abs(scheduler.betas)
        # beta_t = clamp_betas[t]  # scheduler.betas是[1000]张量，索引t([B])得到[B]
        # # gather要求索引维度匹配：先扩展betas为[1, 1000]，t扩展为[B, 1]
        # # beta_t = torch.gather(
        # #     scheduler.betas.unsqueeze(0),  # [1, 1000]
        # #     dim=1,
        # #     index=t.unsqueeze(1)         # [B, 1]
        # # ).squeeze(1)  # [B] （与原beta_t形状一致，且梯度可回传）
        
        # # 用β_t加权每个样本的损失 → [B]
        # weighted_per_sample_loss = sample_loss * (beta_t/torch.mean(clamp_betas))
        
        # 核心修改2：按t分组存储损失
        # 遍历当前batch的每个样本的t和对应损失
        for idx in range(x_0.shape[0]):
            t_val = t[idx].item()  # 样本的时间步值（整数）
            loss_val = sample_loss[idx].item()  # 该样本的损失值
            t_loss_dict[t_val].append(loss_val)
        
        # 计算当前batch的平均损失（与原逻辑一致）
        # batch_loss = sample_loss.mean()
        batch_loss = weighted_per_sample_loss.mean()
        train_loss.append(batch_loss.item())
        # # 打印进度
        # if i % 100 == 0:
        #     print(f"Batch [{i}/{len(train_loader)}], Loss: {train_loss.item():.6f}")
        
        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()
        # print("beta 150:",scheduler.betas[150].grad, "beta grad means:",torch.mean(torch.abs(scheduler.betas.grad)).item())
    print("beta 150:",scheduler.betas[150].item(), "beta 500:",scheduler.betas[500].item(), "beta 800:",scheduler.betas[800].item(), "beta sum:",torch.sum(scheduler.betas).item())
    # 步骤1：计算每个t的平均损失
    t_avg_loss = {}
    betas_detach = scheduler.betas.detach()
    beta_sum = torch.mean(torch.abs(betas_detach))
    for t_val in t_loss_dict:
        # t_avg_loss[t_val] = scheduler.betas.detach()[t_val]*np.mean(t_loss_dict[t_val])
        t_avg_loss[t_val] = (betas_detach[t_val]/beta_sum)*np.mean(t_loss_dict[t_val])
    
    # 步骤2：找出平均损失最高的t及对应值
    if t_avg_loss:  # 避免空字典（无数据）
        # max_t = max(t_avg_loss, key=t_avg_loss.get)
        # max_loss = t_avg_loss[max_t]
        # # 输出结果（可自定义打印格式）
        # print("\n========== 各时间步t的平均损失统计 ==========")
        # print(f"平均损失最高的时间步: t={max_t}, 平均损失值={max_loss:.6f}")
        # 可选：打印前5个高损失t（便于分析）
        sorted_t = sorted(t_avg_loss.items(), key=lambda x: x[1], reverse=True)[:5]
        print("前5个高损失时间步：")
        for t_val, loss_val in sorted_t:
            print(f"t={t_val}, 平均损失={loss_val:.6f}")
    else:
        print("警告：未统计到任何时间步的损失！")
    
    # 计算总平均损失（与原返回值一致）
    total_avg_loss = np.mean(train_loss) if train_loss else 0.0
    # 转换字典键为字符串（json不支持tuple键）
    save_dict = {f"{w}x{h}": {"mean": float(np.mean(v)), "std": float(np.std(v))} for (h,w), v in size_t_hat_means.items()}##, "count": len(v)
    return total_avg_loss, save_dict

    
def train2(train_loader, model, criterion, optimizer, mean_loss=100, progress = 1):
    model.train()
    train_loss = []
    flag = 0
    
    # ========== 1. 初始化计时相关变量 ==========
    # 存储各关键步骤的耗时列表（单位：秒）
    step_times = {
        "batch_total": [],       # 每个batch总耗时
        "data_prep": [],         # 数据预处理（cuda+归一化）耗时
        "t_sampling": [],        # 时间步t采样耗时
        "forward_diffusion": [], # 前向扩散耗时
        "model_pred": [],        # 模型预测噪声耗时
        "loss_calc": [],         # 损失计算（含加权）耗时
        "backward": [],          # 反向传播耗时
        "optimizer_step": []     # 优化器更新耗时
    }
    
    # ========== 2. 训练循环（带计时） ==========
    for i, (input, target) in enumerate(tqdm(train_loader, desc="Training")):
        # 记录batch开始时间（同步GPU，避免异步计时不准）
        if use_cuda:
            torch.cuda.synchronize()  # 等待GPU完成之前的操作
        batch_start = time.time()

        # ---------- 步骤1：数据预处理（cuda + 归一化） ----------
        prep_start = time.time()
        if use_cuda:
            input = input.cuda()
        x_0 = (input - 0.5) * 2.0  # MNIST [0,1] → [-1,1]
        prep_end = time.time()
        step_times["data_prep"].append(prep_end - prep_start)

        # ---------- 步骤2：采样时间步t ----------
        t_start = time.time()
        t = torch.randint(0, scheduler.timesteps, (x_0.shape[0],)).to(device)
        # t = torch.randint(0, max(int(scheduler.timesteps * progress), 1), (x_0.shape[0],)).to(device)
        t_end = time.time()
        step_times["t_sampling"].append(t_end - t_start)

        # ---------- 步骤3：前向扩散（生成xt和真实噪声） ----------
        fd_start = time.time()
        with torch.no_grad():
            xt, noise_true = scheduler.forward_diffusion(x_0, t)
        # 同步GPU（前向扩散可能涉及GPU操作）
        if use_cuda:
            torch.cuda.synchronize()
        fd_end = time.time()
        step_times["forward_diffusion"].append(fd_end - fd_start)

        # ---------- 步骤4：模型预测噪声 ----------
        pred_start = time.time()
        noise_pred = model(xt, t)
        # 同步GPU（模型前向传播是核心GPU操作）
        if use_cuda:
            torch.cuda.synchronize()
        pred_end = time.time()
        step_times["model_pred"].append(pred_end - pred_start)

        # ---------- 步骤5：损失计算（含加权） ----------
        loss_start = time.time()
        sample_loss = criterion(noise_pred, noise_true)
        sample_loss = sample_loss.mean(dim=[1,2,3])  # [B]

        # β_t加权损失
        clamp_betas = torch.abs(scheduler.betas)
        beta_t = clamp_betas[t]
        weighted_per_sample_loss = sample_loss * (beta_t/torch.mean(clamp_betas))

        # 按t分组存储损失
        for idx in range(x_0.shape[0]):
            t_val = t[idx].item()
            loss_val = sample_loss[idx].item()
            t_loss_dict[t_val].append(loss_val)

        batch_loss = weighted_per_sample_loss.mean()
        train_loss.append(batch_loss.item())
        loss_end = time.time()
        step_times["loss_calc"].append(loss_end - loss_start)

        # ---------- 步骤6：反向传播 ----------
        backward_start = time.time()
        optimizer.zero_grad()
        batch_loss.backward()
        # 同步GPU（反向传播是GPU密集型操作）
        if use_cuda:
            torch.cuda.synchronize()
        backward_end = time.time()
        step_times["backward"].append(backward_end - backward_start)

        # ---------- 步骤7：优化器更新 ----------
        opt_start = time.time()
        optimizer.step()
        # 同步GPU（优化器更新涉及参数更新）
        if use_cuda:
            torch.cuda.synchronize()
        opt_end = time.time()
        step_times["optimizer_step"].append(opt_end - opt_start)

        # ---------- 记录batch总耗时 ----------
        batch_end = time.time()
        step_times["batch_total"].append(batch_end - batch_start)

        # ---------- 实时显示关键耗时（可选，tqdm进度条） ----------
        # 每10个batch更新一次进度条的附加信息，避免刷屏
        if i % 10 == 0:
            tqdm.write(
                f"Batch [{i}/{len(train_loader)}] | "
                f"总耗时: {step_times['batch_total'][-1]:.4f}s | "
                f"data_prep: {step_times['data_prep'][-1]:.4f}s | "
                f"t_sampling: {step_times['t_sampling'][-1]:.4f}s | "
                f"forward_diffusion: {step_times['forward_diffusion'][-1]:.4f}s | "
                f"模型预测: {step_times['model_pred'][-1]:.4f}s | "
                f"loss_calc: {step_times['loss_calc'][-1]:.4f}s | "
                f"optimizer_step: {step_times['optimizer_step'][-1]:.4f}s | "
                f"反向传播: {step_times['backward'][-1]:.4f}s"
            )
            # 也可以用tqdm的set_postfix：
            # pbar.set_postfix({
            #     "Total": f"{step_times['batch_total'][-1]:.4f}s",
            #     "Pred": f"{step_times['model_pred'][-1]:.4f}s",
            #     "Backward": f"{step_times['backward'][-1]:.4f}s"
            # })

    # ========== 3. 训练结束：统计各步骤平均耗时 ==========
    print("\n========== 各步骤平均耗时统计（单位：秒） ==========")
    for step_name, times in step_times.items():
        if times:  # 避免空列表
            avg_time = np.mean(times)
            std_time = np.std(times)
            print(f"{step_name:15s} | 平均: {avg_time:.4f} ± {std_time:.4f}s | 最大: {np.max(times):.4f}s | 最小: {np.min(times):.4f}s")

    # ========== 原有的打印逻辑 ==========
    print("beta 150:",scheduler.betas[150].item(), 
          "beta 500:",scheduler.betas[500].item(), 
          "beta 800:",scheduler.betas[800].item(), 
          "beta sum:",torch.sum(scheduler.betas).item())
    
    # 步骤1：计算每个t的平均损失
    t_avg_loss = {}
    betas_detach = scheduler.betas.detach()
    beta_sum = torch.mean(torch.abs(betas_detach))
    for t_val in t_loss_dict:
        t_avg_loss[t_val] = (betas_detach[t_val]/beta_sum)*np.mean(t_loss_dict[t_val])
    
    # 步骤2：找出平均损失最高的t及对应值
    if t_avg_loss:
        sorted_t = sorted(t_avg_loss.items(), key=lambda x: x[1], reverse=True)[:5]
        print("前5个高损失时间步：")
        for t_val, loss_val in sorted_t:
            print(f"t={t_val}, 平均损失={loss_val:.6f}")
    else:
        print("警告：未统计到任何时间步的损失！")
    
    # 计算总平均损失
    total_avg_loss = np.mean(train_loss) if train_loss else 0.0
    return total_avg_loss

def test_cuda():
    # 返回当前设备索引
    print(torch.cuda.current_device())
    # 返回GPU的数量
    print(torch.cuda.device_count())
    # 返回gpu名字，设备索引默认从0开始
    print(torch.cuda.get_device_name(0))
    # cuda是否可用
    print(torch.cuda.is_available())


def adjust_learning_rate(optimizer, epoch):
    cur_lr = lr
    cur_lr *= 0.5 * (1. + math.cos(math.pi * epoch / epoch_num))
    for param_group in optimizer.param_groups:
        param_group['lr'] = cur_lr

def save_generated_images(images_tensor, save_path="./generated_images"):
    """
    将生成的张量图像保存为PNG文件
    Args:
        images_tensor: 生成的图像张量 [num_samples, 1, H, W]
        save_path: 保存路径
    """
    # 创建保存目录（如果不存在）
    os.makedirs(save_path, exist_ok=True)
    
    # 将张量从GPU移到CPU，并转换为numpy数组
    images_np = images_tensor.cpu().numpy()
    
    # 遍历每个生成的图像
    for idx, img in enumerate(images_np):
        # 去除通道维度（[1, H, W] → [H, W]），并转换为0-255的uint8格式
        # img = img.squeeze(0)  # 去掉通道维
        # img = (img * 255).astype(np.uint8)  # 从[0,1]映射到[0,255]
        # # 转换为PIL图像并保存
        # pil_img = Image.fromarray(img, mode="L")  # "L"表示灰度图（MNIST类数据）
        # 彩色图像保存修改
        img = img.transpose(1,2,0)  # [C,H,W] → [H,W,C]
        img = (img * 255).astype(np.uint8)
        pil_img = Image.fromarray(img, mode="RGB")
        
        img_save_path = os.path.join(save_path, f"generated_img_{idx+1}.png")
        pil_img.save(img_save_path)
        print(f"图像 {idx+1} 已保存至: {img_save_path}")

if __name__ == '__main__':
    # 初始化噪声调度器
    scheduler = LinearNoiseScheduler(timesteps=1000)
    # 初始化UNet模型
    t2imodel = TextToImageModel(output_size=(4,8),token_seq_len=token_seq_len).to(device)
    model = ConditionUNet(in_channels=9, out_channels=9, token_seq_len=token_seq_len).to(device)
    ss_model = UNet(in_channels=3, out_channels=3).to(device)
    # temp_model = ConditionUNet(token_seq_len=token_seq_len).to(device)

    # model = UNetforMNIST().to(device)
    print(f"模型参数总量: {sum(p.numel() for p in model.parameters()):,}")
    model.load_state_dict(torch.load(account + '/unsup_rep_learning/model/model_yzmissdumb_unet_ssanimationv27_weightloss_adasldn_batch16_500e_lr0.005_seed0.pth'),strict=True)
    ss_model.load_state_dict(torch.load(account + '/unsup_rep_learning/model/ssmodel_yzmissdumb_unet_ssanimationv27_weightloss_adasldn_batch16_500e_lr0.005_seed0.pth'),strict=True)
    t2imodel.load_state_dict(torch.load(account + '/unsup_rep_learning/model/t2imodel_yzmissdumb_unet_ssanimationv27_weightloss_adasldn_batch16_500e_lr0.005_seed0.pth'),strict=True)
    scheduler.resume()
    # for param in model.parameters():
    #     param.requires_grad = False
    #     break
    # get_feature("../asset/dataset/imagenet10/val/n01440764/ILSVRC2012_val_00000293.JPEG",
    #             model, ['layer3','1','conv2'], norm=True)
    # model.load_state_dict(torch.load(account + '/asset/common_model/resnet18-5c106cde.pth'))
    # # #torch.load('../asset/deepbit/model/model_flower17_disc_resnet18_no_disc_diff3_nomulti.mdl')
    # # model.load_state_dict(torch.load(account + '/discConv/model/model_cifar10_regular_base_res18_l2pen0_batch128_size32_150e.pth'))
    # # get_feature(account + "/asset/dataset/17flowers/jpg/0/image_0001.jpg", model, ['layer2','1','conv2'], norm=False)
    # get_grad_heatmap(account + "/asset/dataset/17flowers/jpg/3/image_0314.jpg", model, target_class=None,save_path=account + '/adapoly_optimizer/submit/',
    #             label='%s_%s_%s_batch%d_%de_lr%f_seed%d' % (dataset_name,model_name, opt_name, batch_size, epoch_num, lr,seed)) #imagenet10r/val/n02909870/ILSVRC2012_val_00049238.JPEG 17flowers/jpg/0/image_0040.jpg
    # get_guidedgrad_heatmap(account + "/asset/dataset/17flowers/jpg/3/image_0314.jpg", model, target_class=None,save_path=account + '/adapoly_optimizer/submit/',
    #             label='%s_%s_%s_batch%d_%de_lr%f_seed%d' % (dataset_name,model_name, opt_name, batch_size, epoch_num, lr,seed)) #OpenImages/train/03c7gz/33af4d41ba6bf2d0.jpg

    # transforms_test = transforms.Compose([transforms.Resize((32, 32)),transforms.ToTensor(),transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2471, 0.2435, 0.2616])])#,NoiseInput()
    # train_data = CIFAR10(account + '/asset/dataset/cifar10/', train=True, transform=transforms_test)
    # train_loader = torch.utils.data.DataLoader(train_data, batch_size=1, shuffle=False)
    # ['layer3','1','bn2','bn']
    # get_influence(train_loader,model,nn.CrossEntropyLoss(),target_layer=None)
    # get_avg_grad_feat(train_loader,model,nn.CrossEntropyLoss(),target_layer=['layer2','0','conv1'])
    # get_feat(train_loader,model,target_layer=['layer2','0'])
    # get_avg_feature(train_loader,model,target_layer=['layer4','0','conv1'])
    # get_avg_output(train_loader,model)
    # cal_sim_norm_model(model.cuda().state_dict(), a,account + '/adapoly_optimizer/submit/sim_cifar10_res18vconv13x3_sgdfilter001_batch256_200e_lr0.5_seed0')# model.cuda().state_dict()
    # record_param_name(model.state_dict(),account + '/adapoly_optimizer/submit/name_%s' % model_name,['running','num'])
    
    
    # # 执行采样并保存图像
    generated_images = ddim_sample(
        model=model,
        ss_model=ss_model,
        temp_model=model,
        scheduler=scheduler,
        image_size=(4,8),  
        num_samples=8,
        ddim_steps=1000,
        eta=0.0,
        save_path=account + '/unsup_rep_learning/submit/generatedv26c_mulimg_50e.png',
        token_seq_len=token_seq_len
    )
    # generated_images = ddim_sample4(
    #     model=model,
    #     ss_model=ss_model,
    #     scheduler=scheduler,
    #     image_size=16,  
    #     num_samples=16,
    #     ddim_steps=1000,
    #     eta=0.0,
    #     save_path=account + '/unsup_rep_learning/submit/generatedv20_consmulimg_50e.png',
    #     token_seq_len=token_seq_len
    # )
    # generate_video3(
    #     model=model,
    #     ss_model=ss_model,
    #     scheduler=scheduler,
    #     image_size=16,  
    #     num_frames=80,
    #     ddim_steps=1000,
    #     eta=0.0,
    #     save_path=account + '/unsup_rep_learning/submit/generatedv25_video.mp4',
    #     token_seq_len=token_seq_len
    # )
    # generate_video(
    #     model=model,
    #     ss_model=ss_model,
    #     temp_model=model,
    #     scheduler=scheduler,
    #     image_size=16,  
    #     num_frames=300,
    #     ddim_steps=1000,
    #     eta=0.0,
    #     save_path=account + '/unsup_rep_learning/submit/generatedv18_mulimg_50e.mp4',
    #     token_seq_len=token_seq_len
    # )
    raise Exception
    test_cuda()

    # logger = Visualizer(['train loss', 'test loss', 'acc', 'acc5'], 2, log_path=account + '/unsup_rep_learning/log/',
    logger = Visualizer(['train loss'], 1, log_path=account + '/unsup_rep_learning/log/',
     name="dm260127",
     label='%s_%s_%s_batch%d_%de_lr%s_seed%d' % (dataset_name,model_name, opt_name, batch_size, epoch_num, lr,seed)) # Flower17_expblock_resnet_sup
    # model = torch.load('/bixl_ms/simclr/model/model_cifar10_64_esimbin2.mdl')
    # model.load_state_dict(torch.load(account + '/discConv/model/model_flower17_res18_l2pen0001_batch16.pth'))
    
    # criterion = nn.CrossEntropyLoss()
    # criterion = nn.MSELoss()  # 损失函数：预测噪声与真实噪声的MSE
    criterion = nn.MSELoss(reduction = 'none')  # 损失函数：预测噪声与真实噪声的MSE
    # criterion = ContrastiveLoss(16)
    # optimizer = torch.optim.Adam(model.parameters(), lr, weight_decay=0)#1e-6
    optimizer = Adam_s_ldn([
    {"params": model.parameters(), "lr": lr},  # 模型参数学习率
    {"params": ss_model.parameters(), "lr": lr},
    {"params": t2imodel.parameters(), "lr": lr}
    ], lr, weight_decay=0)#1e-6
    # optimizer = torch.optim.SGD(model.parameters(), lr, weight_decay=0)#1e-6
    # optimizer = Adam(model.parameters(), lr, weight_decay=0)#1e-6
    # optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr, momentum=0.9,
    #                             weight_decay=0.0005)
    best_loss = 10000.0
    # optimizer = SGD_one_click(model.parameters(), lr, weight_decay=0,betas=(0.99,0.999))#1e-6 0.0001
    # scheduler =  torch.optim.lr_scheduler.MultiStepLR(optimizer,[300,350],gamma=0.1)#120,160
    # t1 rotate15
    transforms_c = transforms.Compose([
        # transforms.RandomResizedCrop(256),
        # transforms.RandomCrop(32,random.randint(0, 16)),
        # transforms.RandomCrop(32,4),
        # transforms.RandomHorizontalFlip(),
        # transforms.RandomGrayscale(p=0.2),
        # transforms.RandomRotation(30),
        transforms.ToTensor(),
        # # resizedpad(random.randint(114, 166)*0.01),
        # transforms.RandomRotation(random.randint(0,180)),#15 45
        # blockshuffle(random.randint(1,5)),
        transforms.Resize((144, 256)),
        # transforms.Normalize([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
        # transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2471, 0.2435, 0.2616]),
        # NoiseInput()
        # transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
    ])
    ctransforms = transforms.Compose([
        # transforms.Resize((32, 32)),
        # transforms.RandomGrayscale(p=0.2),
        transforms.RandomResizedCrop((144,256)),
        transforms.RandomRotation(30),
        # transforms.ToTensor(),
        # NoiseInput()
        # transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2471, 0.2435, 0.2616]),
        # transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
        # transforms.Normalize([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
    ])
    # if use_cuda:
        # model = model.cuda()
    # train_data = CustomDatasetDivByFile(account + '/adapoly_optimizer/assets/custdataset1', train=True, transform=transforms_c)#7 4 15 11 6 2 1 3 10 5 0 16 9 12 8 13 14
    # test_data = CustomDatasetDivByFile(account + '/adapoly_optimizer/assets/custdataset1', train=False, transform=transforms_test)#7 4 15 11 6 2 1 3 10 5 0 16 9 12 8 13 14
    # train_data = OpenImage100Pair(account + '/asset/dataset/OpenImages/', train=True, transform=transforms_c)
    # test_data = OpenImage100Pair(account + '/asset/dataset/OpenImages/', train=False, transform=transforms_test)
    # train_data = Text2VideoDataset(account + '/unsup_rep_learning/data/yz_miss_dumb/frames256_144', account + '/unsup_rep_learning/data/yz_miss_dumb/labels.csv', max_time=1, token_seq_len=token_seq_len, transform=transforms_c)
    train_data = Text2VideoDataset(bin_path=account + '/unsup_rep_learning/data/yz_miss_dumb/frames256_144.bin', csv_path=account + '/unsup_rep_learning/data/yz_miss_dumb/labels.csv', max_time=1, token_seq_len=token_seq_len, transform=transforms_c,ctransform=ctransforms)
    # train_data = CIFAR10SimPair(account + '/adam_optimizer/data/cifar10_data', train=True, transform=transforms_c)#7 4 15 11 6 2 1 3 10 5 0 16 9 12 8 13 14
    # test_data = CIFAR10SimPair(account + '/adam_optimizer/data/cifar10_data', train=False, transform=transforms_test)
    # test_data = CustomDatasetDivByFile(account + '/nn_property/adv_sample1', train=False, transform=transforms_test,prefix=account + '/nn_property/adv_sample1/val/')
    # test_data = CusImgPair(account + '/adapoly_optimizer/adv_sample2', train=False, transform=transforms_test)
    # test_data = CusImgPair(account + '/asset/dataset/adv_imagenet1000/data', train=False, transform=transforms_test)
    # train_data = CIFAR100(account + '/assets/dataset', train=True, transform=transforms_c)
    # test_data = CIFAR100(account + '/assets/dataset', train=False, transform=transforms_test)
    # train_data = Flower17Pair(account + '/asset/dataset/17flowers/jpg', train=True, transform=transforms_c)
    # test_data = Flower17Pair(account + '/asset/dataset/17flowers/jpg', train=False, transform=transforms_test)
    # train_data = Food101(root = account + "/assets/dataset/food101/food-101", split = "train")
    # test_data = Food101(root = account + "/assets/dataset/food101/food-101", split = "test")

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=nThreads, prefetch_factor=2)# 预加载数据，减少阻塞
    # test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=nThreads)
    # train_cov_loader = torch.utils.data.DataLoader(train_data, batch_size=2048, shuffle=False)
    train_loss=100.
    tmaxs, ss_tmax = calculate_tmaxs(train_loader)
    logger.write_other_log(str(ss_tmax))
    print(str(ss_tmax))
    # tmaxs = [27,21,17,12]
    for epoch in range(epoch_num):
        train_loss,ss_tmax = train(train_loader, model, ss_model, t2imodel, criterion, optimizer,train_loss, tmaxs=tmaxs)
        print(str(ss_tmax),"timestep:"+str(scheduler.timesteps))
        # scheduler.squeeze_timestep()
        # optimizer.epoch_step(train_loss)
        if (epoch+1) % 1 == 0:
            # acc, acc5, test_loss = predict(test_loader, model)
            torch.save(model.state_dict(), account + '/unsup_rep_learning/model/model_%s_%s_%s_batch%d_%de_lr%s_seed%d.pth' % (dataset_name, model_name, opt_name, batch_size, epoch_num, lr, seed))
            torch.save(ss_model.state_dict(), account + '/unsup_rep_learning/model/ssmodel_%s_%s_%s_batch%d_%de_lr%s_seed%d.pth' % (dataset_name, model_name, opt_name, batch_size, epoch_num, lr, seed))
            torch.save(t2imodel.state_dict(), account + '/unsup_rep_learning/model/t2imodel_%s_%s_%s_batch%d_%de_lr%s_seed%d.pth' % (dataset_name, model_name, opt_name, batch_size, epoch_num, lr, seed))
        # torch.save(model.state_dict(), account + '/adapoly_optimizer/model/model_%s_%s_%s_batch%d_%de_lr%f_seed0.pth' % (dataset_name, model_name, opt_name, batch_size, epoch_num, lr))
        # logger.record([train_loss, test_loss, acc.item(), acc5.item()])
        logger.record([train_loss])
        logger.log()
        logger.write_log()
        # logger.write_other_log(str(ss_tmax))
        logger.write_other_log(str(ss_tmax)+" timestep:"+str(scheduler.timesteps))
        # scheduler.step()
    # acc, acc5, test_loss = predict(test_loader, model)
    # raise Exception()
    logger.save_data()
    logger.plot_loss()
    if server_mode:
        pass
        torch.save(model.state_dict(), account + '/unsup_rep_learning/model/model_%s_%s_%s_batch%d_%de_lr%s_seed%d.pth' % (dataset_name, model_name, opt_name, batch_size, epoch_num, lr, seed))
        # torch.save(model, account + '/simclr/model/model_flower17_discrete.mdl')
        # pd.DataFrame().to_csv(account + '/simclr/submit/' + ('fl17acc_%.5f' % (acc)))
        # mAPs.to_csv('/bixl_ms/deepbit/submit/' + str(mAP))
    else:
        torch.save(model.state_dict(), '../asset/deepbit/model/model_flower17_nusu_nol2pen_batch2.pth')
        # torch.save(model, '../asset/deepbit/model/model_flower17_diff_same_output.mdl')
        print('mAP:', acc)
