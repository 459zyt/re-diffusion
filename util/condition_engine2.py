import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 全局镜像源，优先走国内镜像
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'  # 关闭遥测，避免额外请求
from typing import Tuple
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from transformers import AutoTokenizer

def extract(v, i, shape):
    """
    Get the i-th number in v, and the shape of v is mostly (T, ), the shape of i is mostly (batch_size, ).
    equal to [v[index] for index in i]
    """
    out = torch.gather(v, index=i, dim=0)
    out = out.to(device=i.device, dtype=torch.float32)

    # reshape to (batch_size, 1, 1, 1, 1, ...) for broadcasting purposes.
    out = out.view([i.shape[0]] + [1] * (len(shape) - 1))
    return out


class GaussianDiffusionTrainer(nn.Module):
    def __init__(self, model: nn.Module, beta: Tuple[int, int], T: int):
        super().__init__()
        self.model = model
        self.T = T

        # generate T steps of beta
        self.register_buffer("beta_t", torch.linspace(*beta, T, dtype=torch.float32))

        # calculate the cumulative product of $\alpha$ , named $\bar{\alpha_t}$ in paper
        alpha_t = 1.0 - self.beta_t
        alpha_t_bar = torch.cumprod(alpha_t, dim=0)

        # calculate and store two coefficient of $q(x_t | x_0)$
        self.register_buffer("signal_rate", torch.sqrt(alpha_t_bar))
        self.register_buffer("noise_rate", torch.sqrt(1.0 - alpha_t_bar))

    def forward(self, x_0):
        # get a random training step $t \sim Uniform({1, ..., T})$
        t = torch.randint(self.T, size=(x_0.shape[0],), device=x_0.device)

        # generate $\epsilon \sim N(0, 1)$
        epsilon = torch.randn_like(x_0)

        # predict the noise added from $x_{t-1}$ to $x_t$
        x_t = (extract(self.signal_rate, t, x_0.shape) * x_0 +
               extract(self.noise_rate, t, x_0.shape) * epsilon)
        epsilon_theta = self.model(x_t, t)

        # get the gradient
        loss = F.mse_loss(epsilon_theta, epsilon, reduction="none")
        loss = torch.sum(loss)
        return loss


class DDPMSampler(nn.Module):
    def __init__(self, model: nn.Module, beta: Tuple[int, int], T: int,img_shape=(256,256)):
        super().__init__()
        self.model = model
        self.T = T
        self.img_shape = img_shape

        # generate T steps of beta
        self.register_buffer("beta_t", torch.linspace(*beta, T, dtype=torch.float32))

        # calculate the cumulative product of $\alpha$ , named $\bar{\alpha_t}$ in paper
        alpha_t = 1.0 - self.beta_t
        alpha_t_bar = torch.cumprod(alpha_t, dim=0)
        alpha_t_bar_prev = F.pad(alpha_t_bar[:-1], (1, 0), value=1.0)

        self.register_buffer("coeff_1", torch.sqrt(1.0 / alpha_t))
        self.register_buffer("coeff_2", self.coeff_1 * (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_t_bar))
        self.register_buffer("posterior_variance", self.beta_t * (1.0 - alpha_t_bar_prev) / (1.0 - alpha_t_bar))

    @torch.no_grad()
    def cal_mean_variance(self, x_t, t):
        """
        Calculate the mean and variance for $q(x_{t-1} | x_t, x_0)$
        """
        epsilon_theta = self.model(x_t, t)
        mean = extract(self.coeff_1, t, x_t.shape) * x_t - extract(self.coeff_2, t, x_t.shape) * epsilon_theta

        # var is a constant
        var = extract(self.posterior_variance, t, x_t.shape)

        return mean, var

    @torch.no_grad()
    def sample_one_step(self, x_t, time_step: int):
        """
        Calculate $x_{t-1}$ according to $x_t$
        """
        t = torch.full((x_t.shape[0],), time_step, device=x_t.device, dtype=torch.long)
        mean, var = self.cal_mean_variance(x_t, t)

        z = torch.randn_like(x_t) if time_step > 0 else 0
        x_t_minus_one = mean + torch.sqrt(var) * z

        if torch.isnan(x_t_minus_one).int().sum() != 0:
            raise ValueError("nan in tensor!")

        return x_t_minus_one

    @torch.no_grad()
    def forward(self, x_t, only_return_x_0: bool = True, interval: int = 1, **kwargs):
        """
        Parameters:
            x_t: Standard Gaussian noise. A tensor with shape (batch_size, channels, height, width).
            only_return_x_0: Determines whether the image is saved during the sampling process. if True,
                intermediate pictures are not saved, and only return the final result $x_0$.
            interval: This parameter is valid only when `only_return_x_0 = False`. Decide the interval at which
                to save the intermediate process pictures.
                $x_t$ and $x_0$ will be included, no matter what the value of `interval` is.
            kwargs: no meaning, just for compatibility.

        Returns:
            if `only_return_x_0 = True`, will return a tensor with shape (batch_size, channels, height, width),
            otherwise, return a tensor with shape (batch_size, sample, channels, height, width),
            include intermediate pictures.
        """
        x = [x_t]
        with tqdm(reversed(range(self.T)), colour="#6565b5", total=self.T) as sampling_steps:
            for time_step in sampling_steps:
                x_t = self.sample_one_step(x_t, time_step)

                if not only_return_x_0 and ((self.T - time_step) % interval == 0 or time_step == 0):
                    x.append(torch.clip(x_t, -1.0, 1.0))

                sampling_steps.set_postfix(ordered_dict={"step": time_step + 1, "sample": len(x)})

        if only_return_x_0:
            return x_t  # [batch_size, channels, height, width]
        return torch.stack(x, dim=1)  # [batch_size, sample, channels, height, width]


class ConditionDDIMSampler(nn.Module):
    def __init__(self, model, beta: Tuple[int, int] = None, T: int = 1000, betas = None,embed_model_name="bert-base-chinese",token_seq_len=250):
        super().__init__()
        self.model = model
        self.T = T
        self.tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
        self.token_seq_len = token_seq_len
        if betas == None:
            # generate T steps of beta
            beta_t = torch.linspace(*beta, T, dtype=torch.float32)
        else:
            beta_t = betas
        # calculate the cumulative product of $\alpha$ , named $\bar{\alpha_t}$ in paper
        alpha_t = 1.0 - beta_t
        self.register_buffer("alpha_t_bar", torch.cumprod(alpha_t, dim=0))
        # self.register_buffer("strength", torch.cat([torch.linspace(0.5, 1., 400, dtype=torch.float32),torch.ones(600, dtype=torch.float32)],dim=0))
    
    @torch.no_grad()
    def sample_one_step(self, x_t, txt, time_step: int, prev_time_step: int, eta: float):
        t = torch.full((x_t.shape[0],), time_step, device=x_t.device, dtype=torch.long)
        prev_t = torch.full((x_t.shape[0],), prev_time_step, device=x_t.device, dtype=torch.long)

        # get current and previous alpha_cumprod
        alpha_t = extract(self.alpha_t_bar, t, x_t.shape)
        # strength_t = extract(self.strength, t, x_t.shape)
        alpha_t_prev = extract(self.alpha_t_bar, prev_t, x_t.shape)
        # strength_t_prev = extract(self.strength, prev_t, x_t.shape)
        
        # predict noise using model
        epsilon_theta_t = self.model(x_t, txt, t)

        # calculate x_{t-1}
        sigma_t = eta * torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev))
        epsilon_t = torch.randn_like(x_t)
        x_t_minus_one = (
                torch.sqrt(alpha_t_prev / alpha_t) * x_t +
                (torch.sqrt(1 - alpha_t_prev - sigma_t ** 2) - torch.sqrt(
                    (alpha_t_prev * (1 - alpha_t)) / alpha_t)) * epsilon_theta_t +
                sigma_t * epsilon_t
        )
        # x_t_minus_one = (
        #         (alpha_t_prev / alpha_t) * x_t +
        #         (torch.sqrt(alpha_t_prev - alpha_t_prev**2) -
        #             (alpha_t_prev * torch.sqrt((1 - alpha_t) / alpha_t))) * epsilon_theta_t
        # )
        # x_t_minus_one = (
        #         (strength_t_prev/strength_t)*torch.sqrt(alpha_t_prev / alpha_t) * x_t +
        #         (strength_t_prev*torch.sqrt(1 - alpha_t_prev) - (
        #             (alpha_t_prev * torch.sqrt(alpha_t_prev - alpha_t_prev**2)) / alpha_t)) * epsilon_theta_t
        # )
        # x_t_minus_one = (
        #         (strength_t_prev / strength_t)*torch.sqrt(alpha_t_prev / alpha_t) * x_t +
        #         strength_t_prev*(torch.sqrt(1 - alpha_t_prev) - torch.sqrt(
        #             (alpha_t_prev * (1 - alpha_t)) / alpha_t)) * epsilon_theta_t
        # )
        return x_t_minus_one

    @torch.no_grad()
    def forward(self, x_t, text: list, tmaxs: list = [999,32,27,24,19], start_ss=0, steps: int = 1, method="linear", eta=0.0,
                only_return_x_0: bool = True, interval: int = 1, supersolution_num = 3):
        x = [x_t]
        # 分词+Padding/truncation（核心步骤）
        tokenized = self.tokenizer(
            text,
            padding="max_length",    # 填充到max_length
            truncation=True,         # 超过max_length则截断
            max_length=self.token_seq_len,  # 目标长度
            return_tensors="pt",     # 返回torch张量
            add_special_tokens=True  # 包含CLS/SEP等特殊token（可选，根据需求关闭）
        )
        token_ids = tokenized["input_ids"].squeeze(0).to(x_t.device)
        # 校验维度：确保至少2维（兼容batch_size=1和>1）
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)  # 兜底：1维→2维
        if not only_return_x_0:
            x = [F.interpolate(x_t,
                                    size=(256,256),  
                                    mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                                    align_corners=False  # 避免边缘像素失真，默认False即可
                                )]
        for k, tmax in enumerate(tmaxs):
            # 生成反向时间步序列：tmax → 0
            # print("k:",tmax," ")
            tmax -= 1
            if start_ss+k == 0:
                a = tmaxs[0] // steps
                a = a if a>0 else 1
                # print(a)
                time_steps = np.arange(tmax, -1, -a)  # [tmax, tmax-1, ..., 0]
            else:
                a = tmaxs[0] // steps
                a = a if a>0 else 1
                time_steps = np.arange(tmax, -1, -a)
                x_t = F.interpolate(
                x_t,
                scale_factor=2,  
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                align_corners=False  # 避免边缘像素失真，默认False即可
            )
            with tqdm(time_steps, colour="#6565b5", total=len(time_steps)) as sampling_steps:
                for i, t in enumerate(sampling_steps):
                    t_prev = time_steps[i+1] if i+1 < len(time_steps) else 0
                    x_t = self.sample_one_step(x_t, token_ids, t, t_prev, eta)
                    if not only_return_x_0 and ((steps - i) % interval == 0 or i == 0):
                        x.append(F.interpolate(torch.clip(x_t, -1.0, 1.0),
                                    size=(256,256),  
                                    mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                                    align_corners=False  # 避免边缘像素失真，默认False即可
                                ))
                        # x.append(torch.clip(x_t, -1.0, 1.0))
    
                    sampling_steps.set_postfix(ordered_dict={"step": i + 1, "sample": len(x)})

        if only_return_x_0:
            return x_t  # [batch_size, channels, height, width]
        return torch.stack(x, dim=1)  # [batch_size, sample, channels, height, width]
