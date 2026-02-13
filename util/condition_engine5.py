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
    def __init__(self, model: nn.Module, beta: Tuple[int, int], T: int):
        super().__init__()
        self.model = model
        self.T = T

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
    def __init__(self, model, beta: Tuple[int, int] = None, T: int = 1000, betas = None,embed_model_name="bert-base-chinese",token_seq_len=250,  img_shape=(256,256)):
        super().__init__()
        self.model = model
        self.T = T
        self.img_shape = img_shape
        self.tokenizer = AutoTokenizer.from_pretrained('/home/wangjzh/unsup_rep_learning/bert-base-chinese')
        
        # self.tokenizer.save_pretrained("../bert-base-chinese")
        self.token_seq_len = token_seq_len
        if betas == None:
            # generate T steps of beta
            beta_t = torch.linspace(*beta, T, dtype=torch.float32)
        else:
            beta_t = betas
        # calculate the cumulative product of $\alpha$ , named $\bar{\alpha_t}$ in paper
        alpha_t = 1.0 - beta_t
        self.register_buffer("alpha_t_bar", torch.cumprod(alpha_t, dim=0))


    # @torch.no_grad()
    def algin_epsilon_with_txt(self, x_t, txt, time_step: int, itr_num1=200, itr_num2=200, lr=0.1):
        # import random
        t = torch.full((x_t.shape[0],), time_step, device=x_t.device, dtype=torch.long)
        prev_t = torch.full((x_t.shape[0],), time_step-1, device=x_t.device, dtype=torch.long)
        uncondition = torch.zeros_like(txt)

        pbar = tqdm(range(itr_num1), desc="Sampling Iter", dynamic_ncols=True, leave=True)
        # ===================== 新增：初始化最小值+对应迭代次数 =====================
        min_mean_diff = float('inf')  # 初始化最小值为无穷大，保证第一次值一定能替换
        min_corresponding_iter = 0    # 记录最小值对应的迭代次数
        init_x_t = x_t.clone().detach()
        mse_loss_fn = torch.nn.MSELoss()
        adam_m = torch.zeros_like(x_t, dtype=torch.float32, device=x_t.device)
        adam_v = torch.zeros_like(x_t, dtype=torch.float32, device=x_t.device)
        # ==========================================================================
        eps_alpha = torch.linspace(lr, 1e-1*lr, steps=itr_num2).float().to(x_t.device)    # 单次更新步长，越小越稳定，越大收敛越快
        mu = 0.9              # 动量系数，MI-FGSM核心，固定0.9即可
        target_loss = 1e-6     # 收敛目标：MSE损失 < 1e-6
        beta1 = 0.9
        beta2 = 0.99
        # ✅ 2. MI-FGSM核心：开启x_t梯度计算 + 初始化动量 + 迭代更新x_t直到MSE<1e-6
        # x_t = x_t.clone().requires_grad_(True)  # 必须开启梯度，才能对x_t求导更新
        momentum = torch.zeros_like(x_t)  # 初始化动量张量，和x_t同形状/设备
        current_mse_loss = float('inf')
        result = x_t
        for step, _ in enumerate(pbar):
            condition_epsilon = self.model(x_t, txt, t)
            uncondition_epsilon = self.model(x_t, uncondition, t)
            mean_diff = torch.sqrt(torch.mean((condition_epsilon - uncondition_epsilon)**2,dim=(1,2,3)))
            current_mean = torch.mean(mean_diff).item()
            diff = (condition_epsilon)
            # ================ ✅ 方差=1的归一化（关键代码） ================
            # 计算diff在[C,H,W]维度的均值和标准差，keepdim=True保证维度对齐
            diff_mean = torch.mean(diff, dim=(1,2,3), keepdim=True)
            diff_std = torch.std(diff, dim=(1,2,3), keepdim=True)
            # 归一化：方差=1，均值=0；加1e-8防止除以0报错（扩散模型必加防坑）
            diff_norm = (diff - diff_mean) / (diff_std + 1e-8)
            # 赋值给x_t，完成核心需求
            x_t.data = (diff_norm.data[:,3:6,:,:]).repeat(1,3,1,1)
            # ===================== 判断并更新最小值+对应迭代次数 =====================
            if current_mean < min_mean_diff:
                min_mean_diff = current_mean       # 更新为更小的均值
                min_corresponding_iter = step + 1  # 迭代次数从【1】开始计数，更符合阅读习惯（step从0开始）
                result = x_t
            # =============================================================================
        x_t = result.clone().requires_grad_(True)  # 必须开启梯度，才能对x_t求导更新
        pbar = tqdm(range(itr_num2), desc="Sampling Iter", dynamic_ncols=True, leave=True)
        for step, _ in enumerate(pbar):
            # time_step = random.randint(900, 1000)
            # t = torch.full((x_t.shape[0],), time_step, device=x_t.device, dtype=torch.long)
            # prev_t = torch.full((x_t.shape[0],), time_step-1, device=x_t.device, dtype=torch.long)
            # diff_mean = torch.mean(x_t, dim=(1,2,3), keepdim=True)
            # diff_std = torch.std(x_t, dim=(1,2,3), keepdim=True)
            diff_std = torch.sqrt(torch.mean(x_t**2, dim=(1,2,3), keepdim=True))
            # x_t_norm = (x_t - diff_mean) / (diff_std + 1e-8)
            x_t_norm = (x_t) / (diff_std + 1e-8)
            condition_epsilon = self.model(x_t_norm, txt, t)
            uncondition_epsilon = self.model(x_t_norm, uncondition, t)
            # 新增两行验证代码
            # print("condition_epsilon requires_grad:", condition_epsilon.requires_grad) # 输出：False
            # print("condition_epsilon grad_fn:", condition_epsilon.grad_fn) # 输出：None
            
            mse_loss = 1000*mse_loss_fn(condition_epsilon[:,3:6,:,:], uncondition_epsilon[:,3:6,:,:])
            mse_loss.backward()
            # grad_norm = torch.norm(x_t.grad, p=2, dim=(1,2,3), keepdim=True) + 1e-8
            # normalized_grad = x_t.grad / grad_norm
            # 1. Adam一阶矩更新：m = β1*m + (1-β1)*grad (动量累积，平滑梯度)
            adam_m = beta1 * adam_m + (1 - beta1) * x_t.grad
            # 2. Adam二阶矩更新：v = β2*v + (1-β2)*grad² (梯度平方累积，自适应幅度)
            adam_v = beta2 * adam_v + (1 - beta2) * x_t.grad ** 2
            
            # 3. Adam偏差修正：解决初始阶段m/v趋近于0的偏差问题，必须加！
            m_hat = adam_m / (1 - beta1**(step + 1))
            v_hat = adam_v / (1 - beta2**(step + 1))
            
            # 4. 核心更新x_t：自适应梯度更新，无需符号/手动归一化，Adam自动完成！
            x_t.data = (x_t.data - eps_alpha[step] * m_hat / (torch.sqrt(v_hat)+1e-6))[:,3:6,:,:].repeat(1,3,1,1)
            # MI-FGSM关键3：累积梯度动量（核心区别于普通FGSM）
            # momentum = mu * momentum + normalized_grad
            
            # # MI-FGSM关键4：用动量梯度更新x_t（符号梯度，保证更新方向最优）
            # x_t.data = x_t.data - eps_alpha[step] * torch.sign(momentum)
            x_t.grad.zero_()
            # mean_diff = torch.sqrt(torch.mean((condition_epsilon - uncondition_epsilon)**2,dim=(1,2,3)))
            # current_mean = torch.mean(mean_diff).item()
            # diff = (condition_epsilon)
            # # ================ ✅ 方差=1的归一化（关键代码） ================
            # # 计算diff在[C,H,W]维度的均值和标准差，keepdim=True保证维度对齐
            # diff_mean = torch.mean(diff, dim=(1,2,3), keepdim=True)
            # diff_std = torch.std(diff, dim=(1,2,3), keepdim=True)
            # # 归一化：方差=1，均值=0；加1e-8防止除以0报错（扩散模型必加防坑）
            # diff_norm = (diff - diff_mean) / (diff_std + 1e-8)
            # # 赋值给x_t，完成核心需求
            # x_t = diff_norm
            # # ===================== 判断并更新最小值+对应迭代次数 =====================
            # if current_mean < min_mean_diff:
            #     min_mean_diff = current_mean       # 更新为更小的均值
            #     min_corresponding_iter = step + 1  # 迭代次数从【1】开始计数，更符合阅读习惯（step从0开始）
            #     result = x_t
            # # =============================================================================
            if mse_loss < current_mse_loss:
                current_mse_loss = mse_loss
                min_corresponding_iter = step + 1
                result = x_t_norm.clone().detach()
            # # 进度条实时显示：当前值 + 历史最小值 + 最小值对应迭代次数，超实用！
            pbar.set_postfix({
                "Cur Mean": f"{mse_loss.item():.6f}",
                "Min Mean": f"{current_mse_loss.item():.6f}",
                "Min Iter": min_corresponding_iter
            })
        
        # ===================== 计算【初始x_t → 最终result】的改变量平均值 =====================
        # 计算初始张量与最优结果的差值
        x_change = result - init_x_t
        # 按你mean_diff的计算逻辑：dim=(1,2,3)计算每张图的均方根，再求batch均值，数值含义完全一致
        change_mean = torch.sqrt(torch.mean(x_change**2, dim=(1,2,3)))
        avg_change = torch.mean(change_mean).item()
        # ==========================================================================================
        
        # 原有打印 + 新增改变量打印，双信息输出，醒目清晰
        print(f"\n✅ 迭代完成 | Mean_Diff 最小值 = {min_mean_diff:.6f} | 对应迭代次数 = {min_corresponding_iter}/{itr_num2}")
        print(f"📊 初始x_t → 最终result 张量改变量的平均值 = {avg_change:.6f}")
        
        return result
    
    @torch.no_grad()
    def sample_one_step(self, x_t, txt, time_step: int, prev_time_step: int, eta: float, batch_size: int = 40):
        t = torch.full((x_t.shape[0],), time_step, device=x_t.device, dtype=torch.long)
        prev_t = torch.full((x_t.shape[0],), prev_time_step, device=x_t.device, dtype=torch.long)

        # get current and previous alpha_cumprod
        alpha_t = extract(self.alpha_t_bar, t, x_t.shape)
        # strength_t = extract(self.strength, t, x_t.shape)
        alpha_t_prev = extract(self.alpha_t_bar, prev_t, x_t.shape)
        # strength_t_prev = extract(self.strength, prev_t, x_t.shape)
        # if time_step>=999:
        #     unconditiontxt = torch.zeros_like(txt)
        #     x_t = (2**0.5)*self.model(x_t, txt, t)-self.model(x_t, unconditiontxt, t)
        # ✅✅✅ 分批计算核心代码 - 开始 ✅✅✅
        total_samples = x_t.shape[0]  # 获取总样本数
        x_t_minus_one_list = []       # 存放每个子批次的计算结果
        
        # 关键：对 x_t/txt/t/alpha_t/alpha_t_prev 按batch维度切分，所有张量同步切分，一一对应
        # x_t_chunks = torch.split(x_t, batch_size, dim=0)
        # txt_chunks = torch.split(txt, batch_size, dim=0)
        # t_chunks = torch.split(t, batch_size, dim=0)
        # alpha_t_chunks = torch.split(alpha_t, batch_size, dim=0)
        # alpha_t_prev_chunks = torch.split(alpha_t_prev, batch_size, dim=0)

        # for x_t_batch, txt_batch, t_batch, a_t, a_t_prev in zip(x_t_chunks, txt_chunks, t_chunks, alpha_t_chunks, alpha_t_prev_chunks):
        #     # 1. 子批次推理：模型只处理小批次张量，显存暴降
        #     epsilon_theta_t = self.model(x_t_batch, txt_batch, t_batch)
            
        #     # 2. 子批次计算DDIM的x_{t-1}，你的原公式完全保留，一字未改
        #     sigma_t = eta * torch.sqrt((1 - a_t_prev) / (1 - a_t) * (1 - a_t / a_t_prev))
        #     epsilon_t = torch.randn_like(x_t_batch)
        #     x_t_minus_one_batch = (
        #             torch.sqrt(a_t_prev / a_t) * x_t_batch +
        #             (torch.sqrt(1 - a_t_prev - sigma_t ** 2) - torch.sqrt(
        #                 (a_t_prev * (1 - a_t)) / a_t)) * epsilon_theta_t +
        #             sigma_t * epsilon_t
        #     )
        #     # 3. 将子批次结果加入列表
        #     x_t_minus_one_list.append(x_t_minus_one_batch)
    
        # # 4. 拼接所有子批次结果，恢复原张量形状，返回值和原函数完全一致
        # x_t_minus_one = torch.cat(x_t_minus_one_list, dim=0)
        # # predict noise using model
        epsilon_theta_t = self.model(x_t, txt, t)
        # if time_step == 999:
        #     self.norm=(torch.sqrt(alpha_t*(1 - alpha_t_prev)/ alpha_t_prev) - torch.sqrt(1 - alpha_t))
        # weight = (torch.sqrt(alpha_t*(1 - alpha_t_prev)/ alpha_t_prev) - torch.sqrt(1 - alpha_t))/self.norm
        # self.ema = (0.9-weight) * self.ema + 0.1*epsilon_theta_t*weight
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
        return x_t_minus_one[:,3:6,:,:]

    @torch.no_grad()
    def sample_one_step_aux(self, x_t, x_init, time_step: int):
        t = torch.full((x_t.shape[0],), time_step, device=x_t.device, dtype=torch.long)

        # get current and previous alpha_cumprod
        alpha_t = extract(self.alpha_t_bar, t, x_t.shape)
                
        
        # calculate x_{t-1}
        x_aux = torch.sqrt(alpha_t) * x_init + torch.sqrt(1-alpha_t)* x_t.repeat(1,3,1,1)
        return torch.cat([x_aux[:,:3,:,:],x_t,x_aux[:,6:,:,:]],dim=1)
        
    @torch.no_grad()
    def interpolate_xt_adjacent(self, x_t, N):
        """
        对x_t相邻噪声做线性渐变插值，[B,3,H,W] → [B*N,3,H,W]
        :param x_t: 原始噪声张量 [B,3,H,W] cuda/float
        :param N: 插值数量，相邻噪声之间生成N个渐变样本（N-1次插值）
        :return: 插值后的噪声张量 [B*N,3,H,W]
        """
        B, C, H, W = x_t.shape
        interp_xt_list = []
        # 生成0→1的N个插值权重，实现平滑渐变
        weights = torch.linspace(0.0, 1.0, steps=N, device=x_t.device, dtype=x_t.dtype)
        
        for i in range(B):
            x_curr = x_t[i:i+1]  # 当前样本 [1,3,H,W]
            # 相邻样本：最后一个样本用自身，避免越界
            x_next = x_t[i+1:i+2] if i < B-1 else x_curr
            # 对相邻噪声做线性插值：生成N个渐变样本
            for w in weights:
                interp_x = x_curr * (1 - w) + x_next * w
                interp_xt_list.append(interp_x)
        # 拼接成 [B*N,3,H,W]
        x_t_interp = torch.cat(interp_xt_list, dim=0)
        return x_t_interp
    
    # @torch.no_grad()
    def forward(self, x_t, text: list, tmaxs: list = [999,32,27,24,19], start_ss=0, steps: int = 1, method="linear", eta=0.0,
                only_return_x_0: bool = True, interval: int = 1, supersolution_num = 3, interpolate_num=1, text_condition: bool = True,size=None):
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
                                    size=self.img_shape,  
                                    mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                                    align_corners=False  # 避免边缘像素失真，默认False即可
                                )]
        self.ema = torch.zeros_like(x_t)
        h,w = self.img_shape
        s_h,s_w = x_t.shape[-2:]
        k_max = int(np.log2(w / s_w))-1
        for k, tmax in enumerate(tmaxs):
            # 生成反向时间步序列：tmax → 0
            # print("k:",tmax," ")
            tmax -= 1
            if start_ss+k >= 0:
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
                # scale_factor=2,
                size=(int(h/2**(k_max-k)),int(w/2**(k_max-k))), 
                mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                align_corners=False  # 避免边缘像素失真，默认False即可
                )
 
            # if text_condition and tmaxs[0] == self.T:
            #     x_t = self.algin_epsilon_with_txt(x_t, token_ids, tmaxs[0], itr_num1=1,itr_num2=0,lr=1e-1)
            x_t = self.interpolate_xt_adjacent(x_t,interpolate_num)
            token_ids = token_ids.repeat_interleave(interpolate_num, dim=0)
            # x_t = self.algin_epsilon_with_txt(x_t, token_ids, tmaxs[0], itr_num1=0)
            if not text_condition:
                token_ids = torch.zeros_like(token_ids)
            init_x = x_t.detach().clone()
            
            with tqdm(time_steps, colour="#6565b5", total=len(time_steps)) as sampling_steps:
                for i, t in enumerate(sampling_steps):
                    t_prev = time_steps[i+1] if i+1 < len(time_steps) else 0
                    x_t = self.sample_one_step(x_t, token_ids, t, t_prev, eta)
                    if text_condition:
                        x_t = x_t.repeat(1,3,1,1)
                    else:
                        # x_t = torch.cat([init_x[:,:3,:,:],x_t,init_x[:,6:,:,:]],dim=1)
                        x_t = self.sample_one_step_aux(x_t,init_x,t_prev)
                    if not only_return_x_0 and ((steps - i) % interval == 0 or i == 0):
                        x.append(F.interpolate(torch.clip(x_t, -1.0, 1.0),
                                    size=self.img_shape,  
                                    mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
                                    align_corners=False  # 避免边缘像素失真，默认False即可
                                ))
                        # x.append(torch.clip(x_t, -1.0, 1.0))
    
                    sampling_steps.set_postfix(ordered_dict={"step": i + 1})

        if only_return_x_0:
            return x_t  # [batch_size, channels, height, width]
        return torch.stack(x, dim=1)  # [batch_size, sample, channels, height, width]
        # # ✅ 分批优化：新增分批参数，放在函数内可控，默认8，按需修改，外部调用无需改动
        # split_batch_size = 80  # 核心显存控制参数，越小显存越低，推荐4/8/16，显存不足改2/1
        
        # # 初始化：存放所有子批次的最终结果
        # batch_x_list = []
        
        # # ✅ 分批优化：按batch维度切分 x_t 和 token_ids，所有张量同步切分，零拷贝不占显存
        # x_t_chunks = torch.split(x_t, split_batch_size, dim=0)
        # token_ids_chunks = torch.split(token_ids, split_batch_size, dim=0)
        
        # # ✅ 分批优化：遍历每个子批次，独立完成采样流程，显存仅保留当前子批次
        # for x_t_batch, token_ids_batch in zip(x_t_chunks, token_ids_chunks):
        #     # ========== 你的原有代码【完全未修改，一字未动】开始 ==========
        #     x = [x_t_batch]
        #     with tqdm(time_steps, colour="#6565b5", total=len(time_steps)) as sampling_steps:
        #         for i, t in enumerate(sampling_steps):
        #             t_prev = time_steps[i+1] if i+1 < len(time_steps) else 0
        #             x_t_batch = self.sample_one_step(x_t_batch, token_ids_batch, t, t_prev, eta)
        #             if not only_return_x_0 and ((steps - i) % interval == 0 or i == 0):
        #                 x.append(F.interpolate(torch.clip(x_t_batch, -1.0, 1.0),
        #                             size=(256,256),  
        #                             mode="bilinear",  # 插值方式：双线性（适合图片，保留细节）
        #                             align_corners=False  # 避免边缘像素失真，默认False即可
        #                         ))
        
        #             sampling_steps.set_postfix(ordered_dict={"step": i + 1, "sample": len(x)})
        #     # ========== 你的原有代码【完全未修改，一字未动】结束 ==========
        
        #     # ✅ 分批优化：按原逻辑收集当前子批次结果，保持格式一致
        #     if only_return_x_0:
        #         batch_x_list.append(x_t_batch)  # 只返回最终步，收集子批次x_t
        #     else:
        #         batch_x_list.append(torch.stack(x, dim=1))  # 堆叠采样过程，收集子批次堆叠张量
        
        # # ✅ 分批优化：拼接所有子批次结果，恢复原始张量形状，返回值和原代码完全一致
        # if only_return_x_0:
        #     x_t = torch.cat(batch_x_list, dim=0)  # [总batch, channels, h, w]
        #     return x_t  # [batch_size, channels, height, width]
        # else:
        #     x_stacked = torch.cat(batch_x_list, dim=0)  # [总batch, sample, channels, h, w]
        #     return x_stacked  # [batch_size, sample, channels, height, width]
