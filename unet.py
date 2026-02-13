import datetime
import random
from matplotlib import pyplot as plt
import torch
from torch import nn
from typing import Type, Any, Callable, Union, List, Optional
from torch import Tensor
import torch.nn.functional as F
from  torchvision import utils as vutils
from PIL import Image
from torchvision import transforms
import numpy as np


class UNetBlock(nn.Module):
    """UNet基础残差块"""
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        # 时间嵌入投影（将一维时间编码映射到通道维度）
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        # 残差连接的通道匹配
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        # 归一化和激活
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x, time_emb):
        # 残差分支
        residual = self.residual_conv(x)
        
        # 主分支：Conv1 + Norm + ReLU
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        
        # 融入时间嵌入（广播到空间维度）
        time_emb = self.relu(self.time_mlp(time_emb))
        time_emb = time_emb[:, :, None, None]  # [B, C] → [B, C, 1, 1]
        x = x + time_emb
        
        # 主分支：Conv2 + Norm + ReLU
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu(x)
        
        # 残差连接
        return x + residual

class UNetBlockwot(nn.Module):
    """UNet基础残差块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        # 时间嵌入投影（将一维时间编码映射到通道维度）
        # self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        # 残差连接的通道匹配
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        # 归一化和激活
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        # 残差分支
        residual = self.residual_conv(x)
        
        # 主分支：Conv1 + Norm + ReLU
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        
        # 融入时间嵌入（广播到空间维度）
        # time_emb = self.relu(self.time_mlp(time_emb))
        # time_emb = time_emb[:, :, None, None]  # [B, C] → [B, C, 1, 1]
        # x = x + time_emb
        
        # 主分支：Conv2 + Norm + ReLU
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu(x)
        
        # 残差连接
        return x + residual

class UNetforMNIST(nn.Module):
    """适配扩散模型的轻量UNet"""
    def __init__(self, in_channels=3, out_channels=3, time_emb_dim=128):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        
        # 时间嵌入：将时间步t映射为高维向量（正弦编码）
        self.time_emb = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.ReLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        # 下采样路径（Encoder）
        self.down1 = UNetBlock(in_channels, 64, time_emb_dim)
        self.down2 = UNetBlock(64, 128, time_emb_dim)
        self.pool = nn.MaxPool2d(2)
        
        # 瓶颈层
        self.bottleneck = UNetBlock(128, 256, time_emb_dim)
        
        # 上采样路径（Decoder）
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up_block1 = UNetBlock(256, 128, time_emb_dim)  # 拼接后通道数=128+128=256
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up_block2 = UNetBlock(128, 64, time_emb_dim)   # 拼接后通道数=64+64=128
        
        # 输出层：预测噪声
        self.out = nn.Conv2d(64, out_channels, 1)

    def forward(self, x, t):
        # 1. 时间嵌入编码：t → [B, 1] → [B, time_emb_dim]
        t = t.unsqueeze(1).float()  # [B] → [B, 1]
        time_emb = self.time_emb(t)
        
        # 2. 下采样
        x1 = self.down1(x, time_emb)  # [B, 1, 28, 28] → [B, 64, 28, 28]
        x1_pool = self.pool(x1)       # [B, 64, 14, 14]
        
        x2 = self.down2(x1_pool, time_emb)  # [B, 64, 14, 14] → [B, 128, 14, 14]
        x2_pool = self.pool(x2)             # [B, 128, 7, 7]
        
        # 3. 瓶颈层
        bottleneck = self.bottleneck(x2_pool, time_emb)  # [B, 128, 7, 7] → [B, 256, 7, 7]
        
        # 4. 上采样 + 跳跃连接
        up1 = self.up1(bottleneck)  # [B, 256, 7, 7] → [B, 128, 14, 14]
        up1 = torch.cat([up1, x2], dim=1)  # 拼接下采样的x2 → [B, 256, 14, 14]
        up1 = self.up_block1(up1, time_emb)  # [B, 256, 14, 14] → [B, 128, 14, 14]
        
        up2 = self.up2(up1)  # [B, 128, 14, 14] → [B, 64, 28, 28]
        up2 = torch.cat([up2, x1], dim=1)  # 拼接下采样的x1 → [B, 128, 28, 28]
        up2 = self.up_block2(up2, time_emb)  # [B, 128, 28, 28] → [B, 64, 28, 28]
        
        # 5. 输出预测的噪声
        out = self.out(up2)  # [B, 64, 28, 28] → [B, 1, 28, 28]
        return out

class TimeEmbedding(nn.Module):
    """时间步嵌入层"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.fc1 = nn.Linear(dim, 4*dim)
        self.fc2 = nn.Linear(4*dim, dim)
        self.act = nn.SiLU()

    def forward(self, t):
        # t: [B] → 正弦嵌入 → [B, dim]
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        # 全连接层映射
        emb = self.fc1(emb)
        emb = self.act(emb)
        emb = self.fc2(emb)
        return emb

class TextEmbedding(nn.Module):
    """
    文本嵌入层：Token IDs→QKV Attention→基于扩散时间步t提取表征
    输入：token_ids [B, seq_len]、扩散时间步t [B]
    输出：文本表征 [B, text_dim]
    """
    def __init__(self, vocab_size, text_dim=256, seq_len=250, n_head=8, pad_token_id=0, t_max=999):
        """
        :param vocab_size: 分词器词汇表大小（如tokenizer.vocab_size）
        :param text_dim: 文本嵌入目标维度（需与TimeEmbedding维度匹配）
        :param seq_len: Token序列长度（如77）
        :param n_head: 注意力头数（需能被text_dim整除）
        :param pad_token_id: Padding token的ID（默认0）
        :param t_max: 扩散时间步的最大值（默认1000，对应DDPM的1000步）
        """
        super().__init__()
        self.text_dim = text_dim
        self.seq_len = seq_len
        self.n_head = n_head
        self.pad_token_id = pad_token_id
        self.t_max = t_max
        self.d_k = text_dim // n_head  # 每个注意力头的维度
        assert text_dim % n_head == 0, f"text_dim {text_dim} 需被n_head {n_head} 整除"

        # 1. Token嵌入层（将ID转为特征向量）
        self.token_emb = nn.Embedding(vocab_size, text_dim, padding_idx=pad_token_id)
        # 初始化：遵循Transformer标准
        nn.init.normal_(self.token_emb.weight, mean=0, std=text_dim**-0.5)
        self.token_emb.weight.data[pad_token_id] = 0.0  # Padding token嵌入置零

        # 2. QKV投影层（单线性层生成QKV，效率更高）
        self.qkv_proj = nn.Linear(text_dim, 3 * text_dim)
        # 3. 输出投影层
        self.out_proj = nn.Linear(text_dim, text_dim)
        # 4. 层归一化+残差连接
        self.norm1 = nn.LayerNorm(text_dim)
        self.norm2 = nn.LayerNorm(text_dim)
        self.dropout = nn.Dropout(0.1)

    def _generate_attention_mask(self, token_ids):
        """生成注意力掩码：屏蔽padding token [B, 1, 1, seq_len]"""
        # token_ids: [B, seq_len]
        mask = (token_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, seq_len]
        mask = mask.expand(-1, self.n_head, self.seq_len, -1)  # [B, n_head, seq_len, seq_len]
        return mask

    def _scaled_dot_product_attention(self, q, k, v, mask):
        """缩放点积注意力"""
        # q/k/v: [B, n_head, seq_len, d_k]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32, device=q.device))
        # if mask is not None:
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)  # 屏蔽padding
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, v)  # [B, n_head, seq_len, d_k]
        return output

    def _map_t_to_seq_idx(self, t):
        """将扩散时间步t（0~t_max）映射到token序列索引（0~seq_len-1）"""
        # t: [B] → 归一化到0~1 → 映射到0~seq_len-1 → 整数索引
        t_norm = (self.t_max-t.float()) / self.t_max  # [B] 0~1
        seq_idx = torch.round(t_norm * (self.seq_len - 1)).long()  # [B] 0~seq_len-1
        # 确保索引不越界
        seq_idx = torch.clamp(seq_idx, 0, self.seq_len - 1)
        return seq_idx

    def forward(self, token_ids, t):
        """
        :param token_ids: Token ID序列 [B, seq_len]
        :param t: 扩散时间步 [B]（整数，0~t_max）
        :return: text_emb: 第t个文本表征 [B, text_dim]
        """
        B, seq_len = token_ids.shape
        assert seq_len == self.seq_len, f"Token序列长度需为{self.seq_len}，当前为{seq_len}"

        # 1. Token嵌入 + 层归一化
        x = self.token_emb(token_ids)  # [B, seq_len, text_dim]
        x = self.norm1(x)
        residual = x  # 残差连接

        # 2. 生成QKV并拆分注意力头
        qkv = self.qkv_proj(x)  # [B, seq_len, 3*text_dim]
        q, k, v = torch.split(qkv, self.text_dim, dim=-1)  # 各[B, seq_len, text_dim]
        # 重塑为：[B, n_head, seq_len, d_k]
        q = q.reshape(B, seq_len, self.n_head, self.d_k).transpose(1, 2)
        k = k.reshape(B, seq_len, self.n_head, self.d_k).transpose(1, 2)
        v = v.reshape(B, seq_len, self.n_head, self.d_k).transpose(1, 2)

        # 3. 生成注意力掩码并计算自注意力
        mask = self._generate_attention_mask(token_ids)  # [B, n_head, seq_len, seq_len]
        attn_output = self._scaled_dot_product_attention(q, k, v, mask)  # [B, n_head, seq_len, d_k]

        # 4. 拼接注意力头 + 输出投影
        attn_output = attn_output.transpose(1, 2).reshape(B, seq_len, self.text_dim)  # [B, seq_len, text_dim]
        x = self.out_proj(attn_output)
        x = self.dropout(x)
        x = self.norm2(x + residual)  # 残差连接 + 层归一化

        # 5. 映射扩散时间步t到序列索引，提取第t个表征
        seq_idx = self._map_t_to_seq_idx(t)  # [B]
        # 按索引提取：[B, text_dim]
        text_emb = x[torch.arange(B), seq_idx, :]

        return text_emb

class TextEmbeddingwot(nn.Module):
    """
    文本嵌入层：Token IDs→QKV Attention→基于扩散时间步t提取表征
    输入：token_ids [B, seq_len]、扩散时间步t [B]
    输出：文本表征 [B, text_dim]
    """
    def __init__(self, vocab_size, text_dim=256, seq_len=250, n_head=8, pad_token_id=0):
        """
        :param vocab_size: 分词器词汇表大小（如tokenizer.vocab_size）
        :param text_dim: 文本嵌入目标维度（需与TimeEmbedding维度匹配）
        :param seq_len: Token序列长度（如77）
        :param n_head: 注意力头数（需能被text_dim整除）
        :param pad_token_id: Padding token的ID（默认0）
        :param t_max: 扩散时间步的最大值（默认1000，对应DDPM的1000步）
        """
        super().__init__()
        self.text_dim = text_dim
        self.seq_len = seq_len
        self.n_head = n_head
        self.pad_token_id = pad_token_id
        self.d_k = text_dim // n_head  # 每个注意力头的维度
        assert text_dim % n_head == 0, f"text_dim {text_dim} 需被n_head {n_head} 整除"

        # 1. Token嵌入层（将ID转为特征向量）
        self.token_emb = nn.Embedding(vocab_size, text_dim, padding_idx=pad_token_id)
        # 初始化：遵循Transformer标准
        nn.init.normal_(self.token_emb.weight, mean=0, std=text_dim**-0.5)
        self.token_emb.weight.data[pad_token_id] = 0.0  # Padding token嵌入置零

        # 2. QKV投影层（单线性层生成QKV，效率更高）
        self.qkv_proj = nn.Linear(text_dim, 3 * text_dim)
        # 3. 输出投影层
        self.out_proj = nn.Linear(text_dim, text_dim)
        # 4. 层归一化+残差连接
        self.norm1 = nn.LayerNorm(text_dim)
        self.norm2 = nn.LayerNorm(text_dim)
        self.dropout = nn.Dropout(0.1)

    def _generate_attention_mask(self, token_ids):
        """生成注意力掩码：屏蔽padding token [B, 1, 1, seq_len]"""
        # token_ids: [B, seq_len]
        mask = (token_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, seq_len]
        mask = mask.expand(-1, self.n_head, self.seq_len, -1)  # [B, n_head, seq_len, seq_len]
        return mask

    def _scaled_dot_product_attention(self, q, k, v, mask):
        """缩放点积注意力"""
        # q/k/v: [B, n_head, seq_len, d_k]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32, device=q.device))
        # if mask is not None:
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)  # 屏蔽padding
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, v)  # [B, n_head, seq_len, d_k]
        return output

    def forward(self, token_ids):
        """
        :param token_ids: Token ID序列 [B, seq_len]
        :param t: 扩散时间步 [B]（整数，0~t_max）
        :return: text_emb: 第t个文本表征 [B, text_dim]
        """
        B, seq_len = token_ids.shape
        assert seq_len == self.seq_len, f"Token序列长度需为{self.seq_len}，当前为{seq_len}"

        # 1. Token嵌入 + 层归一化
        x = self.token_emb(token_ids)  # [B, seq_len, text_dim]
        x = self.norm1(x)
        residual = x  # 残差连接

        # 2. 生成QKV并拆分注意力头
        qkv = self.qkv_proj(x)  # [B, seq_len, 3*text_dim]
        q, k, v = torch.split(qkv, self.text_dim, dim=-1)  # 各[B, seq_len, text_dim]
        # 重塑为：[B, n_head, seq_len, d_k]
        q = q.reshape(B, seq_len, self.n_head, self.d_k).transpose(1, 2)
        k = k.reshape(B, seq_len, self.n_head, self.d_k).transpose(1, 2)
        v = v.reshape(B, seq_len, self.n_head, self.d_k).transpose(1, 2)

        # 3. 生成注意力掩码并计算自注意力
        mask = self._generate_attention_mask(token_ids)  # [B, n_head, seq_len, seq_len]
        attn_output = self._scaled_dot_product_attention(q, k, v, mask)  # [B, n_head, seq_len, d_k]

        # 4. 拼接注意力头 + 输出投影
        attn_output = attn_output.transpose(1, 2).reshape(B, seq_len, self.text_dim)  # [B, seq_len, text_dim]
        x = self.out_proj(attn_output)
        x = self.dropout(x)
        x = self.norm2(x + residual)  # 残差连接 + 层归一化

        return x

# class ImageGenerator(nn.Module):
#     def __init__(self, text_dim=256, img_channels=3, output_size=(64, 64)):
#         super().__init__()
#         self.text_dim = text_dim
#         self.img_channels = img_channels  # RGB图像为3通道
#         self.output_h, self.output_w = output_size  # 指定输出尺寸
        
#         # 步骤1：计算上采样层数和初始特征图尺寸（从1x1开始上采样）
#         # 示例：输出64x64 → 上采样6次（1→2→4→8→16→32→64）；输出32x32 → 上采样5次
#         self.up_sample_steps = self._calc_upsample_steps()
#         self.init_h, self.init_w = 1, 1  # 初始特征图尺寸
        
#         # 步骤2：文本特征映射到初始图像特征（1x1特征图）
#         self.text2img = nn.Sequential(
#             nn.Linear(text_dim, text_dim),
#             nn.ReLU(),
#             nn.LayerNorm(text_dim * self.init_h * self.init_w)
#         )
        
#         # 步骤3：构建动态上采样模块（适配任意输出尺寸）
#         self.upsample_blocks = self._build_upsample_blocks()
        
#         # 步骤4：输出层（映射到3通道RGB图像，值归一化到[0,1]）
#         self.final_proj = nn.Sequential(
#             nn.Conv2d(text_dim, img_channels, kernel_size=3, padding=1),
#             # nn.Sigmoid()  # 输出像素值0~1
#         )

#     def _calc_upsample_steps(self):
#         """计算需要的上采样次数（从1x1到目标尺寸）"""
#         steps_h = 0
#         current_h = 1
#         while current_h < self.output_h:
#             current_h *= 2
#             steps_h += 1
#         steps_w = 0
#         current_w = 1
#         while current_w < self.output_w:
#             current_w *= 2
#             steps_w += 1
#         # 确保宽高上采样次数一致（若目标尺寸非2的幂，最后用插值补全）
#         return max(steps_h, steps_w)

#     def _build_upsample_blocks(self):
#         """构建转置卷积上采样块（每次上采样2倍，通道数不变）"""
#         upsample_blocks = nn.ModuleList()
#         for _ in range(self.up_sample_steps):
#             block = nn.Sequential(
#                 nn.ConvTranspose2d(self.text_dim, self.text_dim, kernel_size=4, stride=2, padding=1),
#                 nn.BatchNorm2d(self.text_dim),
#                 nn.ReLU(),
#                 # nn.Dropout(0.1)
#             )
#             upsample_blocks.append(block)
#         return upsample_blocks

#     def forward(self, text_feat):
#         """
#         text_feat: 文本编码特征 [B, seq_len, text_dim]
#         返回：生成的图像张量 [B, img_channels, output_h, output_w]
#         """
#         B = text_feat.shape[0]
        
#         # 1. 文本特征聚合（均值池化，将序列特征转为全局特征 [B, text_dim]）
#         # 屏蔽padding token的影响：计算有效token的均值
#         # mask = (text_feat.sum(dim=-1) != 0).float()  # [B, seq_len]，padding部分为0
#         # text_feat_sum = (text_feat * mask.unsqueeze(-1)).sum(dim=1)  # [B, text_dim]
#         # text_feat_mean = text_feat_sum / (mask.sum(dim=1, keepdim=True) + 1e-8)  # 避免除0
#         text_feat_mean = text_feat.sum(dim=-1)
#         img_feat = text_feat_mean.reshape(B, 3, self.output_h, self.output_w)  # [B, C, 1, 1]
#         # 2. 映射到初始1x1图像特征 [B, text_dim, 1, 1]
#         img_feat = self.text2img(img_feat)  # [B, text_dim*1*1]
        
        
#         # 3. 逐步上采样到目标尺寸
#         for upsample_block in self.upsample_blocks:
#             img_feat = upsample_block(img_feat)  # 每次上采样2倍
        
#         # 4. 适配非2的幂的输出尺寸（如48x48）：用插值补全
#         img_feat = F.interpolate(img_feat, size=(self.output_h, self.output_w), mode='bilinear', align_corners=False)
        
#         # 5. 映射到RGB图像（0~1）
#         img = self.final_proj(img_feat)  # [B, 3, output_h, output_w]
        
#         return img
# 先实现保形残差块（输入输出3×H×W维度完全一致）
class ResidualBlock(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        # 3×3卷积+Padding=1 → 保形（H/W不变），通道数保持3
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(channels)  # 图像专用归一化
        self.act = nn.GELU()  # 平滑激活，适配图像生成
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(channels)
        self.dropout = nn.Dropout(0.1)  # 轻量dropout，提升泛化

    def forward(self, x):
        """残差连接：输入输出维度[B,3,H,W]完全一致"""
        residual = x  # 短接连接
        # 主干分支：卷积→归一化→激活→卷积→归一化
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.norm2(out)
        # 残差相加+激活
        out = self.act(out + residual)
        return out

# 核心：图像生成模块ImageGenerator
class ImageGenerator(nn.Module):
    def __init__(self, text_dim, img_channels=3, output_size=(9, 16)):
        """
        图像生成模块：Token特征融合→Reshape→归一化→残差块→输出3通道图像
        :param text_dim: 文本编码维度（需等于3*H*W，与TextEmbeddingwot的text_dim一致）
        :param img_channels: 图像通道数，固定为3（RGB）
        :param output_size: 生成图像尺寸 (H, W)，与TextToImageModel的output_size一致
        """
        super().__init__()
        self.text_dim = text_dim
        self.img_channels = img_channels
        self.H, self.W = output_size  # 生成图像的高、宽

        # 强维度校验：text_dim必须等于3*H*W，否则无法Reshape为3×H×W
        self.flatten_img_dim = self.img_channels * self.H * self.W
        assert self.text_dim == self.flatten_img_dim, \
            f"text_dim({self.text_dim})必须等于img_channels*H*W({self.img_channels}*{self.H}*{self.W}={self.flatten_img_dim})"
        # 强通道校验：固定为3通道RGB图像
        assert self.img_channels == 3, f"图像通道数固定为3（RGB），当前输入{self.img_channels}"

        # 步骤3：图像张量归一化层（InstanceNorm2d更适配图像生成）
        self.img_norm = nn.InstanceNorm2d(self.img_channels)
        self.img_norm2 = nn.InstanceNorm2d(self.img_channels)
        # 步骤4：1个保形残差块
        self.res_block = ResidualBlock(channels=self.img_channels)
        # 像素值映射到0~1（图像生成常规范围）
        self.sigmoid = nn.Sigmoid()

    def forward(self, text_feat):
        """
        严格按流程执行：Token按通道求和 → Reshape → 归一化 → 残差块 → 输出0~1的3通道图像
        :param text_feat: 文本编码特征 [B, seq_len, text_dim]（来自TextEmbeddingwot）
        :return: 生成的图像张量 [B, 3, H, W]，像素值∈[0,1]
        """
        # 维度校验：输入必须是[B, seq_len, text_dim]
        assert text_feat.dim() == 3 and text_feat.size(-1) == self.text_dim, \
            f"输入text_feat维度需为[B, seq_len, {self.text_dim}]，当前为{list(text_feat.shape)}"
        
        # 步骤1：所有Token按通道相加（对seq_len维度求和，融合所有Token特征）
        # [B, seq_len, text_dim] → [B, text_dim]
        token_fused = torch.sum(text_feat, dim=1)
        
        # 步骤2：Reshape为3×H×W的图像张量
        # [B, text_dim] → [B, 3, H, W]
        img_tensor = token_fused.reshape(-1, self.img_channels, self.H, self.W)
        
        # 步骤3：过一层图像归一化层
        img_tensor = self.img_norm(img_tensor)
        
        # 步骤4：过1个残差block（保形，维度不变）
        img_tensor = self.res_block(img_tensor)
        
        img_tensor = self.img_norm2(img_tensor)
        # 最终输出：[B, 3, H, W]，像素值∈[0,1]
        return img_tensor
        
class TextToImageModel(nn.Module):
    def __init__(self, vocab_size=49408, text_dim=96, token_seq_len=400, n_head=8, pad_token_id=0, 
                 img_channels=3, output_size=(9, 16)):
        super().__init__()
        text_dim = img_channels*output_size[0]*output_size[1]
        # 文本编码模块
        self.text_encoder = TextEmbeddingwot(
            vocab_size=vocab_size,
            text_dim=text_dim,
            seq_len=token_seq_len,
            n_head=n_head,
            pad_token_id=pad_token_id
        )
        # self.output_size = output_size
        # 图像生成模块（核心：指定输出尺寸）
        self.image_generator = ImageGenerator(
            text_dim=text_dim,
            img_channels=img_channels,
            output_size=output_size
        )

    def forward(self, token_ids):
        """
        token_ids: 文本Token ID张量 [B, seq_len]
        返回：生成的图像 [B, 3, output_h, output_w]（像素值0~1）
        """
        # 1. 文本编码
        text_feat = self.text_encoder(token_ids)  # [B, seq_len, text_dim]
        # 2. 图像生成
        # img_feat = img_feat.reshape(B, 3, self.output_size[0], self.output_size[1])
        img = self.image_generator(text_feat)  # [B, 3, output_h, output_w]
        return img

class ResBlock(nn.Module):
    """残差块"""
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        # 核心修复：动态计算分组数（确保能整除通道数）
        self.num_groups_1 = in_ch if in_ch <= 8 else 8  # 最多8组，最少等于通道数（InstanceNorm）
        if in_ch % self.num_groups_1 != 0:
            self.num_groups_1 = 1  # 兜底：1组=LayerNorm效果
        
        self.num_groups_2 = out_ch if out_ch <= 8 else 8
        if out_ch % self.num_groups_2 != 0:
            self.num_groups_2 = 1
        
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(self.num_groups_1, in_ch)  # 适配分组数
        self.norm2 = nn.GroupNorm(self.num_groups_2, out_ch)  # 适配分组数
        self.act = nn.SiLU()
        
        # 时间嵌入投影
        self.time_fc = nn.Linear(time_dim, out_ch)
        
        # 通道匹配（残差连接）
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        # 主分支
        h = self.norm1(x)
        h = self.act(h)
        h = self.conv1(h)
        
        # 时间嵌入加到通道维度
        t_emb = self.act(t_emb)
        t_emb = self.time_fc(t_emb)[:, :, None, None]
        h += t_emb
        
        # 第二卷积
        h = self.norm2(h)
        h = self.act(h)
        h = self.conv2(h)
        
        # 残差连接
        return h + self.res_conv(x)

class UNet(nn.Module):
    """适配CIFAR-10的UNet模型"""
    def __init__(self, in_channels=3, out_channels=3, time_dim=256,txt_dim=512):
        super().__init__()
        self.time_dim = time_dim
        
        # 时间嵌入层
        self.time_emb = TimeEmbedding(time_dim)
        self.txt_emb = TextEmbedding(txt_dim)
        
        # 下采样
        self.down1 = ResBlock(in_channels, 64, time_dim)
        self.down2 = ResBlock(64, 128, time_dim)
        self.down3 = ResBlock(128, 256, time_dim)
        self.pool = nn.AvgPool2d(2)
        
        
        # 瓶颈层
        self.mid1 = ResBlock(256, 256, time_dim)
        self.mid2 = ResBlock(256, 256, time_dim)
        
        # 上采样
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.res_up1 = ResBlock(256, 128, time_dim)  # 拼接后通道数：128+128=256
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.res_up2 = ResBlock(128, 64, time_dim)   # 拼接后通道数：64+64=128
        
        # 输出层
        self.final_norm = nn.GroupNorm(8, 64)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(64, out_channels, 1)

    def forward(self, x, t):
        """
        Args:
            x: [B, 3, 32, 32] 输入图像/噪声
            t: [B] 时间步张量
        Returns:
            noise_pred: [B, 3, 32, 32] 预测的噪声
        """
        # 时间嵌入
        t_emb = self.time_emb(t)
        
        # 下采样
        h1 = self.down1(x, t_emb)  # [B,64,32,32]
        h1_pool = self.pool(h1)    # [B,64,16,16]
        
        h2 = self.down2(h1_pool, t_emb)  # [B,128,16,16]
        h2_pool = self.pool(h2)          # [B,128,8,8]
        
        h3 = self.down3(h2_pool, t_emb)  # [B,256,8,8]
        
        # 瓶颈层
        mid = self.mid1(h3, t_emb)
        mid = self.mid2(mid, t_emb)      # [B,256,8,8]
        
        # 上采样 + 拼接
        up1 = self.up1(mid)              # [B,128,16,16]
        up1 = torch.nn.functional.interpolate(up1, size=(h2.shape[2],h2.shape[3]), mode='bilinear', align_corners=False)
        up1 = torch.cat([up1, h2], dim=1)# [B,256,16,16]
        up1 = self.res_up1(up1, t_emb)   # [B,128,16,16]
        
        up2 = self.up2(up1)              # [B,64,32,32]
        up2 = torch.nn.functional.interpolate(up2, size=(h1.shape[2],h1.shape[3]), mode='bilinear', align_corners=False)
        up2 = torch.cat([up2, h1], dim=1)# [B,128,32,32]
        up2 = self.res_up2(up2, t_emb)   # [B,64,32,32]
        
        # 输出
        out = self.final_norm(up2)
        out = self.final_act(out)
        out = self.final_conv(out)       # [B,3,32,32]
        return out

class ConditionUNet(nn.Module):
    """适配CIFAR-10的UNet模型（整合TextEmbedding）"""
    def __init__(self, 
                 in_channels=3, 
                 out_channels=3, 
                 time_dim=256, 
                 text_dim=256,
                 vocab_size=49408,  # Chinese-CLIP tokenizer默认词汇表大小
                 token_seq_len=250,
                 pad_token_id=0,
                 t_max=999):
        super().__init__()
        self.time_dim = time_dim
        self.text_dim = text_dim
        self.fusion_dim = time_dim + text_dim  # 时间+文本嵌入拼接后的维度
        
        # 时间嵌入层
        self.time_emb = TimeEmbedding(time_dim)
        # 文本嵌入层（核心新增）
        self.txt_emb = TextEmbedding(
            vocab_size=vocab_size,
            text_dim=text_dim,
            seq_len=token_seq_len,
            pad_token_id=pad_token_id,
            t_max=t_max
        )
        
        # 下采样（注意ResBlock的time_dim改为fusion_dim）
        self.down1 = ResBlock(in_channels, 64, self.fusion_dim)
        self.down2 = ResBlock(64, 128, self.fusion_dim)
        self.down3 = ResBlock(128, 256, self.fusion_dim)
        self.pool = nn.AvgPool2d(2)
        
        # 瓶颈层
        self.mid1 = ResBlock(256, 256, self.fusion_dim)
        self.mid2 = ResBlock(256, 256, self.fusion_dim)
        
        # 上采样
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.res_up1 = ResBlock(256, 128, self.fusion_dim)  # 拼接后256通道
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.res_up2 = ResBlock(128, 64, self.fusion_dim)   # 拼接后128通道
        
        # 输出层
        self.final_norm = nn.GroupNorm(8, 64)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(64, out_channels, 1)

    def forward(self, x, token_ids, t):
        """
        Args:
            x: [B, 3, 32, 32] 输入图像/噪声
            token_ids: [B, seq_len] Token ID序列（如77长度）
            t: [B] 扩散时间步（0~t_max）
        Returns:
            noise_pred: [B, 3, 32, 32] 预测的噪声
        """
        # 1. 时间嵌入 + 文本嵌入
        t_emb = self.time_emb(t)  # [B, time_dim]
        txt_emb = self.txt_emb(token_ids, t)  # [B, text_dim]
        fusion_emb = torch.cat([t_emb, txt_emb], dim=1)  # [B, fusion_dim=time_dim+text_dim]
        
        # 2. 下采样
        h1 = self.down1(x, fusion_emb)  # [B,64,32,32]
        h1_pool = self.pool(h1)         # [B,64,16,16]
        
        h2 = self.down2(h1_pool, fusion_emb)  # [B,128,16,16]
        h2_pool = self.pool(h2)               # [B,128,8,8]
        
        h3 = self.down3(h2_pool, fusion_emb)  # [B,256,8,8]
        
        # 3. 瓶颈层
        mid = self.mid1(h3, fusion_emb)
        mid = self.mid2(mid, fusion_emb)      # [B,256,8,8]
        
        # 4. 上采样 + 拼接
        up1 = self.up1(mid)                   # [B,128,16,16]
        up1 = torch.nn.functional.interpolate(up1, size=(h2.shape[2],h2.shape[3]), mode='bilinear', align_corners=False)
        up1 = torch.cat([up1, h2], dim=1)     # [B,256,16,16]
        up1 = self.res_up1(up1, fusion_emb)   # [B,128,16,16]
        
        up2 = self.up2(up1)                   # [B,64,32,32]
        up2 = torch.nn.functional.interpolate(up2, size=(h1.shape[2],h1.shape[3]), mode='bilinear', align_corners=False)
        up2 = torch.cat([up2, h1], dim=1)     # [B,128,32,32]
        up2 = self.res_up2(up2, fusion_emb)   # [B,64,32,32]
        
        # 5. 输出
        out = self.final_norm(up2)
        out = self.final_act(out)
        out = self.final_conv(out)            # [B,3,32,32]
        return out
        
class UNetwot(nn.Module):
    """适配扩散模型的轻量UNet（MNIST专用）"""
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        
        # 时间嵌入：将时间步t映射为高维向量（正弦编码）
        # self.time_emb = nn.Sequential(
        #     nn.Linear(1, time_emb_dim),
        #     nn.ReLU(),
        #     nn.Linear(time_emb_dim, time_emb_dim)
        # )
        
        # 下采样路径（Encoder）
        self.down1 = UNetBlockwot(in_channels, 64)
        self.down2 = UNetBlockwot(64, 128)
        self.pool = nn.MaxPool2d(2)
        
        # 瓶颈层
        self.bottleneck = UNetBlockwot(128, 256)
        
        # 上采样路径（Decoder）
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up_block1 = UNetBlockwot(256, 128)  # 拼接后通道数=128+128=256
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up_block2 = UNetBlockwot(128, 64)   # 拼接后通道数=64+64=128
        
        # 输出层：预测噪声
        self.out = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        # 1. 时间嵌入编码：t → [B, 1] → [B, time_emb_dim]
        # t = t.unsqueeze(1).float()  # [B] → [B, 1]
        # time_emb = self.time_emb(t)
        
        # 2. 下采样
        x1 = self.down1(x)  # [B, 1, 28, 28] → [B, 64, 28, 28]
        x1_pool = self.pool(x1)       # [B, 64, 14, 14]
        
        x2 = self.down2(x1_pool)  # [B, 64, 14, 14] → [B, 128, 14, 14]
        x2_pool = self.pool(x2)             # [B, 128, 7, 7]
        
        # 3. 瓶颈层
        bottleneck = self.bottleneck(x2_pool)  # [B, 128, 7, 7] → [B, 256, 7, 7]
        
        # 4. 上采样 + 跳跃连接
        up1 = self.up1(bottleneck)  # [B, 256, 7, 7] → [B, 128, 14, 14]
        up1 = torch.cat([up1, x2], dim=1)  # 拼接下采样的x2 → [B, 256, 14, 14]
        up1 = self.up_block1(up1)  # [B, 256, 14, 14] → [B, 128, 14, 14]
        
        up2 = self.up2(up1)  # [B, 128, 14, 14] → [B, 64, 28, 28]
        up2 = torch.cat([up2, x1], dim=1)  # 拼接下采样的x1 → [B, 128, 28, 28]
        up2 = self.up_block2(up2)  # [B, 128, 28, 28] → [B, 64, 28, 28]
        
        # 5. 输出预测的噪声
        out = self.out(up2)  # [B, 64, 28, 28] → [B, 1, 28, 28]
        return out

        