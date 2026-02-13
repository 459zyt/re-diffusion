import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 全局镜像源，优先走国内镜像
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'  # 关闭遥测，避免额外请求
# 强制禁用tokenizers并行性，从根源消除警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import re
import glob
import random
import pandas as pd
import numpy as np
import torch

import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image
from matplotlib import pyplot as plt
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoTokenizer #, AutoModel  # 用于Chinese-CLIP
# from sentence_transformers import SentenceTransformer  # 用于中文Sentence-BERT


class VideoFramePairDataset(Dataset):
    """
    自定义视频帧数据集读取器（基础版）
    读取指定文件夹下的所有图片（按文件名排序），返回图片张量
    """
    def __init__(self, img_dir, transform=None, transform2=None):
        """
        :param img_dir: 图片文件夹路径（如 "./output/frames"）
        :param transform: 预处理变换（如缩放、归一化，可选）
        """
        # 1. 初始化参数
        self.img_dir = img_dir
        self.transform = transform
        self.transform2 = transform2
        
        # 2. 获取所有图片路径，按文件名排序（保证帧顺序）
        self.img_paths = []
        # 遍历文件夹，筛选图片格式（支持png/jpg/jpeg/bmp）
        for file_name in sorted(os.listdir(img_dir)):
            if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                self.img_paths.append(os.path.join(img_dir, file_name))
        
        # 3. 检查数据集是否为空
        if len(self.img_paths) == 0:
            raise ValueError(f"图片文件夹 {img_dir} 中未找到任何图片！")

    def __len__(self):
        """返回数据集总数（帧数）"""
        return len(self.img_paths)

    def __getitem__(self, idx):
        """
        根据索引读取单张图片
        :param idx: 帧索引（0~len-1）
        :return: img_tensor: 图片张量（shape: [C, H, W]）
                 frame_name: 帧文件名（可选，便于溯源）
        """
        # 1. 读取图片路径
        img_path = self.img_paths[idx]
        frame_name = os.path.basename(img_path)
        
        # 2. 读取图片（PIL默认RGB格式，避免OpenCV的BGR格式问题）
        try:
            img = Image.open(img_path).convert('RGB')  # 强制转RGB（避免灰度图维度异常）
        except Exception as e:
            raise RuntimeError(f"读取图片失败 {img_path}：{str(e)}")
        
        # 3. 应用预处理变换（如缩放、转张量、归一化）
        if self.transform:
            trans_img = self.transform2(img)
            img = self.transform(img)
        
        # 4. 返回数据（可按需返回帧序号/文件名）
        return img, trans_img, frame_name

class ConsecutiveVideoFrameDatasetv1(Dataset):
    """
    自定义视频帧数据集读取器（基础版）
    读取指定文件夹下的所有图片（按文件名排序），返回图片张量
    """
    def __init__(self, img_dir, max_time=5, fps=30, transform=None):
        """
        :param img_dir: 图片文件夹路径（如 "./output/frames"）
        :param transform: 预处理变换（如缩放、归一化，可选）
        """
        # 1. 初始化参数
        self.img_dir = img_dir
        self.transform = transform
        self.fps = fps
        self.max_time = max_time
        
        # 步骤1：筛选并提取符合frame_xxxx.png格式的文件及其数字编号
        img_files = []
        # 正则表达式：匹配frame_后接数字，以.png结尾的文件名（xxxx可为任意位数数字）
        pattern = re.compile(r'^frame_(\d+)\.png$', re.IGNORECASE)
        
        for file_name in os.listdir(img_dir):
            # 第一步：匹配frame_xxxx.png格式（严格匹配用户指定的命名规则）
            match = pattern.match(file_name)
            if match:
                # 提取数字编号（转为整数，用于排序）
                num = int(match.group(1))
                # 存储（数字编号，文件名，完整路径）
                img_files.append((num, file_name, os.path.join(img_dir, file_name)))
        
        # 步骤2：按数字编号升序排序
        # 按元组第一个元素（数字编号）排序，确保升序
        img_files_sorted = sorted(img_files, key=lambda x: x[0])
        
        # 步骤3：将排序后的完整路径存入self.img_paths
        self.img_paths = [item[2] for item in img_files_sorted]
        
        # 可选：打印验证信息
        # print(f"共找到 {len(self.img_paths)} 张frame_xxxx.png格式图片")
        # if self.img_paths:
        #     print(f"排序后前3张：{self.img_paths[:3]}")
        #     print(f"排序后后3张：{self.img_paths[-3:]}")
        
        # 3. 检查数据集是否为空
        if len(self.img_paths) == 0:
            raise ValueError(f"图片文件夹 {img_dir} 中未找到任何图片！")

    def __len__(self):
        """返回数据集总数（帧数）"""
        return len(self.img_paths)

    def __getitem__(self, idx):
        """
        根据索引读取单张图片
        :param idx: 帧索引（0~len-1）
        :return: img_tensor: 图片张量（shape: [C, H, W]）
                 frame_name: 帧文件名（可选，便于溯源）
        """
        # 1. 读取图片路径
        # random_float = torch.rand(()) * 5  # 标量tensor（shape: []），内存占用更小、生成更快
        # random_float_scalar = random_float.item()  # 提取原生float，避免张量乘法冗余
        # random_frame_num = int(random_float_scalar * self.fps)
        random_float_scalar = random.uniform(0, 5)  # 直接生成原生float
        random_frame_num = int(random_float_scalar * self.fps)

        # ========== 优化2：用min函数简化边界判断，消除分支开销 ==========
        # 替代原有if条件判断，更简洁高效（避免分支预测开销，效果完全一致）
        max_possible_num = len(self.img_paths) - idx - 1
        random_frame_num = min(random_frame_num, max_possible_num)  # 自动截断到有效范围

        img_path = self.img_paths[idx]
        img2_path = self.img_paths[idx+random_frame_num]
        # frame_name = os.path.basename(img_path)
        
        # 2. 读取图片（PIL默认RGB格式，避免OpenCV的BGR格式问题）
        try:
            img = Image.open(img_path).convert('RGB')  # 强制转RGB（避免灰度图维度异常）
            img2 = Image.open(img2_path).convert('RGB')  # 强制转RGB（避免灰度图维度异常）
        except Exception as e:
            raise RuntimeError(f"读取图片失败 {img_path}：{str(e)}")
        
        # 3. 应用预处理变换（如缩放、转张量、归一化）
        if self.transform:
            img = self.transform(img)
            img2 = self.transform(img2)
        
        # 4. 返回数据（可按需返回帧序号/文件名）
        return img, img2, random_float_scalar

class ConsecutiveVideoFrameDataset(Dataset):
    """
    自定义视频帧数据集读取器（基础版）
    读取指定文件夹下的所有图片（按文件名排序），返回图片张量
    """
    def __init__(self, img_dir, max_time=5, fps=30, transform=None):
        """
        :param img_dir: 图片文件夹路径（如 "./output/frames"）
        :param transform: 预处理变换（如缩放、归一化，可选）
        """
        # 1. 初始化参数
        self.img_dir = img_dir
        self.transform = transform
        # self.fps = fps
        self.fps = torch.tensor(fps, dtype=torch.float32)
        self.max_time = max_time
        
        # 步骤1：筛选并提取符合frame_xxxx.png格式的文件及其数字编号
        img_files = []
        # 正则表达式：匹配frame_后接数字，以.png结尾的文件名（xxxx可为任意位数数字）
        pattern = re.compile(r'^frame_(\d+)\.png$', re.IGNORECASE)
        
        for file_name in os.listdir(img_dir):
            # 第一步：匹配frame_xxxx.png格式（严格匹配用户指定的命名规则）
            match = pattern.match(file_name)
            if match:
                # 提取数字编号（转为整数，用于排序）
                num = int(match.group(1))
                # 存储（数字编号，文件名，完整路径）
                img_files.append((num, file_name, os.path.join(img_dir, file_name)))
        
        # 步骤2：按数字编号升序排序
        # 按元组第一个元素（数字编号）排序，确保升序
        img_files_sorted = sorted(img_files, key=lambda x: x[0])
        
        # 步骤3：将排序后的完整路径存入self.img_paths
        self.img_paths = [item[2] for item in img_files_sorted]
        
        # 可选：打印验证信息
        # print(f"共找到 {len(self.img_paths)} 张frame_xxxx.png格式图片")
        # if self.img_paths:
        #     print(f"排序后前3张：{self.img_paths[:3]}")
        #     print(f"排序后后3张：{self.img_paths[-3:]}")
        
        # 3. 检查数据集是否为空
        if len(self.img_paths) == 0:
            raise ValueError(f"图片文件夹 {img_dir} 中未找到任何图片！")
        # 提前预处理所有图片（内存足够时优先，不足时可缓存到磁盘）
        self.preprocessed_imgs = []
        # for path in self.img_paths:
        for path in tqdm(self.img_paths, desc="预处理图片（缓存到内存）"):
            with Image.open(path).convert('RGB') as img:
                if self.transform:
                    self.preprocessed_imgs.append(self.transform(img))  # 存储预处理后的张量
                else:
                    self.preprocessed_imgs.append(img)

    def __len__(self):
        """返回数据集总数（帧数）"""
        return len(self.img_paths)

    def __getitem__(self, idx):
        """
        根据索引读取单张图片
        :param idx: 帧索引（0~len-1）
        :return: img_tensor: 图片张量（shape: [C, H, W]）
                 frame_name: 帧文件名（可选，便于溯源）
        """
        # 1. 读取图片路径
        # random_float = torch.rand(()) * 5  # 标量tensor（shape: []），内存占用更小、生成更快
        # random_float_scalar = random_float.item()  # 提取原生float，避免张量乘法冗余
        # random_frame_num = int(random_float_scalar * self.fps)
        random_float_scalar = random.uniform(0, self.max_time)  # 直接生成原生float
        random_frame_num = (random_float_scalar * self.fps).long()

        # ========== 优化2：用min函数简化边界判断，消除分支开销 ==========
        # 替代原有if条件判断，更简洁高效（避免分支预测开销，效果完全一致）
        max_possible_num = len(self.img_paths) - idx - 1
        random_frame_num = min(random_frame_num, max_possible_num)  # 自动截断到有效范围

        img = self.preprocessed_imgs[idx]
        img2 = self.preprocessed_imgs[idx+random_frame_num]
        # frame_name = os.path.basename(img_path)
        
        
        # 3. 应用预处理变换（如缩放、转张量、归一化）
        # if self.transform:
        #     img = self.transform(img)
        #     img2 = self.transform(img2)
        
        # 4. 返回数据（可按需返回帧序号/文件名）
        return img, img2, random_float_scalar

class Text2VideoFrameDataset(Dataset):
    """
    自定义视频帧数据集读取器（基础版）
    读取指定文件夹下的所有图片（按文件名排序），返回图片张量
    """
    def __init__(self, img_dir, csv_path, frame_id_col="frame index", move_col="move", base_col="base", max_time=5, fps=30, transform=None,embed_model_type="chinese-clip", embed_model_name="bert-base-chinese", token_seq_len=250, embed_dim=512):
        """
        :param img_dir: 图片文件夹路径（如 "./output/frames"）
        :param transform: 预处理变换（如缩放、归一化，可选）
        """
        # 1. 初始化参数
        self.img_dir = img_dir
        self.transform = transform
        # self.fps = fps
        self.fps = torch.tensor(fps, dtype=torch.float32)
        self.max_time = max_time

        self.csv_path = csv_path
        self.frame_id_col = frame_id_col
        self.move_col = move_col
        self.base_col = base_col

        self.embed_model_type = embed_model_type
        self.embed_model_name = embed_model_name
        self.pad_token_id = 0
        self.embed_dim = embed_dim
        self.token_seq_len = token_seq_len
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 加载嵌入模型和分词器
        # self.embed_model, self.tokenizer = self._load_embed_model()
        # self.tokenizer = AutoTokenizer.from_pretrained(self.embed_model_name)

        # 3. 读取CSV→解析中文→生成嵌入→建立帧信息映射
        self.frame_info_map = self._load_csv_and_generate_embeds()  # {帧编号: (move_embed, base_embed)}

        # 步骤1：筛选并提取符合frame_xxxx.png格式的文件及其数字编号
        img_files = []
        # 正则表达式：匹配frame_后接数字，以.png结尾的文件名（xxxx可为任意位数数字）
        pattern = re.compile(r'^frame_(\d+)\.png$', re.IGNORECASE)
        
        for file_name in os.listdir(img_dir):
            # 第一步：匹配frame_xxxx.png格式（严格匹配用户指定的命名规则）
            match = pattern.match(file_name)
            if match:
                # 提取数字编号（转为整数，用于排序）
                num = int(match.group(1))
                # 存储（数字编号，文件名，完整路径）
                img_files.append((num, file_name, os.path.join(img_dir, file_name)))
        
        # 步骤2：按数字编号升序排序
        # 按元组第一个元素（数字编号）排序，确保升序
        img_files_sorted = sorted(img_files, key=lambda x: x[0])
        
        # 步骤3：将排序后的完整路径存入self.img_paths
        self.img_paths = [item[2] for item in img_files_sorted]
        self.frame_nums = [item[0] for item in img_files_sorted]  # 新增：存储排序后的帧编号
        
        
        # 可选：打印验证信息
        # print(f"共找到 {len(self.img_paths)} 张frame_xxxx.png格式图片")
        # if self.img_paths:
        #     print(f"排序后前3张：{self.img_paths[:3]}")
        #     print(f"排序后后3张：{self.img_paths[-3:]}")
        
        # 3. 检查数据集是否为空
        if len(self.img_paths) == 0:
            raise ValueError(f"图片文件夹 {img_dir} 中未找到任何图片！")
        # 提前预处理所有图片（内存足够时优先，不足时可缓存到磁盘）
        self.preprocessed_imgs = []
        self.preprocessed_moves = []  
        self.preprocessed_bases = []  
        
        for frame_num, path in tqdm(zip(self.frame_nums, self.img_paths), 
                                    desc="预处理图片与帧信息"):
            # 预处理图片
            with Image.open(path).convert('RGB') as img:
                if self.transform:
                    img_tensor = self.transform(img)
                else:
                    img_tensor = img  # 若无transform，保留PIL图像
                self.preprocessed_imgs.append(img_tensor)

            # 新增：获取当前帧的move/base信息（无则用默认值）
            move, base = self.frame_info_map.get(frame_num, ("", ""))
            # 可根据需求转为张量（如move/base为数值），此处先保留原类型（字符串/数值）
            self.preprocessed_moves.append(move)
            self.preprocessed_bases.append(base)

    def _init_tokenizer(self):
        if self.tokenizer is None:
            print(f"初始化tokenizer，进程ID：{os.getpid()}")  # 打印进程ID
            self.tokenizer = AutoTokenizer.from_pretrained(self.embed_model_name)
    
    def _load_embed_model(self):
        """加载中文嵌入模型（根据类型选择Chinese-CLIP或中文Sentence-BERT）"""
        print(f"在 {self.device} 上加载嵌入模型：{self.embed_model_name}")
        if self.embed_model_type == "chinese-clip":
            # 加载Chinese-CLIP（多模态嵌入，适配文本-视频）
            tokenizer = AutoTokenizer.from_pretrained(self.embed_model_name)
            model = AutoModel.from_pretrained(self.embed_model_name).to(self.device).eval()
            return model, tokenizer
        
        elif self.embed_model_type == "sentence-bert":
            # 加载中文Sentence-BERT（通用语义嵌入，简单高效）
            model = SentenceTransformer(self.embed_model_name).to(self.device)
            tokenizer = None  # Sentence-BERT内置分词器，无需单独加载
            return model, tokenizer

    def _generate_text_embed(self, text_list):
        """批量生成中文文本嵌入（统一接口，适配两种模型）"""
        # 过滤空文本（避免编码错误）
        text_list = [str(text).strip() if pd.notna(text) else "" for text in text_list]
        with torch.no_grad():
            if self.embed_model_type == "chinese-clip":
                # Chinese-CLIP编码流程：分词→模型推理→提取全局嵌入
                inputs = self.tokenizer(
                    text_list,
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt"
                ).to(self.device)
                outputs = self.embed_model.get_text_features(**inputs)
                embeds = outputs / outputs.norm(dim=-1, keepdim=True)  # 归一化（提升稳定性）
            
            else:  # sentence-bert
                # 中文Sentence-BERT编码（内置分词，一步到位）
                embeds = self.embed_model.encode(
                    text_list,
                    convert_to_tensor=True,
                    device=self.device,
                    normalize_embeddings=True  # 归一化
                )
        
        # 确保嵌入维度正确
        if embeds.shape[1] != self.embed_dim:
            raise RuntimeError(f"嵌入维度不匹配：模型输出 {embeds.shape[1]} 维，预期 {self.embed_dim} 维")
        return embeds.cpu()  # 转移到CPU缓存，避免GPU显存占用

    def _tokenize_text(self, text):
        """
        核心函数：单文本分词 + Padding/truncation到指定长度
        :param text: 输入中文文本（如“行走”“空中”）
        :return: token_ids: 固定长度的token id序列 [token_seq_len]（torch张量）
        """
        # 先确保tokenizer已初始化（子进程中执行）
        self._init_tokenizer()
        # 过滤空文本
        # text = str(text).strip() if pd.notna(text) else ""
        
        # 分词+Padding/truncation（核心步骤）
        tokenized = self.tokenizer(
            text,
            padding="max_length",    # 填充到max_length
            truncation=True,         # 超过max_length则截断
            max_length=self.token_seq_len,  # 目标长度
            return_tensors="pt",     # 返回torch张量
            add_special_tokens=True  # 包含CLS/SEP等特殊token（可选，根据需求关闭）
        )
        
        # 提取token id序列，去除批量维度（[1, seq_len] → [seq_len]）
        token_ids = tokenized["input_ids"].squeeze(0)
        # 校验长度（确保是指定长度）
        assert token_ids.shape[0] == self.token_seq_len, f"分词后长度错误：{token_ids.shape[0]} ≠ {self.token_seq_len}"
        return token_ids
        
    def _load_csv_and_generate_embeds(self):
        """
        私有方法：读取CSV文件，校验必要列，建立「帧编号→(move, base)」映射
        :return: frame_info_map: dict，key=帧编号(int)，value=(move, base)
        """
        # 读取CSV
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV文件不存在：{self.csv_path}")
        
        try:
            df = pd.read_csv(self.csv_path,encoding='gbk')
        except Exception as e:
            raise RuntimeError(f"读取CSV失败：{str(e)}")

        # 校验必要列是否存在
        required_cols = [self.frame_id_col, self.move_col, self.base_col]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"CSV缺少必要列：{missing_cols}，需包含 {required_cols}")

        # 处理帧编号：统一转为整数（支持两种格式：1. "frame_0001" → 1；2. 直接是数字1）
        def parse_frame_num(frame_id):
            if isinstance(frame_id, str):
                # 匹配"frame_数字"格式（如frame_0005→5）
                match = re.search(r'frame_(\d+)', frame_id, re.IGNORECASE)
                if match:
                    return int(match.group(1))
                # 若为纯数字字符串（如"5"），直接转整数
                try:
                    return int(frame_id)
                except ValueError:
                    raise ValueError(f"帧编号格式不支持：{frame_id}（需为'frame_xxxx'或数字）")
            elif isinstance(frame_id, (int, float)):
                return int(frame_id)  # 若为数字，直接转整数
            else:
                raise ValueError(f"帧编号类型不支持：{type(frame_id)}（需为字符串或数字）")

        # 建立映射（去重：若同一帧编号有多个记录，取第一条）
        df["parsed_frame_num"] = df[self.frame_id_col].apply(parse_frame_num)
         # 批量生成嵌入（效率更高，避免单条处理）
        # print("批量生成中文move/base的嵌入编码...")
        # move_texts = df[self.move_col].tolist()
        # base_texts = df[self.base_col].tolist()
        # move_embeds = self._generate_text_embed(move_texts)  # [N, embed_dim]
        # base_embeds = self._generate_text_embed(base_texts+','+move_texts)  # [N, embed_dim]
        
        frame_info_map = {}
        for _, row in df.iterrows():
            frame_num = row["parsed_frame_num"]
            base_val = str(row[self.base_col]).strip() if pd.notna(row[self.base_col]) else ""
            move_val = str(row[self.move_col]).strip() if pd.notna(row[self.move_col]) else ""
            
            # 步骤2：安全拼接（仅当至少一个值非空时才加中文逗号，避免多余标点）
            if base_val and move_val:
                base_move_text = f"{base_val}，{move_val}"  # 都非空：拼接+中文逗号
            else:
                base_move_text = base_val + move_val  # 有一个为空：直接拼接，无多余标点
            # 分词+Padding
            move_token_ids = self._tokenize_text(move_val)
            base_token_ids = self._tokenize_text(base_move_text)  # 用清洗后的拼接文本
            # self.blank_tokens = self._tokenize_text("")
            # move_token_ids = self._tokenize_text(row[self.move_col])
            # base_token_ids = self._tokenize_text(row[self.base_col]+'，'+row[self.move_col])
            # 建立映射
            frame_info_map[frame_num] = (move_token_ids, base_token_ids)
        
        # 校验映射是否非空
        if not frame_info_map:
            raise ValueError(f"CSV中未解析到有效帧信息，请检查 {self.frame_id_col} 列格式")
        
        print(f"成功从CSV解析 {len(frame_info_map)} 个帧的move/base信息")
        return frame_info_map

    def __len__(self):
        """返回数据集总数（帧数）"""
        return len(self.img_paths)

    def __getitem__(self, idx):
        """
        根据索引读取单张图片
        :param idx: 帧索引（0~len-1）
        :return: img_tensor: 图片张量（shape: [C, H, W]）
                 frame_name: 帧文件名（可选，便于溯源）
        """
        # 1. 读取图片路径
        # random_float = torch.rand(()) * 5  # 标量tensor（shape: []），内存占用更小、生成更快
        # random_float_scalar = random_float.item()  # 提取原生float，避免张量乘法冗余
        # random_frame_num = int(random_float_scalar * self.fps)
        random_float_scalar = random.uniform(0, self.max_time)  # 直接生成原生float
        # random_interval = random.uniform(0, 1)  # 直接生成原生float
        random_frame_num = (random_float_scalar * self.fps).long()

        # ========== 优化2：用min函数简化边界判断，消除分支开销 ==========
        # 替代原有if条件判断，更简洁高效（避免分支预测开销，效果完全一致）
        max_possible_num = len(self.img_paths) - idx - 1
        random_frame_num = min(random_frame_num, max_possible_num)  # 自动截断到有效范围

        img = self.preprocessed_imgs[idx]
        img2 = self.preprocessed_imgs[idx + random_frame_num]
        # img2 = self.preprocessed_imgs[idx+int(random_interval*random_frame_num)]
        # frame_name = os.path.basename(img_path)
        
        # 3. 新增：获取对应帧的move/base信息（与图片索引对齐）
        move1 = self.preprocessed_moves[idx]
        base1 = self.preprocessed_bases[idx]
        move2 = self.preprocessed_moves[idx + random_frame_num]
        base2 = self.preprocessed_bases[idx + random_frame_num]

        # 4. 新增：根据需求转换move/base类型（如转为张量，示例：若为数值）
        # 若move/base是字符串，可跳过；若为数值，可转为torch张量：
        # if isinstance(move1, (int, float)):
        #     move1 = torch.tensor(move1, dtype=torch.float32)
        #     move2 = torch.tensor(move2, dtype=torch.float32)
        #     base1 = torch.tensor(base1, dtype=torch.float32)
        #     base2 = torch.tensor(base2, dtype=torch.float32)
        
        # 4. 返回数据（可按需返回帧序号/文件名）
        return img, img2, random_float_scalar, base1, base2

# ===================== 配套无cv2读取函数（无改动，完整保留，可直接用） =====================
def load_cifar_bin_frames(bin_path):
    """
    读取打包后的.bin文件，完美还原所有数据【无cv2依赖】
    返回值：frames_arr, frame_idx_arr
        frames_arr: numpy数组，形状 [N, h, w, c] N=总帧数，顺序和打包一致，RGB通道
        frame_idx_arr: numpy数组，形状 [N,] 对应每帧的原始帧索引，一一对应无错位
    """
    meta_path = bin_path.replace(".bin", "_meta.txt")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"元信息文件 {meta_path} 不存在！")
    meta_dict = {}
    with open(meta_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            k, v = line.strip().split(": ")
            meta_dict[k] = v
    w = int(meta_dict["frame_width"])
    h = int(meta_dict["frame_height"])
    c = int(meta_dict["channel"])
    total_frames = int(meta_dict["total_frames"])
    single_frame_bytes = int(meta_dict["single_frame_bytes"])
    pixel_bytes = w * h * c
    
    with open(bin_path, 'rb') as f:
        all_data = f.read()
    
    frames_arr = []
    frame_idx_arr = []
    # 读取也加tqdm进度条（可选，大数据量友好）
    for i in tqdm(range(total_frames), desc="【视频帧读取中】", total=total_frames, ncols=80):
        start = i * single_frame_bytes
        frame_idx = np.frombuffer(all_data[start:start+4], dtype=np.int32)[0]
        frame_flat = np.frombuffer(all_data[start+4:start+4+pixel_bytes], dtype=np.uint8)
        frame = frame_flat.reshape(h, w, c)
        frames_arr.append(frame)
        frame_idx_arr.append(frame_idx)
    
    frames_arr = np.array(frames_arr, dtype=np.uint8)
    frame_idx_arr = np.array(frame_idx_arr, dtype=np.int32)
    print(f"✅【读取完成】帧数据形状: {frames_arr.shape} | 帧索引形状: {frame_idx_arr.shape}")
    print(f"✅【读取完成】帧索引范围: {frame_idx_arr.min()} ~ {frame_idx_arr.max()}")
    print(f"✅【读取完成】通道格式: RGB (可直接用于PIL/Matplotlib/深度学习框架)")
    return frames_arr, frame_idx_arr

class Text2VideoDataset(Dataset):
    """
    自定义视频帧数据集读取器（基础版）
    读取指定文件夹下的所有图片（按文件名排序），返回图片张量
    """
    def __init__(self, img_dir=None, csv_path=None, bin_path=None, frame_id_col="frame index", move_col="move", base_col="base", max_time=5, fps=30, transform=None, ctransform=None,embed_model_type="chinese-clip", embed_model_name="/home/wangjzh/unsup_rep_learning/bert-base-chinese", token_seq_len=250, embed_dim=512):##bert-base-chinese
        """
        :param img_dir: 图片文件夹路径（如 "./output/frames"）
        :param transform: 预处理变换（如缩放、归一化，可选）
        """
        # 1. 初始化参数
        self.img_dir = img_dir
        self.transform = transform
        # self.fps = fps
        self.fps = torch.tensor(fps, dtype=torch.float32)
        self.max_time = max_time
        self.ctransform = ctransform

        self.csv_path = csv_path
        self.bin_path = bin_path
        self.frame_id_col = frame_id_col
        self.move_col = move_col
        self.base_col = base_col

        self.embed_model_type = embed_model_type
        self.embed_model_name = embed_model_name
        self.pad_token_id = 0
        self.embed_dim = embed_dim
        self.token_seq_len = token_seq_len
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 3. 读取CSV→解析中文→生成嵌入→建立帧信息映射
        self.frame_info_map = self._load_csv_and_generate_embeds()  # {帧编号: (move_embed, base_embed)}

        # 3. 核心新增：双模式加载逻辑 (BIN文件加载 或 原零散帧加载)
        self.img_paths = []  # 兼容原变量
        self.frame_nums = [] # 帧编号列表，核心变量
        self.preprocessed_imgs = []
        self.preprocessed_moves = []  
        self.preprocessed_bases = []  

        if self.bin_path is not None and os.path.exists(self.bin_path):
            # ========== ✅ 优先加载BIN打包文件 (极速模式) ==========
            self._load_data_from_bin()
        elif self.img_dir is not None and os.path.exists(self.img_dir):
            # ========== ✅ 原逻辑：加载零散帧文件 ==========
            self._load_data_from_imgdir()
        else:
            raise ValueError("必须传入 img_dir(零散帧文件夹) 或 bin_path(BIN打包文件) 其中一个！")

        # 检查数据集是否为空
        if len(self.preprocessed_imgs) == 0:
            raise ValueError(f"数据集加载失败，未找到有效帧数据！")
        self.min_len = len(self.preprocessed_imgs) if len(self.preprocessed_imgs)<len(self.preprocessed_bases) else len(self.preprocessed_bases)
        
    def _load_data_from_imgdir(self):
        """原零散帧加载逻辑，一字未改，完全保留"""
        img_files = []
        pattern = re.compile(r'^frame_(\d+)\.png$', re.IGNORECASE)
        
        for file_name in os.listdir(self.img_dir):
            match = pattern.match(file_name)
            if match:
                num = int(match.group(1))
                img_files.append((num, file_name, os.path.join(self.img_dir, file_name)))
        
        img_files_sorted = sorted(img_files, key=lambda x: x[0])
        self.img_paths = [item[2] for item in img_files_sorted]
        self.frame_nums = [item[0] for item in img_files_sorted]
        
        # 预处理图片+帧信息
        for frame_num, path in tqdm(zip(self.frame_nums, self.img_paths), 
                                    desc="预处理图片与帧信息 [零散帧模式]", total=len(self.img_paths)):
            with Image.open(path).convert('RGB') as img:
                if self.transform:
                    img_tensor = self.transform(img)
                else:
                    img_tensor = img
                self.preprocessed_imgs.append(img_tensor)

            move, base = self.frame_info_map.get(frame_num, ("", ""))
            self.preprocessed_moves.append(move)
            self.preprocessed_bases.append(base)

    def _load_data_from_bin(self):
        """✅ 核心新增：加载CIFAR格式BIN打包文件，完美适配你的打包逻辑，无cv2依赖"""
        print(f"【BIN模式】开始加载打包文件: {self.bin_path}")
        # 读取元信息文件
        meta_path = self.bin_path.replace(".bin", "_meta.txt")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"BIN元信息文件 {meta_path} 不存在！")
        
        meta_dict = {}
        with open(meta_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                k, v = line.strip().split(": ")
                meta_dict[k] = v
        w = int(meta_dict["frame_width"])
        h = int(meta_dict["frame_height"])
        c = int(meta_dict["channel"])
        total_frames = int(meta_dict["total_frames"])
        single_frame_bytes = int(meta_dict["single_frame_bytes"])
        pixel_bytes = w * h * c

        # 一次性读取所有二进制数据 (极速，磁盘仅一次IO)
        with open(self.bin_path, 'rb') as f:
            all_data = f.read()

        # 解析帧索引+帧像素数据，带tqdm进度条
        for i in tqdm(range(total_frames), desc="预处理图片与帧信息 [BIN极速模式]", total=total_frames):
            start = i * single_frame_bytes
            # 读取帧索引 (frame_idx)
            frame_idx = np.frombuffer(all_data[start:start+4], dtype=np.int32)[0]
            # 读取帧像素数据并还原为RGB图像
            frame_flat = np.frombuffer(all_data[start+4:start+4+pixel_bytes], dtype=np.uint8)
            frame_np = frame_flat.reshape(h, w, c)  # (h,w,3) RGB格式
            img = Image.fromarray(frame_np).convert('RGB')

            # 图片预处理，和原逻辑完全一致
            if self.transform:
                img_tensor = self.transform(img)
            else:
                img_tensor = img
            self.preprocessed_imgs.append(img_tensor)
            
            # 帧编号和move/base信息匹配，和原逻辑完全一致
            self.frame_nums.append(frame_idx)
            move, base = self.frame_info_map.get(frame_idx, (torch.zeros(self.token_seq_len).long(), torch.zeros(self.token_seq_len).long()))#("", "")
            self.preprocessed_moves.append(move)
            self.preprocessed_bases.append(base)
        
        print(f"【BIN模式】加载完成！共解析 {len(self.frame_nums)} 帧，帧索引范围: {min(self.frame_nums)} ~ {max(self.frame_nums)}")

    def _init_tokenizer(self):
        if self.tokenizer is None:
            print(f"初始化tokenizer，进程ID：{os.getpid()}")  # 打印进程ID
            self.tokenizer = AutoTokenizer.from_pretrained(self.embed_model_name)
    

    def _tokenize_text(self, text):
        """
        核心函数：单文本分词 + Padding/truncation到指定长度
        :param text: 输入中文文本（如“行走”“空中”）
        :return: token_ids: 固定长度的token id序列 [token_seq_len]（torch张量）
        """
        # 先确保tokenizer已初始化（子进程中执行）
        self._init_tokenizer()
        # 过滤空文本
        # text = str(text).strip() if pd.notna(text) else ""
        
        # 分词+Padding/truncation（核心步骤）
        tokenized = self.tokenizer(
            text,
            padding="max_length",    # 填充到max_length
            truncation=True,         # 超过max_length则截断
            max_length=self.token_seq_len,  # 目标长度
            return_tensors="pt",     # 返回torch张量
            add_special_tokens=True  # 包含CLS/SEP等特殊token（可选，根据需求关闭）
        )
        
        # 提取token id序列，去除批量维度（[1, seq_len] → [seq_len]）
        token_ids = tokenized["input_ids"].squeeze(0)
        # 校验长度（确保是指定长度）
        assert token_ids.shape[0] == self.token_seq_len, f"分词后长度错误：{token_ids.shape[0]} ≠ {self.token_seq_len}"
        return token_ids
        
    def _load_csv_and_generate_embeds(self):
        """
        私有方法：读取CSV文件，校验必要列，建立「帧编号→(move, base)」映射
        :return: frame_info_map: dict，key=帧编号(int)，value=(move, base)
        """
        # 读取CSV
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV文件不存在：{self.csv_path}")
        
        try:
            df = pd.read_csv(self.csv_path,encoding='gbk')
        except Exception as e:
            raise RuntimeError(f"读取CSV失败：{str(e)}")

        # 校验必要列是否存在
        required_cols = [self.frame_id_col, self.move_col, self.base_col]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"CSV缺少必要列：{missing_cols}，需包含 {required_cols}")

        # 处理帧编号：统一转为整数（支持两种格式：1. "frame_0001" → 1；2. 直接是数字1）
        def parse_frame_num(frame_id):
            if isinstance(frame_id, str):
                # 匹配"frame_数字"格式（如frame_0005→5）
                match = re.search(r'frame_(\d+)', frame_id, re.IGNORECASE)
                if match:
                    return int(match.group(1))
                # 若为纯数字字符串（如"5"），直接转整数
                try:
                    return int(frame_id)
                except ValueError:
                    raise ValueError(f"帧编号格式不支持：{frame_id}（需为'frame_xxxx'或数字）")
            elif isinstance(frame_id, (int, float)):
                return int(frame_id)  # 若为数字，直接转整数
            else:
                raise ValueError(f"帧编号类型不支持：{type(frame_id)}（需为字符串或数字）")

        # 建立映射（去重：若同一帧编号有多个记录，取第一条）
        df["parsed_frame_num"] = df[self.frame_id_col].apply(parse_frame_num)
        
        frame_info_map = {}
        for _, row in df.iterrows():
            frame_num = row["parsed_frame_num"]
            base_val = str(row[self.base_col]).strip() if pd.notna(row[self.base_col]) else ""
            move_val = str(row[self.move_col]).strip() if pd.notna(row[self.move_col]) else ""
            
            # 步骤2：安全拼接（仅当至少一个值非空时才加中文逗号，避免多余标点）
            if base_val and move_val:
                base_move_text = f"{base_val}，{move_val}"  # 都非空：拼接+中文逗号
            else:
                base_move_text = base_val + move_val  # 有一个为空：直接拼接，无多余标点
            # 分词+Padding
            move_token_ids = self._tokenize_text(move_val)
            base_token_ids = self._tokenize_text(base_move_text)  # 用清洗后的拼接文本
    
            # 建立映射
            frame_info_map[frame_num] = (move_token_ids, base_token_ids)
        
        # 校验映射是否非空
        if not frame_info_map:
            raise ValueError(f"CSV中未解析到有效帧信息，请检查 {self.frame_id_col} 列格式")
        
        print(f"成功从CSV解析 {len(frame_info_map)} 个帧的move/base信息")
        return frame_info_map

    def __len__(self):
        """返回数据集总数（帧数）"""
        return self.min_len

    def __getitem__(self, idx):
        """
        根据索引读取单张图片
        :param idx: 帧索引（0~len-1）
        :return: img_tensor: 图片张量（shape: [C, H, W]）
                 frame_name: 帧文件名（可选，便于溯源）
        """
        # 1. 读取图片路径
        # random_float = torch.rand(()) * 5  # 标量tensor（shape: []），内存占用更小、生成更快
        # random_float_scalar = random_float.item()  # 提取原生float，避免张量乘法冗余
        # random_frame_num = int(random_float_scalar * self.fps)
        # random_float_scalar = random.uniform(0, self.max_time)  # 直接生成原生float
        random_float_scalar = abs(random.gauss(0, self.max_time/2))  # 直接生成原生float
        
        # random_interval = random.uniform(0, 1)  # 直接生成原生float
        random_frame_num = (random_float_scalar * self.fps).long()

        # ========== 优化2：用min函数简化边界判断，消除分支开销 ==========
        # 替代原有if条件判断，更简洁高效（避免分支预测开销，效果完全一致）
        # max_possible_num = len(self.min_len) - idx - 1
        max_possible_num = self.min_len - idx - 1
        random_frame_num = min(random_frame_num, max_possible_num)  # 自动截断到有效范围

        img = self.preprocessed_imgs[idx]
        img2 = self.preprocessed_imgs[idx + random_frame_num]
        img1 = self.preprocessed_imgs[idx + int(random_frame_num/2)]
        # img2 = self.preprocessed_imgs[idx+int(random_interval*random_frame_num)]
        # frame_name = os.path.basename(img_path)
        
        # 3. 新增：获取对应帧的move/base信息（与图片索引对齐）
        move1 = self.preprocessed_moves[idx]
        base1 = self.preprocessed_bases[idx]
        move2 = self.preprocessed_moves[idx + random_frame_num]
        base2 = self.preprocessed_bases[idx + random_frame_num]

        # 4. 新增：根据需求转换move/base类型（如转为张量，示例：若为数值）
        # 若move/base是字符串，可跳过；若为数值，可转为torch张量：
        # if isinstance(move1, (int, float)):
        #     move1 = torch.tensor(move1, dtype=torch.float32)
        #     move2 = torch.tensor(move2, dtype=torch.float32)
        #     base1 = torch.tensor(base1, dtype=torch.float32)
        #     base2 = torch.tensor(base2, dtype=torch.float32)
        if not isinstance(base1, torch.Tensor) or not isinstance(base2, torch.Tensor):
            print(f"⚠️【Dataset源头异常】帧编号: {idx} | base1={base1}")
            print(f"⚠️【Dataset源头异常】帧编号: {idx + random_frame_num} | base2={base2}")
            base1 = self.preprocessed_bases[0]
            base2 = self.preprocessed_bases[0]
        if self.ctransform:
            return img, self.ctransform(img),img1, img2, random_float_scalar, base1, base2
        else:
            return img, img1, img2, random_float_scalar, base1, base2
        

class VideoFrameDataset(Dataset):
    """
    自定义视频帧数据集读取器（基础版）
    读取指定文件夹下的所有图片（按文件名排序），返回图片张量
    """
    def __init__(self, img_dir, transform=None):
        """
        :param img_dir: 图片文件夹路径（如 "./output/frames"）
        :param transform: 预处理变换（如缩放、归一化，可选）
        """
        # 1. 初始化参数
        self.img_dir = img_dir
        self.transform = transform
        
        # 2. 获取所有图片路径，按文件名排序（保证帧顺序）
        self.img_paths = []
        # 遍历文件夹，筛选图片格式（支持png/jpg/jpeg/bmp）
        for file_name in sorted(os.listdir(img_dir)):
            if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                self.img_paths.append(os.path.join(img_dir, file_name))
        
        # 3. 检查数据集是否为空
        if len(self.img_paths) == 0:
            raise ValueError(f"图片文件夹 {img_dir} 中未找到任何图片！")

    def __len__(self):
        """返回数据集总数（帧数）"""
        return len(self.img_paths)

    def __getitem__(self, idx):
        """
        根据索引读取单张图片
        :param idx: 帧索引（0~len-1）
        :return: img_tensor: 图片张量（shape: [C, H, W]）
                 frame_name: 帧文件名（可选，便于溯源）
        """
        # 1. 读取图片路径
        img_path = self.img_paths[idx]
        frame_name = os.path.basename(img_path)
        
        # 2. 读取图片（PIL默认RGB格式，避免OpenCV的BGR格式问题）
        try:
            img = Image.open(img_path).convert('RGB')  # 强制转RGB（避免灰度图维度异常）
        except Exception as e:
            raise RuntimeError(f"读取图片失败 {img_path}：{str(e)}")
        
        # 3. 应用预处理变换（如缩放、转张量、归一化）
        if self.transform:
            img = self.transform(img)
        
        # 4. 返回数据（可按需返回帧序号/文件名）
        return img, frame_name

        
# ------------------- 测试读取 -------------------
# if __name__ == "__main__":
#     # 预处理配置（按需调整）
#     transform = transforms.Compose([
#         transforms.Resize((256, 256)),  # 缩放为256x256
#         transforms.ToTensor(),  # 转为张量（0~1，shape: [3, H, W]）
#         transforms.Normalize(mean=[0.485, 0.456, 0.406],  # 归一化（ImageNet均值/方差）
#                              std=[0.229, 0.224, 0.225])
#     ])
    
#     # 初始化数据集（替换为你的视频帧文件夹路径）
#     dataset = VideoFrameDataset(
#         img_dir="./output/frames",  # 视频帧图片文件夹
#         transform=transform
#     )
    
#     # 打印数据集信息
#     print(f"数据集总数（帧数）：{len(dataset)}")
    
#     # 读取第0帧测试
#     img_tensor, frame_name = dataset[0]
#     print(f"第0帧：文件名={frame_name}，张量形状={img_tensor.shape}")


class VideoFrameWithLabelDataset(Dataset):
    """
    自定义视频帧数据集（进阶版）：支持从CSV读取标签
    CSV文件格式（示例）：
    frame_name,label
    frame_0001.png,0
    frame_0002.png,0
    frame_0003.png,1
    """
    def __init__(self, img_dir, label_csv, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        
        # 1. 读取CSV标签文件
        self.label_df = pd.read_csv(label_csv)
        # 建立文件名→标签的映射（方便快速查找）
        self.label_map = dict(zip(self.label_df['frame_name'], self.label_df['label']))
        
        # 2. 获取图片路径（仅保留CSV中存在的图片）
        self.img_paths = []
        self.valid_frame_names = []
        for file_name in sorted(os.listdir(img_dir)):
            if file_name.lower().endswith(('.png', '.jpg', '.jpeg')) and file_name in self.label_map:
                self.img_paths.append(os.path.join(img_dir, file_name))
                self.valid_frame_names.append(file_name)
        
        if len(self.img_paths) == 0:
            raise ValueError("无匹配的图片-标签对！")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        frame_name = self.valid_frame_names[idx]
        
        # 读取图片
        img = Image.open(img_path).convert('RGB')
        
        # 读取标签
        label = self.label_map[frame_name]
        
        # 预处理
        if self.transform:
            img = self.transform(img)
        
        # 返回：图片张量、标签、文件名
        return img, label, frame_name

class CusImgPair(Dataset):
    def __init__(self, root: str, train=True, transform=None):
        self.train = train
        self.transform = transform
        self.targets = []
        self.data = []
        self.root = root
        if root is not None:
            if train:
                self.class_data = glob.glob(root + "/train/*")
            else:
                self.class_data = glob.glob(root + "/val/*")
            self.data = self.class_data
            self.targets = pd.read_csv(root+'/target.csv')
            # self.data.append(pair_data[j])
            pass

    def __getitem__(self, index):
        img = Image.open(self.root+'/val/'+self.targets['0'][index]).convert('RGB')
        target = self.targets['1'][index]
        if self.transform is not None:
            img_1 = self.transform(img)
            if self.train:
                img_2 = self.transform(img)
                return img_1, img_2, target
            else:
                return img_1, target

    def __len__(self):
        return len(self.data)


class CustomDatasetDivByFolder(Dataset):
    def __init__(self, root: str, train=True, subset=None, transform=None, onehot=False):
        self.train = train
        self.transform = transform
        self.targets = []
        self.data = []
        label_type=[0,2,0,1,3]
        if root is not None:
            self.class_data = glob.glob(root + "/*")
            label_index=-1
            for i in range(len(self.class_data)):
                pair_data = glob.glob(self.class_data[i] + "/*")
                if len(pair_data) == 0:
                    continue
                label_index += 1
                if subset is not None and label_index != subset:
                    continue  
                print(self.class_data[i])          
                if train:
                    length = int(0.8 * len(pair_data))
                    offset = 0
                else:
                    length = len(pair_data)
                    offset = int(0.8 * len(pair_data))
                for j in range(offset, length):
                    if onehot:
                        label = torch.zeros(17)
                        label[label_index] = 1
                    else:
                        label = label_type[label_index]
                    self.targets.append(label)
                    # self.targets.append(torch.randint(0,17,[1]))
                    self.data.append(pair_data[j])

    def __getitem__(self, index):
        img = Image.open(self.data[index]).convert('RGB')
        # plt.imshow(img)
        # plt.show()
        target = self.targets[index]
        if self.transform is not None:
            img_1 = self.transform(img)
            # img_2 = self.transform(img)
            # a = img_1.transpose(2, 0)
            # b = a.transpose(0, 1)
            # plt.imshow(b)
            # plt.show()
            if self.train:
                return img_1, target
            else:
                return img_1, target

    def __len__(self):
        return len(self.data)

class CustomDatasetDivByFile(Dataset):
    def __init__(self, root: str, train=True, transform=None, onehot=False, test_class=None, prefix=''):
        self.train = train
        self.transform = transform
        self.prefix = prefix
        self.targets = []
        if root is not None:
            targets = pd.read_csv(root+'/target_40.csv')#target_long_tail
            if train:
                self.targets = targets.loc[targets['2'] == 0]
                self.targets.reset_index(drop=True, inplace=True)
            elif test_class is None:
                self.targets = targets.loc[targets['2'] == 1]
                self.targets.reset_index(drop=True, inplace=True)
            else:
                self.targets = targets.loc[(targets['1'] == test_class)&(targets['2'] == 1)]
                self.targets.reset_index(drop=True, inplace=True)


    def __getitem__(self, index):
        img = Image.open(self.prefix+self.targets['0'][index]).convert('RGB')
        target = self.targets['1'][index]
        
        if self.transform is not None:
            img_1 = self.transform(img)
            if self.train:
                return img_1, target
            else:
                return img_1, target

    def dec2bin(self, decimal):
        decimal = torch.floor(decimal*255)
        size = decimal.size()
        input = decimal.reshape(size[0],size[1]*size[2])
        bin = torch.zeros([8*size[0],size[1]*size[2]])
        for i in range(size[0]):
            for j in range(size[1]*size[2]):
                cur_bin = []
                cur_dec = input[i][j]
                while cur_dec > 1:
                    cur_bin.append(cur_dec % 2)
                    cur_dec = int(cur_dec / 2)
                cur_bin.append(cur_dec % 2)
                for k in range(8):
                    if len(cur_bin)>0:
                        bin[i*8+7-k][j] = cur_bin.pop()
        bin = 2*(bin-0.5)
        return bin.reshape(8*size[0],size[1],size[2])

    def __len__(self):
        return self.targets.shape[0]