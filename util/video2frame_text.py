import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 全局镜像源，优先走国内镜像
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'  # 关闭遥测，避免额外请求
# import cv2
import csv
import whisper
import pandas as pd
from PIL import Image
from pydub import AudioSegment
## sudo pip install moviepy==1.0.3
import moviepy.editor as mp
from moviepy.editor import VideoFileClip
# import warnings
# warnings.filterwarnings('ignore')  # 屏蔽无关警告，日志更整洁
import json
import wave
import audioop
import numpy as np
from decord import VideoReader, cpu
from tqdm import tqdm  # 仅新增这个导入，无其他依赖
# # 原有依赖
# sudo pip install pillow opencv-python
# # 新增音频/语音识别/声纹依赖（核心）
# sudo pip install openai-whisper pydub ffmpeg-python decord
# # 下载whisper轻量模型（识别快+准确率高，带标点，首选small模型）
# sudo whisper download small


# ===================== 全局配置（按需修改） =====================
# whisper语音识别模型：tiny/base/small/medium/large，small性价比最高（带标点+快+准）
WHISPER_MODEL = "large"
# 声纹特征标注的预训练模型（pyannote官方授权，无需训练，直接用）
PYANNOTE_AUTH_TOKEN = "https://huggingface.co/pyannote/speaker-diarization-3.1"  # 免费获取：https://huggingface.co/pyannote/speaker-diarization-3.1
# 语音识别语言（中文必设，提升准确率）
ASR_LANGUAGE = "Chinese"
SAMPLE_RATE = 16000                   # 数据集音频采样率（TTS标准）
DATASET_ROOT = "../data/yz_miss_dumb/speech_dataset" # 文本语音数据集根目录
# 【声纹特征配置】完美满足你的需求：可手动指定/批量配置，无需任何依赖
# 可选值参考：gender[女/男/中性/多角色]，tone[甜美/清脆/温柔/沉稳/沙哑/干练]，age[年轻/中年/老年/少年]
VOICE_PRINT_LABEL = {
    "gender": "女",  # 声纹标注-性别
    "tone": "清晰",  # 声纹标注-音色
    "age": "25-35"   # 声纹标注-年龄
}

# ===================== 1. 视频逐帧提取 (原版函数，无修改) =====================
def video_to_frames(video_path, output_dir, img_format="png"):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在：{video_path}")
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}（格式不支持/路径错误）")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"【抽帧】视频信息：帧率={fps:.1f} | 总帧数={total_frames} | 分辨率={width}x{height}")
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img_name = f"frame_{str(frame_count + 1).zfill(6)}.{img_format}"
        img_path = os.path.join(output_dir, img_name)
        cv2.imwrite(img_path, frame)
        
        if (frame_count + 1) % 100 == 0 or (frame_count + 1) == total_frames:
            progress = (frame_count + 1) / total_frames * 100
            print(f"【抽帧】进度：{frame_count + 1}/{total_frames} ({progress:.1f}%)")
        frame_count += 1
    cap.release()
    print(f"【抽帧】完成！共保存 {frame_count} 张图片 → {output_dir}\n")

# ===================== 2. MoviePy版抽帧 (原版函数，无修改，兼容更多视频格式) =====================
def video_to_frames_moviepy(video_path, output_dir, img_format="png", start_id=1):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在：{video_path}")
    os.makedirs(output_dir, exist_ok=True)
    
    with VideoFileClip(video_path) as clip:
        fps = clip.fps
        total_frames = int(clip.duration * fps)
        print(f"【抽帧】视频信息：帧率={fps:.1f} | 总帧数={total_frames} | 分辨率={clip.size}")
        
        for frame_idx, frame in enumerate(clip.iter_frames(), start=start_id):
            img_name = f"frame_{str(frame_idx).zfill(6)}.{img_format}"
            img_path = os.path.join(output_dir, img_name)
            img = Image.fromarray(frame)
            img.save(img_path)

            if frame_idx % 100 == 0 or frame_idx == total_frames:
                progress = frame_idx / total_frames * 100
                print(f"【抽帧】进度：{frame_idx}/{total_frames} ({progress:.1f}%)")
    
    print(f"【抽帧】完成！共保存 {frame_idx-start_id+1} 张图片 → {output_dir}\n")
    return frame_idx

# ===================== 3. 批量resize图片 (原版函数，无修改) =====================
def batch_resize_images(input_folder, output_folder, target_size, img_format=None):
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"输入文件夹不存在：{input_folder}")
    os.makedirs(output_folder, exist_ok=True)
    supported_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.PNG', '.JPG', '.JPEG', '.BMP')
    image_files = [f for f in os.listdir(input_folder) if f.endswith(supported_formats) and os.path.isfile(os.path.join(input_folder, f))]
    
    if not image_files:
        print(f"【Resize】未找到支持的图片文件！")
        return
    
    total_image_count = len(image_files)
    success_count = 0
    print(f"【Resize】共找到 {total_image_count} 张图片，目标尺寸 {target_size}")
    
    for img_idx, img_basename in enumerate(image_files, start=1):
        input_img_path = os.path.join(input_folder, img_basename)
        img_name, img_ext = os.path.splitext(img_basename)
        img_ext_lower = img_ext.lower()
        try:
            with Image.open(input_img_path) as img:
                resized_img = img.resize(target_size, Image.Resampling.LANCZOS)
                if (img_format is not None and img_format.lower() == 'jpg') or (img_format is None and img_ext_lower in ('.jpg', '.jpeg')):
                    if resized_img.mode in ('RGBA', 'P'):
                        resized_img = resized_img.convert('RGB')
                if img_format is not None:
                    output_ext = f".{img_format.lower()}"
                    output_img_name = f"{img_name}{output_ext}"
                else:
                    output_img_name = img_basename
                output_img_path = os.path.join(output_folder, output_img_name)
                resized_img.save(output_img_path)
                success_count += 1
                if img_idx % 100 == 0:
                    print(f"【Resize】进度：{img_idx}/{total_image_count}")
        except Exception as e:
            print(f"【Resize】失败：{img_basename} → {str(e)}")
            continue
    print(f"【Resize】完成！成功：{success_count} | 失败：{total_image_count-success_count}\n")

# ===================== 4. 音频提取+语音识别核心函数 (无任何冲突依赖) =====================
def extract_audio_from_video(video_path, temp_audio="temp_audio.wav"):
    """从视频提取音频 - 输出标准单声道WAV，适配TTS训练"""
    with VideoFileClip(video_path) as clip:
        audio = clip.audio
        audio.write_audiofile(temp_audio, codec='pcm_s16le', fps=SAMPLE_RATE)
    # 转单声道+标准化采样率
    sound = AudioSegment.from_wav(temp_audio)
    sound = sound.set_channels(1).set_frame_rate(SAMPLE_RATE)
    sound.export(temp_audio, format="wav")
    return temp_audio, clip.fps, clip.duration

def load_audio_numpy(audio_path, target_sr=16000):
    """
    纯Python加载WAV音频为numpy数组，完全替代Whisper内部的load_audio(调用ffmpeg)
    返回：shape为(n,)的float32数组，值域[-1, 1]，适配Whisper模型输入要求
    """
    with wave.open(audio_path, 'rb') as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        audio_bytes = wf.readframes(n_frames)

    # 转为numpy数组 (16bit PCM -> float32 [-1,1])
    if sampwidth == 2:
        dtype = np.int16
    else:
        dtype = np.int32
    audio = np.frombuffer(audio_bytes, dtype=dtype).astype(np.float32) / 32768.0

    # 转单声道
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    # 重采样到目标采样率
    if sr != target_sr:
        audio = AudioSegment(
            audio_bytes,
            frame_rate=sr,
            sample_width=sampwidth,
            channels=channels
        ).set_frame_rate(target_sr).get_array_of_samples()
        audio = np.array(audio).astype(np.float32) / 32768.0

    return audio
    
def speech_to_text_with_timestamp(audio_path):
    """
    语音转文字 - OpenAI Whisper 核心，带精准时间戳+完整中文标点符号
    ✅ 核心修复：彻底绕过Whisper内部的ffmpeg调用，根治报错！
    ✅ 功能/返回值/输出格式 与原代码完全一致，无任何修改
    """
    model = whisper.load_model(WHISPER_MODEL)
    # ✅ 关键修复：用纯Python加载音频为numpy数组，而不是传路径让Whisper自己加载
    audio_numpy = load_audio_numpy(audio_path, target_sr=SAMPLE_RATE)
    # ✅ 直接传入numpy数组给transcribe，Whisper不会再调用任何外部程序！
    result = model.transcribe(
        audio_numpy, 
        language=ASR_LANGUAGE, 
        fp16=False, 
        word_timestamps=False
    )
    full_text = result["text"].strip()
    text_segments = []
    for seg in result["segments"]:
        text_segments.append({
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "text": seg["text"].strip()
        })
    return full_text, text_segments
    
# def speech_to_text_with_timestamp(audio_path):
#     """语音转文字 - OpenAI Whisper 核心，带精准时间戳+完整中文标点符号"""
#     model = whisper.load_model(WHISPER_MODEL)
#     result = model.transcribe(audio_path, language=ASR_LANGUAGE, fp16=False, word_timestamps=False)
#     full_text = result["text"].strip()
#     text_segments = []
#     for seg in result["segments"]:
#         text_segments.append({
#             "start": round(seg["start"], 2),
#             "end": round(seg["end"], 2),
#             "text": seg["text"].strip()
#         })
#     return full_text, text_segments

def gen_frame_text_csv1(segments, fps, total_frames, save_dir,full_text):
    """生成 帧数-文字 映射CSV + 完整文本TXT，带声纹标注"""
    csv_path = os.path.join(save_dir, "frame_text_mapping.csv")
    txt_path = os.path.join(save_dir, "full_recognized_text.txt")
    voice_label = VOICE_PRINT_LABEL

    # 保存完整文本+声纹标注
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("===== 语音声纹特征标注 =====\n")
        f.write(f"性别：{voice_label['gender']}\n音色：{voice_label['tone']}\n年龄：{voice_label['age']}\n")
        f.write("===== 完整语音识别文本（含标点符号） =====\n")
        # f.write("".join([s["text"] for s in segments]))
        f.write(full_text)

    # 保存帧数-文字映射表
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_id", "text_content", "voice_gender", "voice_tone", "voice_age"])
        frame_text = [""] * (total_frames + 1) # 帧ID从1开始
        
        for seg in segments:
            start_frame = int(seg["start"] * fps) + 1
            end_frame = min(int(seg["end"] * fps) + 1, total_frames)
            for fid in range(start_frame, end_frame+1):
                frame_text[fid] = seg["text"]
        
        for fid in range(1, total_frames+1):
            writer.writerow([fid, frame_text[fid], voice_label['gender'], voice_label['tone'], voice_label['age']])
    
    print(f"✅ 帧数文字映射表 → {csv_path}")
    print(f"✅ 完整识别文本 → {txt_path}\n")

def gen_tts_dataset1(audio_path, segments, video_name, save_root):
    """生成 标准文本语音数据集，可直接用于TTS模型训练"""
    os.makedirs(save_root, exist_ok=True)
    sample_dir = os.path.join(save_root, "samples")
    os.makedirs(sample_dir, exist_ok=True)
    sound = AudioSegment.from_wav(audio_path)
    voice_label = VOICE_PRINT_LABEL
    sample_meta = []

    # 避免样本ID重复
    exist_samples = len([f for f in os.listdir(sample_dir) if f.startswith("sample_")])
    
    # 逐段切分音频生成样本
    for idx, seg in enumerate(segments):
        sid = f"sample_{str(exist_samples+idx+1).zfill(4)}"
        s_dir = os.path.join(sample_dir, sid)
        os.makedirs(s_dir, exist_ok=True)

        # 保存音频片段
        start_ms = seg["start"] * 1000
        end_ms = seg["end"] * 1000
        audio_seg = sound[start_ms:end_ms]
        audio_save = os.path.join(s_dir, "audio.wav")
        audio_seg.export(audio_save, format="wav")

        # 保存对应文本
        text_save = os.path.join(s_dir, "text.txt")
        with open(text_save, "w", encoding="utf-8") as f:
            f.write(seg["text"])

        # 保存元数据json
        meta_info = {
            "sample_id": sid,
            "source_video": video_name,
            "text": seg["text"],
            "start_time": seg["start"],
            "end_time": seg["end"],
            "duration": round(seg["end"]-seg["start"],2),
            "gender": voice_label["gender"],
            "tone": voice_label["tone"],
            "age": voice_label["age"],
            "sample_rate": SAMPLE_RATE,
            "channels": 1
        }
        meta_save = os.path.join(s_dir, "metadata.json")
        with open(meta_save, "w", encoding="utf-8") as f:
            json.dump(meta_info, f, ensure_ascii=False, indent=2)
        
        sample_meta.append(meta_info)
        # print(f"✅ 生成数据集样本：{sid} | {seg['text'][:30]}...")
    
    # 生成数据集总索引CSV
    csv_total = os.path.join(save_root, "dataset_total.csv")
    with open(csv_total, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "audio_path", "text", "gender", "tone", "age", "duration"])
        all_samples = [f for f in os.listdir(sample_dir) if f.startswith("sample_")]
        for s in all_samples:
            m_path = os.path.join(sample_dir, s, "metadata.json")
            with open(m_path, "r", encoding="utf-8") as mf:
                m = json.load(mf)
                writer.writerow([m["sample_id"], os.path.join("samples",s,"audio.wav"), m["text"], m["gender"], m["tone"], m["age"], m["duration"]])
    print(f"✅ 数据集总索引 → {csv_total}\n")
    return sample_meta

def gen_frame_text_csv(segments, fps, total_frames, save_dir, full_text, video_idx, global_start_frame):
    """
    ✅ 多个视频 → 只生成 1个 frame_text_mapping.csv 文件
    ✅ 帧ID：全局连续编号（和视频抽帧的frame_000001.png完全对齐，无缝衔接）
    ✅ 逻辑：文件不存在则创建+写表头；文件存在则直接追加数据，永不覆盖、永不重置
    ✅ 额外：每个视频生成独立带编号的完整文本TXT（带全标点，方便查看单视频文字）
    """
    # ===== 1. 全局唯一文件，所有视频共用这1个 =====
    csv_path = os.path.join(save_dir, "frame_text_mapping.csv")
    # ===== 2. 每个视频独立的完整带标点文本TXT（方便查看，不影响主文件） =====
    txt_name = f"full_recognized_text_{str(video_idx).zfill(3)}.txt"
    txt_path = os.path.join(save_dir, txt_name)
    voice_label = VOICE_PRINT_LABEL

    # ===== 保存当前视频的完整带标点文本（独立文件，不影响主映射表） =====
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"===== 第{video_idx}个视频 语音声纹特征标注 =====\n")
        f.write(f"性别：{voice_label['gender']}\n音色：{voice_label['tone']}\n年龄：{voice_label['age']}\n")
        f.write(f"===== 完整语音识别文本（含完整标点符号，无删减） =====\n")
        f.write(full_text)
    print(f"✅ 第{video_idx}个视频完整带标点文本 → {txt_path}")

    # ===== 核心：全局连续帧ID 写入+追加逻辑 =====
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "w", encoding="utf-8", newline="") if not file_exists else open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        # 只在文件首次创建时，写入1次表头
        if not file_exists:
            writer.writerow(["frame_id", "text_content", "voice_gender", "voice_tone", "voice_age"])
        
        # 关键：帧ID = 全局起始帧ID + 视频内帧ID → 实现全局连续，和抽帧完全对齐
        frame_text = [""] * (total_frames + 1) # 视频内帧ID从1开始
        for seg in segments:
            video_start_frame = int(seg["start"] * fps) + 1
            video_end_frame = min(int(seg["end"] * fps) + 1, total_frames)
            for fid_in_video in range(video_start_frame, video_end_frame+1):
                frame_text[fid_in_video] = seg["text"]
        
        # 写入数据：全局连续帧ID
        for fid_in_video in range(1, total_frames+1):
            global_frame_id = global_start_frame + fid_in_video - 1 # 核心：全局连续无断层
            writer.writerow([global_frame_id, frame_text[fid_in_video], voice_label['gender'], voice_label['tone'], voice_label['age']])
    
    print(f"✅ 第{video_idx}个视频帧数据已追加到全局映射表 → {csv_path} (全局帧ID范围：{global_start_frame} ~ {global_start_frame+total_frames-1})\n")

# ===================== ✅ 核心修改2：全局唯一dataset_total.csv 【全局连续样本ID，多视频追加，单文件】 =====================
def gen_tts_dataset(audio_path, segments, video_name, save_root, video_idx):
    """
    ✅ 多个视频 → 只生成 1个 dataset_total.csv 全局总表
    ✅ 样本ID：全局连续编号（sample_0001 ~ sample_9999，累加不重置，所有视频共用）
    ✅ 逻辑：文件不存在则创建+写表头；文件存在则追加数据，永不覆盖、单文件到底
    ✅ 所有样本保存在 samples 文件夹，全局唯一命名，无重复
    """
    os.makedirs(save_root, exist_ok=True)
    sample_dir = os.path.join(save_root, "samples")
    os.makedirs(sample_dir, exist_ok=True)
    sound = AudioSegment.from_wav(audio_path)
    voice_label = VOICE_PRINT_LABEL
    sample_meta = []

    # ===== 全局连续样本ID：统计已有样本数，累加生成，永不重复 =====
    exist_samples = len([f for f in os.listdir(sample_dir) if f.startswith("sample_")])
    
    # ===== 逐段生成样本 =====
    for idx, seg in enumerate(segments):
        sid = f"sample_{str(exist_samples+idx+1).zfill(5)}"
        s_dir = os.path.join(sample_dir, sid)
        os.makedirs(s_dir, exist_ok=True)

        # 保存音频片段
        start_ms = seg["start"] * 1000
        end_ms = seg["end"] * 1000
        audio_seg = sound[start_ms:end_ms]
        audio_save = os.path.join(s_dir, "audio.wav")
        audio_seg.export(audio_save, format="wav")

        # 保存带标点的文本
        text_save = os.path.join(s_dir, "text.txt")
        with open(text_save, "w", encoding="utf-8") as f:
            f.write(seg["text"])

        # 样本元数据
        meta_info = {
            "sample_id": sid,
            "source_video": video_name,
            "video_index": video_idx,
            "text": seg["text"],
            "start_time": seg["start"],
            "end_time": seg["end"],
            "duration": round(seg["end"]-seg["start"],2),
            "gender": voice_label["gender"],
            "tone": voice_label["tone"],
            "age": voice_label["age"],
            "sample_rate": SAMPLE_RATE,
            "channels": 1
        }
        meta_save = os.path.join(s_dir, "metadata.json")
        with open(meta_save, "w", encoding="utf-8") as f:
            json.dump(meta_info, f, ensure_ascii=False, indent=2)
        
        sample_meta.append(meta_info)
        # print(f"✅ 生成全局样本：{sid} | {seg['text'][:30]}...")
    
    # ===== 核心：全局唯一dataset_total.csv，追加模式，单文件 =====
    csv_total = os.path.join(save_root, "dataset_total.csv")
    file_exists = os.path.exists(csv_total)
    with open(csv_total, "w", encoding="utf-8", newline="") if not file_exists else open(csv_total, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        # 只在首次创建时写1次表头
        if not file_exists:
            writer.writerow(["sample_id", "audio_path", "text", "video_index", "gender", "tone", "age", "duration"])
        # 追加当前视频的所有样本数据
        for m in sample_meta:
            writer.writerow([m["sample_id"], os.path.join("samples",m["sample_id"],"audio.wav"), m["text"], m["video_index"], m["gender"], m["tone"], m["age"], m["duration"]])
    
    print(f"✅ 第{video_idx}个视频样本已追加到全局数据集总表 → {csv_total}\n")
    return sample_meta

# ===================== 5. 批量处理视频主函数 (核心入口，无任何冲突) =====================
def batch_process_mp4_folder(input_folder, output_dir, img_format="png"):
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"视频文件夹不存在：{input_folder}")
    os.makedirs(output_dir, exist_ok=True)
    mp4_suffixes = (".mp4", ".MP4")
    video_files = [f for f in os.listdir(input_folder) if f.endswith(mp4_suffixes) and os.path.isfile(os.path.join(input_folder, f))]
    
    if not video_files:
        print(f"未找到任何MP4视频文件！")
        return
    
    total_videos = len(video_files)
    print(f"========== 开始批量处理 {total_videos} 个视频 ==========\n")
    cur_frame_id = 0

    for vidx, video_name in enumerate(video_files, start=1):
        video_path = os.path.join(input_folder, video_name)
        v_basename = os.path.splitext(video_name)[0]

        print(f"===== 处理第 {vidx}/{total_videos} 个视频：{video_name} =====")
        # 视频抽帧
        # cur_frame_id = video_to_frames_moviepy(video_path, output_dir, img_format, cur_frame_id+1)
        # 音频处理+语音识别+数据集生成
        temp_audio, fps, duration = extract_audio_from_video(video_path)
        total_frames = int(duration * fps)
        full_text, text_segs = speech_to_text_with_timestamp(temp_audio)
        print(full_text)
        gen_frame_text_csv(text_segs, fps, total_frames, DATASET_ROOT, full_text, vidx, cur_frame_id+1)
        # gen_tts_dataset(temp_audio, text_segs, v_basename, DATASET_ROOT, vidx)
        # 删除临时音频文件
        if os.path.exists(temp_audio):
            os.remove(temp_audio)

    print(f"========== 所有视频处理完成 ==========")


def pack_frames_to_cifar_bin(frame_dir, save_bin_path, video_fps=0.0):
    """
    frame_dir: 你的抽帧输出文件夹路径（里面全是frame_000001.png这类文件）
    save_bin_path: 打包后的二进制文件保存路径 如: ./video_frames.bin
    video_fps: 视频的帧率，抽帧时能拿到，传入后保存到元信息，传0则自动不填
    """
    # 1. 遍历所有帧文件 + 精准提取帧索引 frame_idx，排序保证帧顺序正确
    frame_files = sorted([f for f in os.listdir(frame_dir) if f.startswith("frame_") and (f.endswith(".png") or f.endswith(".jpg"))])
    total_frames = len(frame_files)
    if len(frame_files) == 0:
        raise FileNotFoundError(f"帧文件夹 {frame_dir} 中无有效帧文件！")
    print(f"【打包】共检测到 {len(frame_files)} 张视频帧")
    
    # 2. 解析第一张帧，获取视频统一的宽、高、通道数 (视频帧尺寸天然一致，无需统一)
    first_frame_path = os.path.join(frame_dir, frame_files[0])
    with Image.open(first_frame_path) as img:
        img_rgb = img.convert("RGB")  # 强制统一为RGB三通道，兼容所有图片格式
        first_frame = np.array(img_rgb, dtype=np.uint8)
    h, w, c = first_frame.shape  # 高、宽、通道数 (标准 HWC 格式，和cv2一致)
    print(f"【打包】视频帧分辨率：{w}x{h} | 通道数：{c} (RGB)")
    
    # 3. 打开二进制文件，逐帧写入【帧索引 + 像素数据】 【CIFAR原版格式，无任何修改】
    with open(save_bin_path, 'wb') as f_bin:
        for frame_file in tqdm(frame_files, desc="【视频帧打包中】", total=total_frames, ncols=80):
        # for frame_file in frame_files:
            # ✅ 核心不变：从文件名精准提取 原始帧索引 frame_idx (绝对不错位)
            frame_idx = int(frame_file.split("_")[1].split(".")[0])
            # 读取帧图片 - 无cv2版本
            frame_path = os.path.join(frame_dir, frame_file)
            with Image.open(frame_path) as img:
                img_rgb = img.convert("RGB")
                frame = np.array(img_rgb, dtype=np.uint8)
            # 转扁平化字节流 (和CIFAR一致，连续存储无冗余，规则不变)
            frame_flat = frame.flatten()
            # 写入规则不变：先写【帧索引】(4字节int32) → 再写【帧像素数据】(h*w*c 字节uint8)
            f_bin.write(np.int32(frame_idx).tobytes())
            f_bin.write(frame_flat.tobytes())

         
    # 4. 保存元信息文件 (和CIFAR的batches.meta一致，必备！仅修改通道备注)
    meta_path = save_bin_path.replace(".bin", "_meta.txt")
    with open(meta_path, 'w', encoding='utf-8') as f_meta:
        f_meta.write(f"video_fps: {video_fps:.1f}\n")
        f_meta.write(f"frame_width: {w}\n")
        f_meta.write(f"frame_height: {h}\n")
        f_meta.write(f"channel: {c}\n")
        f_meta.write(f"total_frames: {len(frame_files)}\n")
        f_meta.write(f"frame_idx_min: {int(frame_files[0].split('_')[1].split('.')[0])}\n")
        f_meta.write(f"frame_idx_max: {int(frame_files[-1].split('_')[1].split('.')[0])}\n")
        f_meta.write(f"single_frame_bytes: {4 + w*h*c}\n")  # 帧索引4字节 + 像素字节数，计算规则不变
        f_meta.write(f"channel_order: RGB (PIL standard, universal)\n")  # 仅修改这行备注
    
    print(f"【打包完成】二进制文件：{save_bin_path}")
    print(f"【打包完成】元信息文件：{meta_path}\n")

if __name__ == "__main__":
    # 配置你的实际路径
    INPUT_FOLDER = "../data/yz_miss_dumb"  # 存放所有MP4视频的文件夹
    ROOT_OUTPUT_DIR = "../data/yz_miss_dumb/frames"  # 帧+文本输出文件夹
    IMG_FORMAT = "png"  # 图片格式（png/jpg）
    
    # 执行批量处理：抽帧 + 音频转文字 + CSV + 声纹标注
    # batch_process_mp4_folder(INPUT_FOLDER, ROOT_OUTPUT_DIR, IMG_FORMAT)
    
    # 执行批量resize图片（按需开启）
    # batch_resize_images(ROOT_OUTPUT_DIR, ROOT_OUTPUT_DIR+"256_144",(256,144))

    pack_frames_to_cifar_bin("../data/yz_miss_dumb/frames256_144/","../data/yz_miss_dumb/frames256_144.bin",30)
    
    # sudo  iconv -f UTF-8 -t GBK -c dataset_total.csv -o dataset_total_GBK.csv