# import cv2
import os
from PIL import Image
## sudo pip install moviepy==1.0.3
from moviepy.editor import VideoFileClip

def video_to_frames(video_path, output_dir, img_format="png"):
    """
    将视频逐帧提取为图片
    :param video_path: 输入视频路径（如 "./input/video.mp4"）
    :param output_dir: 输出图片文件夹（自动创建）
    :param img_format: 图片格式（png/jpg，默认png）
    """
    # 1. 检查视频路径是否存在
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在：{video_path}")
    
    # 2. 自动创建输出文件夹（避免路径不存在报错）
    os.makedirs(output_dir, exist_ok=True)
    
    # 3. 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}（可能是格式不支持或路径错误）")
    
    # 4. 获取视频基本信息（可选，用于日志）
    fps = cap.get(cv2.CAP_PROP_FPS)  # 视频帧率（每秒帧数）
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 总帧数
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # 帧宽度
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 帧高度
    print(f"开始提取：视频帧率={fps:.1f}，总帧数={total_frames}，分辨率={width}x{height}")
    
    # 5. 逐帧读取并保存
    frame_count = 0  # 帧序号（从1开始）
    while True:
        # 读取一帧（ret=True表示读取成功，frame是当前帧的图像数据）
        ret, frame = cap.read()
        
        # 若读取失败（如视频结束），退出循环
        if not ret:
            break
        
        # 6. 保存图片（命名格式：frame_0001.png，确保序号对齐）
        # 用zfill(4)将序号补为4位（如1→0001，避免10→0010排序混乱）
        img_name = f"frame_{str(frame_count + 1).zfill(6)}.{img_format}"
        img_path = os.path.join(output_dir, img_name)
        
        # 保存图片（cv2.imwrite默认保存为BGR格式，与视觉一致，无需调整）
        cv2.imwrite(img_path, frame)
        
        # 7. 打印进度（每100帧打印一次，避免刷屏）
        if (frame_count + 1) % 100 == 0 or (frame_count + 1) == total_frames:
            progress = (frame_count + 1) / total_frames * 100
            print(f"提取进度：{frame_count + 1}/{total_frames} 帧（{progress:.1f}%）")
        
        frame_count += 1
    
    # 8. 释放资源（重要，避免占用视频文件）
    cap.release()
    print(f"提取完成！共保存 {frame_count} 张图片到：{output_dir}")


def video_to_frames_moviepy(video_path, output_dir, img_format="png", start_id=1):
    # 1. 检查路径并创建输出文件夹
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在：{video_path}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. 读取视频
    with VideoFileClip(video_path) as clip:
        # 获取视频基本信息
        fps = clip.fps
        total_frames = int(clip.duration * fps)  # 总帧数=时长×帧率
        print(f"开始提取：视频帧率={fps:.1f}，总帧数={total_frames}，分辨率={clip.size}")
        
        # 3. 逐帧提取（clip.iter_frames()会生成每一帧的RGB数据）
        for frame_idx, frame in enumerate(clip.iter_frames(), start=start_id):
            # 4. 保存图片（MoviePy输出的帧是RGB格式，需转为BGR才能用cv2保存，或用PIL）
            # 方法1：用OpenCV保存（需转BGR）
            # import cv2
            # frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # RGB→BGR（cv2默认格式）
            # img_name = f"frame_{str(frame_idx).zfill(4)}.{img_format}"
            # img_path = os.path.join(output_dir, img_name)
            # cv2.imwrite(img_path, frame_bgr)
            
            # 方法2：用PIL保存（无需转格式，直接保存RGB）
            from PIL import Image
            img_name = f"frame_{str(frame_idx).zfill(6)}.{img_format}"
            img_path = os.path.join(output_dir, img_name)
            img = Image.fromarray(frame)
            img.save(img_path)
        
            # 打印进度
            if frame_idx % 100 == 0 or frame_idx == total_frames:
                progress = frame_idx / total_frames * 100
                print(f"提取进度：{frame_idx}/{total_frames} 帧（{progress:.1f}%）")
    
    print(f"提取完成！共保存 {frame_idx-start_id+1} 张图片到：{output_dir}")
    return frame_idx

def batch_process_mp4_folder(input_folder, output_dir, img_format="png"):
    """
    批量处理文件夹内所有MP4视频
    :param input_folder: 存放所有MP4视频的文件夹（如 "./input_videos"）
    :param root_output_dir: 根输出文件夹（每个视频的帧会存放在该文件夹的子目录中）
    :param img_format: 图片格式（png/jpg，默认png）
    """
    # 1. 检查输入文件夹是否存在
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"输入文件夹不存在：{input_folder}")
    
    # 2. 自动创建根输出文件夹
    os.makedirs(output_dir, exist_ok=True)
    
    # 3. 遍历输入文件夹，筛选所有MP4视频（不区分大小写）
    mp4_suffixes = (".mp4", ".MP4")
    video_files = [
        f for f in os.listdir(input_folder)
        if f.endswith(mp4_suffixes) and os.path.isfile(os.path.join(input_folder, f))
    ]
    
    # 4. 若没有找到MP4视频，提示并退出
    if not video_files:
        print(f"在输入文件夹 {input_folder} 中未找到任何MP4视频文件！")
        return
    
    # 5. 批量处理每个MP4视频
    total_video_count = len(video_files)
    print(f"共找到 {total_video_count} 个MP4视频，开始批量处理...\n")
    cur_id = 0
    for video_idx, video_basename in enumerate(video_files, start=1):
        # 拼接完整视频路径
        video_path = os.path.join(input_folder, video_basename)
        
        # 提取视频文件名（不带后缀），用于创建独立的帧输出文件夹
        # video_name = os.path.splitext(video_basename)[0]
        # video_output_dir = os.path.join(root_output_dir, f"{video_name}_frames")
        
        # 6. 处理单个视频（异常捕获：某个视频失败不影响其他视频）
        try:
            print(f"===== 正在处理第 {video_idx}/{total_video_count} 个视频 =====")
            cur_id = video_to_frames_moviepy(video_path, output_dir, img_format,cur_id+1)
        except Exception as e:
            print(f"===== 第 {video_idx}/{total_video_count} 个视频 {video_basename} 处理失败 =====")
            print(f"错误信息：{str(e)}\n")
            continue
    
    print(f"\n批量处理完成！所有视频帧已保存到根输出文件夹：{output_dir}")

def batch_resize_images(input_folder, output_folder, target_size, img_format=None):
    """
    批量调整图片尺寸并保存
    :param input_folder: 输入图片文件夹路径（存放待处理图片）
    :param output_folder: 输出图片文件夹路径（保存resize后的图片）
    :param target_size: 目标尺寸，格式为 (width, height)，如 (256, 256)
    :param img_format: 输出图片格式（None表示保留原格式，可选：png/jpg/jpeg/bmp）
    """
    # 1. 检查输入文件夹是否存在
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"输入文件夹不存在：{input_folder}")
    
    # 2. 自动创建输出文件夹（不存在则创建）
    os.makedirs(output_folder, exist_ok=True)
    
    # 3. 定义支持的图片格式（不区分大小写）
    supported_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.PNG', '.JPG', '.JPEG', '.BMP')
    
    # 4. 遍历输入文件夹，筛选图片文件
    image_files = [
        f for f in os.listdir(input_folder)
        if f.endswith(supported_formats) and os.path.isfile(os.path.join(input_folder, f))
    ]
    
    # 5. 若未找到图片，给出提示并退出
    if not image_files:
        print(f"在输入文件夹 {input_folder} 中未找到支持的图片文件！")
        return
    
    # 6. 批量处理每张图片
    total_image_count = len(image_files)
    success_count = 0
    print(f"共找到 {total_image_count} 张图片，开始批量resize至 {target_size}...\n")
    
    for img_idx, img_basename in enumerate(image_files, start=1):
        # 拼接完整输入路径
        input_img_path = os.path.join(input_folder, img_basename)
        
        # 提取原图片后缀（用于保留格式）
        img_name, img_ext = os.path.splitext(img_basename)
        # 统一后缀为小写，方便判断
        img_ext_lower = img_ext.lower()
        
        try:
            # 7. 打开图片
            with Image.open(input_img_path) as img:
                # 8. 调整图片尺寸（Image.Resampling.LANCZOS 是高质量缩放算法，兼容新版PIL）
                # 旧版PIL可用 Image.ANTIALIAS
                resized_img = img.resize(target_size, Image.Resampling.LANCZOS)
                
                # 9. 处理透明通道（若输出为jpg，自动转为RGB格式，避免报错）
                if (img_format is not None and img_format.lower() == 'jpg') or \
                   (img_format is None and img_ext_lower in ('.jpg', '.jpeg')):
                    if resized_img.mode in ('RGBA', 'P'):
                        resized_img = resized_img.convert('RGB')
                
                # 10. 确定输出图片格式和路径
                if img_format is not None:
                    # 强制使用指定格式
                    output_ext = f".{img_format.lower()}"
                    output_img_name = f"{img_name}{output_ext}"
                else:
                    # 保留原格式
                    output_img_name = img_basename
                
                output_img_path = os.path.join(output_folder, output_img_name)
                
                # 11. 保存resize后的图片
                resized_img.save(output_img_path)
                success_count += 1
                if img_idx % 100 == 0:
                    # 打印处理进度
                    print(f"[{img_idx}/{total_image_count}] 处理成功：{img_basename} → {output_img_name}")
        
        except Exception as e:
            # 异常捕获：单个图片处理失败不影响整体任务
            print(f"[{img_idx}/{total_image_count}] 处理失败：{img_basename}")
            print(f"  错误信息：{str(e)}\n")
            continue
    
    # 12. 打印最终统计信息
    print(f"\n批量处理完成！")
    print(f"总图片数：{total_image_count} | 成功处理：{success_count} | 失败：{total_image_count - success_count}")
    print(f"所有成功处理的图片已保存到：{output_folder}")

# ------------------- 调用函数（修改以下参数） -------------------
if __name__ == "__main__":
    # VIDEO_PATH = "../data/anime_duet_dancing/anime_duet_dancing.mp4"  # 你的视频路径（相对/绝对路径均可）
    # OUTPUT_DIR = "../data/anime_duet_dancing/frames"         # 图片输出文件夹
    # IMG_FORMAT = "png"                     # 图片格式（png/jpg）
    
    # video_to_frames_moviepy(VIDEO_PATH, OUTPUT_DIR, IMG_FORMAT)
    # 配置参数：修改为你的实际路径
    INPUT_FOLDER = "../data/anime_duet_dancing"  # 存放所有MP4视频的文件夹
    ROOT_OUTPUT_DIR = "../data/anime_duet_dancing/frames"  # 根输出文件夹
    IMG_FORMAT = "png"  # 图片格式（png/jpg）
    
    # 执行批量处理
    # batch_process_mp4_folder(INPUT_FOLDER, ROOT_OUTPUT_DIR, IMG_FORMAT)
    batch_resize_images(ROOT_OUTPUT_DIR,ROOT_OUTPUT_DIR+"256_144",(256,144))