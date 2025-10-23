#!/usr/bin/env python
import os
import random
import argparse
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from tqdm.auto import tqdm
import sys

# 导入现有的生成器类
sys.path.append(str(Path(__file__).parent))
from Rain_Effect_Generator import RainEffectGenerator
from Fog_Effect_Generator import FogEffectGenerator
from Snow_Effect_Generator import SnowEffectGenerator

# 导入深度估计功能（如果需要自动生成深度图）
from MiDaS_Depth_Estimation import get_depth_estimation_model, getDisparityMap

def parse_arguments():
    parser = argparse.ArgumentParser(description="批量生成多种天气效果")
    parser.add_argument("--clear_path", type=str, required=True, help="输入清晰图像路径")
    parser.add_argument("--depth_path", type=str, default=None, help="深度图路径，如果不提供，会尝试使用MiDaS生成")
    parser.add_argument("--save_folder", type=str, default="./weather_results/", help="保存结果的文件夹")
    parser.add_argument("--num_images", type=int, default=5, help="每种天气效果生成的图像数量")
    parser.add_argument("--weather_types", type=str, default="all", help="要生成的天气类型，可选值: all, rain, fog, snow，多个用逗号分隔")
    parser.add_argument("--show", action="store_true", help="是否显示生成的图像")
    return parser.parse_args()

class WeatherEffectBatchGenerator:
    def __init__(self):
        """初始化各种天气效果生成器"""
        self.rain_generator = RainEffectGenerator()
        self.fog_generator = FogEffectGenerator()
        self.snow_generator = SnowEffectGenerator()
        
    def generate_depth_map(self, img_path, depth_output_path):
        """使用MiDaS生成深度图"""
        try:
            # 确保输出目录存在
            os.makedirs(os.path.dirname(depth_output_path), exist_ok=True)
            
            # 检测是否有可用的GPU
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # 加载MiDaS模型
            print(f"加载MiDaS模型到 {device}...")
            midas, midas_transform = get_depth_estimation_model(model_name="DPT_Large", device=device)
            
            # 获取视差图
            disp = getDisparityMap(midas, midas_transform, img_path, device)
            
            # 过滤负值并计算深度
            disp[disp < 0] = 0
            disp = disp + 1e-3
            
            # 使用默认参数计算深度
            baseline = 0.54  # 基线距离
            focal = 721.09   # 焦距
            img_scale = 1.0  # 图像缩放因子
            depth_map = baseline * focal / (disp * img_scale)
            
            # 保存深度图
            np.save(depth_output_path, depth_map)
            print(f"深度图已生成并保存至: {depth_output_path}")
            return depth_output_path
        except Exception as e:
            print(f"深度图生成失败: {e}")
            return None
    
    def generate_rain_effects(self, img_path, depth_path, num_images):
        """生成多张不同的雨效果图像"""
        results = []
        for i in range(num_images):
            # 设置随机种子以确保每次生成不同效果
            random.seed()
            try:
                # 生成雨效果
                rainy_img = self.rain_generator.genEffect(img_path, depth_path)
                results.append(rainy_img)
            except Exception as e:
                print(f"生成雨效果失败 (第{i+1}张): {e}")
        return results
    
    def generate_fog_effects(self, img_path, depth_path, num_images):
        """生成多张不同的雾效果图像"""
        results = []
        for i in range(num_images):
            # 设置随机种子以确保每次生成不同效果
            random.seed()
            try:
                # 生成雾效果
                foggy_img = self.fog_generator.genEffect(img_path, depth_path)
                results.append(foggy_img)
            except Exception as e:
                print(f"生成雾效果失败 (第{i+1}张): {e}")
        return results
    
    def generate_snow_effects(self, img_path, depth_path, num_images):
        """生成多张不同的雪效果图像"""
        results = []
        for i in range(num_images):
            # 设置随机种子以确保每次生成不同效果
            random.seed()
            try:
                # 生成雪效果
                snowy_img = self.snow_generator.genEffect(img_path, depth_path)
                results.append(snowy_img)
            except Exception as e:
                print(f"生成雪效果失败 (第{i+1}张): {e}")
        return results

def main():
    args = parse_arguments()
    batch_generator = WeatherEffectBatchGenerator()
    
    # 处理天气类型参数
    weather_types = args.weather_types.lower().split(',')
    if 'all' in weather_types:
        weather_types = ['rain', 'fog', 'snow']
    
    # 检查输入文件是否存在
    clear_path = Path(args.clear_path)
    if not clear_path.exists():
        print(f"错误: 输入文件 {clear_path} 不存在")
        return
    
    # 处理深度图路径
    if args.depth_path:
        depth_path = Path(args.depth_path)
        if not depth_path.exists():
            print(f"警告: 提供的深度图文件 {depth_path} 不存在，将尝试自动生成")
            args.depth_path = None
    
    # 如果没有提供深度图，尝试自动生成
    if not args.depth_path:
        print("没有提供深度图，尝试使用MiDaS生成...")
        # 创建默认的深度图保存路径
        depth_folder = Path("./data/depth/auto_generated/")
        depth_folder.mkdir(parents=True, exist_ok=True)
        depth_filename = clear_path.stem + ".npy"
        depth_path = depth_folder / depth_filename
        
        # 生成深度图
        generated_depth_path = batch_generator.generate_depth_map(str(clear_path), str(depth_path))
        if not generated_depth_path:
            print("错误: 无法生成深度图，程序终止")
            return
        depth_path = Path(generated_depth_path)
    else:
        depth_path = Path(args.depth_path)
    
    # 创建保存结果的文件夹
    save_folder = Path(args.save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)
    
    print(f"开始处理图像: {clear_path.name}")
    print(f"深度图路径: {depth_path}")
    print(f"将生成 {args.num_images} 张每种天气效果的图像")
    
    # 处理每种天气类型
    if 'rain' in weather_types:
        print("\n生成雨效果图像...")
        rain_images = batch_generator.generate_rain_effects(str(clear_path), str(depth_path), args.num_images)
        rain_folder = save_folder / "rain"
        rain_folder.mkdir(exist_ok=True)
        
        for i, img in enumerate(rain_images):
            save_path = rain_folder / f"rain{i+1}.jpg"
            Image.fromarray(img).save(save_path)
            print(f"保存雨效果图像: {save_path}")
            if args.show:
                Image.fromarray(img).show()
    
    if 'fog' in weather_types:
        print("\n生成雾效果图像...")
        fog_images = batch_generator.generate_fog_effects(str(clear_path), str(depth_path), args.num_images)
        fog_folder = save_folder / "fog"
        fog_folder.mkdir(exist_ok=True)
        
        for i, img in enumerate(fog_images):
            save_path = fog_folder / f"fog{i+1}.jpg"
            Image.fromarray(img).save(save_path)
            print(f"保存雾效果图像: {save_path}")
            if args.show:
                Image.fromarray(img).show()
    
    if 'snow' in weather_types:
        print("\n生成雪效果图像...")
        snow_images = batch_generator.generate_snow_effects(str(clear_path), str(depth_path), args.num_images)
        snow_folder = save_folder / "snow"
        snow_folder.mkdir(exist_ok=True)
        
        for i, img in enumerate(snow_images):
            save_path = snow_folder / f"snow{i+1}.jpg"
            Image.fromarray(img).save(save_path)
            print(f"保存雪效果图像: {save_path}")
            if args.show:
                Image.fromarray(img).show()
    
    print(f"\n处理完成！所有结果已保存至: {save_folder}")
    
    # 显示处理统计信息
    total_images = args.num_images * len(weather_types)
    print(f"总共生成 {total_images} 张图像")

if __name__ == "__main__":
    main()