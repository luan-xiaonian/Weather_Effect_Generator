# Weather_Effect_Generator
This repository contains the code used in paper *Robust Object Detection in Challenging Weather Conditions* to generate weather effects synthetically using 

    1. Analytical Methods
    2. Cyclic GAN
    3. Neural Style Transfer
    
![adverse weather effects](images/weather_effect.jpg)

### Weather Effect Generation using Analytical Method
We generate the foggy, rainy and snowy weather using the following pipeline. To change the intensity of the weather, parameters like gaussian noise, blurring etc could be changed in the Juyter notebooks *Fog/Rain/Snow_Effect_Generation.ipynb*.

![analytical weather generation pipeline](images/analytical_weather_effect_pipeline.png)


### Weather Effect Generation using Neural Style Transfer
We trained three VGG classifier for fog-clear, rain-clear and snow-clear weather classification. The pretrained weights are available [here](https://drive.google.com/drive/folders/1MEVMLVhrv4t7efwAfCSk13yie8G-XcIB?usp=sharing).


### Weather Effect Generation using Cyclic GAN
We trained three Cyclic-GAN for clear<->fog, clear<->rain and clear<->snow I2I translation. The pretrained weights are available [here](https://drive.google.com/drive/folders/1zfoYWFGku-KJbBwsyl6CFUHL1yiGzAy6?usp=sharing).

### 新增
新增`Weather_Effect_Batch_Generator.py`文件,可以使用该文件直接选择由一张原始图片生成雨，雪，雾任意一种的多张图片
```bash
#生成100张加雨特效的示例
python Weather_Effect_Batch_Generator.py --clear_path "data/image/image1.jpeg" --depth_path "data/depth/image1.npy" --save_folder "data/" --num_images 100 --weather_types "rain" 
```

### 环境依赖
```bash
pip install pillow argparse pathlib opencv-python
```

系统依赖缺失：pillow 依赖一些系统库（如图像处理相关），缺失可能导致安装成功但无法导入。例如在 Ubuntu/Debian 中，可先安装系统依赖：
```bash
sudo apt-get install libjpeg-dev zlib1g-dev libpng-dev
```
OpenCV 运行所需的依赖库 libGL.so.1
```bash
#更新软件源（可选，但推荐，避免安装失败）
apt-get update

#安装依赖库（-y 自动确认安装）
apt-get install -y libgl1-mesa-glx
```
 

