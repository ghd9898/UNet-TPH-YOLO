[README.md](https://github.com/user-attachments/files/30332446/README.md)
# UNet-TPH-YOLO

这是基于 UNet 与 TPH-YOLO 的智能医学软件——毛囊密度检测算法（Calculation of follicle density）。

## 项目简介<div align="center">

# UNet-TPH-YOLO

### 基于 U-Net 与 TPH-YOLO 的毛囊密度智能检测算法

*Intelligent Follicle Density Detection based on U-Net & TPH-YOLO*

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-1.13.1-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-4.7-5C3EE8?logo=opencv&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green.svg">
  <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey">
</p>

</div>

---

## 📖 项目简介

**UNet-TPH-YOLO** 是一套面向头皮毛发医学影像的智能分析算法，用于**自动计算毛囊密度**并输出一系列临床关注的量化指标。

传统毛囊密度评估依赖人工在放大镜下逐个数毛囊，耗时且主观。本项目将两种深度学习模型串联，实现从一张普通头皮照片到完整量化报告的全自动流程：

- 🧩 **U-Net 语义分割**：从复杂的头皮背景中精准分割出毛发区域，获得毛发的物理面积；
- 🎯 **TPH-YOLO 目标检测**：定位每一个毛囊单位，并统计其中的毛发根数；
- 📐 **物理尺度还原**：利用照片 EXIF 中的等效焦距与相机传感器参数，将像素面积换算为真实世界的物理面积（cm²）；
- 📊 **多维指标输出**：毛囊密度、毛发平均直径、粗/中/细发比例、单根/双根/多根毛发毛囊占比。

> 本项目是一款「基于 UNet 与 TPH-YOLO 的智能医学软件」的核心算法实现。

---

## ✨ 主要特性

| 特性 | 说明 |
| :--- | :--- |
| 🔬 **双模型协同** | U-Net 负责「面积」，TPH-YOLO 负责「计数」，两者结果融合得出密度 |
| 📏 **真实物理量换算** | 基于 EXIF 焦距 + 传感器尺寸，把像素还原为 mm²/cm²，而非停留在像素层面 |
| 🧵 **毛发分型统计** | 自动区分粗发（>0.05mm）、中间发（0.03~0.05mm）、细发（<0.03mm） |
| 🧑‍🔬 **毛囊单位分析** | 统计单根、双根、≥3 根毛发的毛囊占比，贴合毛发移植临床评估 |
| ⚡ **TPH-YOLO 小目标增强** | 引入 Transformer Prediction Head，专门强化密集小目标（毛囊）检测 |

---

## 🏗️ 算法流程

```
输入头皮照片 (.jpg)
        │
        ├──────────────► U-Net 语义分割 ──► 毛发区域掩膜 ──► 分割面积 (像素)
        │                                                        │
        ├──────────────► TPH-YOLO 检测 ──► 毛囊定位框 + 毛发计数  │
        │                                                        │
        └──────────────► EXIF 焦距 + 传感器参数 ──► 像素→物理面积换算
                                                                 │
                                                                 ▼
                        ┌────────────────────────────────────────────┐
                        │  输出指标：                                   │
                        │   • 毛囊密度 (个/cm²)                         │
                        │   • 毛发平均直径 (mm)                         │
                        │   • 粗 / 中 / 细发比例                         │
                        │   • 单根 / 双根 / 多根毛发毛囊占比             │
                        └────────────────────────────────────────────┘
```

### 模型结构简述

- **U-Net**（`net.py`）：标准编码器-解码器结构，4 层下采样 + 4 层上采样，通道数 `[64, 128, 256, 512, 1024]`，输入尺寸 256×256，Sigmoid 输出掩膜，BCELoss 训练。
- **TPH-YOLO**（`models/`）：在 YOLOv5 基础上引入 **T**ransformer **P**rediction **H**ead 与 CBAM 注意力，针对毛囊这类密集小目标优化，配置见 `models/yolov5l-xs-tph.yaml`、`models/yolov5l-tph-plus.yaml` 等。

---

## 📂 项目结构

```
UNet-TPH-YOLO/
├── net.py                # U-Net 网络定义（语义分割）
├── detect.py             # TPH-YOLO 推理 + 毛囊密度计算主流程
├── models/               # YOLO / TPH-YOLO 网络结构与配置
│   ├── yolov5l-xs-tph.yaml
│   ├── yolov5l-tph-plus.yaml
│   └── ...
├── utils/                # 数据加载、NMS、绘图、评估等工具
├── requirements.txt      # 依赖清单
├── README.assets/        # README 配图
└── *.jpg                 # 示例头皮图片
```

> 📌 模型权重文件 `tphyolov5.pt` 较大，未随仓库分发，请见下方[「模型权重下载」](#-模型权重下载)。

---

## 🚀 快速开始

### 1. 环境准备

建议使用 Python 3.8 + CUDA（GPU 推理），依赖版本已在 `requirements.txt` 中锁定：

```bash
git clone https://github.com/ghd9898/UNet-TPH-YOLO.git
cd UNet-TPH-YOLO
pip install -r requirements.txt
```

### 2. 模型权重下载

模型权重需单独下载后放入项目**根目录**：

| 权重 | 用途 | 获取方式 |
| :--- | :--- | :--- |
| `tphyolov5.pt` | TPH-YOLO 毛囊检测权重 | 百度网盘链接见下方 |
| `Unet40.pt` | U-Net 分割权重 | 百度网盘链接见下方 |

> 🔗 **百度网盘**：https://pan.baidu.com/s/1Bp304nrqHFx_CaXVHCPWYw?pwd=t40s
> 提取码：`t40s`

> ⚠️ 注意：`detect.py` 中 U-Net 权重路径默认为 `D:/cfd/SAVE/Unet40.pt`，请根据实际存放位置修改第 411 行。

### 3. 运行检测

```bash
python detect.py
```

脚本会读取待检测图片（默认 `namee = "190"`，即根目录下的 `190.jpg`），依次完成分割、检测与密度计算，并在终端输出量化结果，同时弹窗展示分割结果与检测框。

---

## 📊 输出示例

运行后终端将输出类似如下的量化报告：

```
细发(<0.03mm)比例:            0.32
中间发(0.03mm~0.05mm)比例:    0.45
粗发(>0.05mm)比例:            0.23
大于等于3根毛发毛囊比例：      0.18
2根毛发的毛囊比例:            0.34
单根毛发的毛囊比例：          0.48
平均直径:                    0.041
毛囊密度：                    112.5   # 个/cm²
```

> 具体数值取决于输入图片与模型权重。

---

## 🛠️ 关键参数

`detect.py` 中与相机 / 换算相关的可调参数：

| 参数 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `--conf-thres` | `0.25` | 检测置信度阈值 |
| `--iou-thres` | `0.45` | NMS IoU 阈值 |
| `--imgsz` | `640` | TPH-YOLO 推理输入尺寸 |
| `sensor_width` | `6.17 mm` | 相机传感器宽度（按 1/2.3 英寸估计） |
| `sensor_height` | `4.55 mm` | 相机传感器高度 |
| `efl` | EXIF 读取，缺省 `24` | 35mm 等效焦距 |

> 💡 若照片无 EXIF 焦距信息，脚本回退为 24mm；为保证物理换算准确，建议使用带 EXIF 信息的原图。

---

## 🧰 技术栈

- **深度学习框架**：PyTorch 1.13.1 / TorchVision 0.14.1
- **图像处理**：OpenCV、Pillow、albumentations
- **检测框架**：YOLOv5 + TPH（Transformer Prediction Head）
- **EXIF 解析**：ExifRead
- **可视化**：Matplotlib

---

## 📜 开源许可

本项目采用 [MIT License](LICENSE) 开源，欢迎学习与二次开发。

---

## 🙌 致谢

- 检测部分基于 [YOLOv5](https://github.com/ultralytics/yolov5) 及 TPH-YOLOv5 相关工作。
- 感谢所有为毛发医学影像分析开源生态做出贡献的研究者。

<div align="center">

⭐ 如果这个项目对你有帮助，欢迎 Star 支持！

</div>


本项目结合 U-Net 语义分割与 TPH-YOLO 目标检测，用于毛囊密度的自动计算。

## 环境依赖

```bash
pip install -r requirements.txt
```

## 模型权重（pth 文件位置）

项目结构：

![image-20230412123641447](README.assets/image-20230412123641447.png)

模型权重文件较大，未包含在仓库中，请通过百度网盘下载后放到项目根目录：

链接：https://pan.baidu.com/s/1Bp304nrqHFx_CaXVHCPWYw?pwd=t40s
提取码：t40s

## 使用

下载权重 `tphyolov5.pt` 到项目根目录后，运行：

```bash
python detect.py
```
