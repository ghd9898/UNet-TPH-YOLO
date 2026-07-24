# UNet-TPH-YOLO

这是基于 UNet 与 TPH-YOLO 的智能医学软件——毛囊密度检测算法（Calculation of follicle density）。

## 项目简介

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
