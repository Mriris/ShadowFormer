# ShadowFormer (AAAI'23) 复现仓库

> 本仓库是 AAAI 2023 论文 [ShadowFormer: Global Context Helps Image Shadow Removal](https://arxiv.org/pdf/2302.01650.pdf) 的复现版本。
>
> 原始仓库: [GuoLanqing/ShadowFormer](https://github.com/GuoLanqing/ShadowFormer)

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/shadowformer-global-context-helps-image/shadow-removal-on-istd)](https://paperswithcode.com/sota/shadow-removal-on-istd?p=shadowformer-global-context-helps-image)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/shadowformer-global-context-helps-image/shadow-removal-on-adjusted-istd)](https://paperswithcode.com/sota/shadow-removal-on-adjusted-istd?p=shadowformer-global-context-helps-image)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/shadowformer-global-context-helps-image/shadow-removal-on-srd)](https://paperswithcode.com/sota/shadow-removal-on-srd?p=shadowformer-global-context-helps-image)

## 简介

为解决图像阴影去除问题，我们提出了一种基于 Transformer 的新方法 ShadowFormer，利用非阴影区域辅助阴影区域的恢复。该方法采用多尺度通道注意力框架分层捕获全局信息，并在瓶颈阶段提出了阴影交互模块 (SIM) 和阴影交互注意力 (SIA)，有效建模阴影与非阴影区域之间的上下文关联。

详细内容请参阅[原始论文](https://arxiv.org/pdf/2302.01650.pdf)

<p align=center><img width="80%" src="doc/pipeline.jpg"/></p>

<p align=center><img width="80%" src="doc/details.jpg"/></p>

## 环境要求
* Python >= 3.12
* Pytorch >= 2.9
* CUDA 11.1+

使用 uv 安装依赖:
```bash
uv sync
```

或使用 pip:
```bash
pip install torch torchvision timm einops scikit-image scikit-learn scipy opencv-python tqdm
```

## 数据集
* ISTD [[link]](https://github.com/DeepInsight-PCALab/ST-CGAN)  
* ISTD+ [[link]](https://github.com/cvlab-stonybrook/SID)
* SRD [[Training]](https://drive.google.com/file/d/1W8vBRJYDG9imMgr9I2XaA13tlFIEHOjS/view)[[Testing]](https://drive.google.com/file/d/1GTi4BmQ0SJ7diDMmf-b7x2VismmXtfTo/view)

## 预训练模型

[ISTD](https://drive.google.com/file/d/1bHbkHxY5D5905BMw2jzvkzgXsFPKzSq4/view?usp=share_link) | [ISTD+](https://drive.google.com/file/d/10pBsJenoWGriZ9kjWOcE4l4Kzg-F1TFd/view?usp=share_link) | [SRD]()

请下载对应的预训练模型，并在运行时通过 `--weights` 参数指定模型路径。

## 推理

### 数据集目录结构

测试数据集需要按以下结构组织:
```
|-- YourDataset
    |-- test_A  # 带阴影的输入图像 (shadow image)
    |-- test_B  # 阴影掩码 (shadow mask)
    |-- test_C  # 无阴影的真值图像 (shadow-free GT)
```

### 基本推理命令

```bash
uv run python test.py \
    --input_dir ./Datasets/UAVSCtest_512/ \
    --result_dir ./results/UAVSCtest_512/ \
    --weights ./log-chi/ShadowFormer_istd/models/model_best.pth \
    --save_images
```

### 推理并计算评估指标

```bash
uv run python test.py \
    --input_dir ./Datasets/UAVSCtest_512/ \
    --result_dir ./results/UAVSCtest_512/ \
    --weights ./log-chi/ShadowFormer_istd/models/model_best.pth \
    --save_images \
    --cal_metrics
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input_dir` | `./ISTD_Dataset/test/` | 测试数据集路径 |
| `--result_dir` | `./results/` | 结果保存路径 |
| `--weights` | `./log/ShadowFormer_istd/models/model_best.pth` | 预训练模型路径 |
| `--gpus` | `0` | 使用的GPU编号 |
| `--win_size` | `16` | 窗口大小 |
| `--embed_dim` | `32` | 嵌入维度 |
| `--tile` | `None` | 分块推理大小，处理大图时使用 (如 720) |
| `--tile_overlap` | `32` | 分块重叠像素数 |
| `--save_images` | - | 保存去阴影结果图像 |
| `--cal_metrics` | - | 计算 PSNR/SSIM/RMSE 指标 |

### 大图推理

对于高分辨率图像，可使用分块推理避免显存不足:
```bash
uv run python test.py \
    --input_dir ./Datasets/YourDataset/ \
    --weights ./log-chi/ShadowFormer_istd/models/model_best.pth \
    --tile 512 \
    --tile_overlap 32 \
    --save_images
```

### 多GPU推理

```bash
uv run python test.py \
    --input_dir ./Datasets/YourDataset/ \
    --weights ./log-chi/ShadowFormer_istd/models/model_best.pth \
    --gpus 0,1,2,3 \
    --save_images
```

结果保存在 `--result_dir` 指定的目录下。

## 训练

1. 下载数据集并按以下结构组织:
```
|-- ISTD_Dataset
    |-- train
        |-- train_A  # 带阴影图像
        |-- train_B  # 阴影掩码
        |-- train_C  # 无阴影真值图像
    |-- test
        |-- test_A   # 带阴影图像
        |-- test_B   # 阴影掩码
        |-- test_C   # 无阴影真值图像
```

2. 修改 `option.py` 中的以下参数:
```python
train_dir  # 训练集路径
val_dir    # 测试集路径
gpu: 0     # 单张 RTX A5000 即可训练，多卡训练可添加更多 GPU 编号
```

3. 开始训练

在 256x256 分辨率上训练:
```bash
uv run python train.py --warmup --win_size 8 --train_ps 256
```

在原始分辨率上训练 (如 ISTD 的 480x640):
```bash
uv run python train.py --warmup --win_size 10 --train_ps 320
```

## 评估

论文中的结果使用 [前人方法](https://github.com/zhuyr97/AAAI2022_Unfolding_Network_Shadow_Removal/tree/master/codes) 中的 MATLAB 脚本计算，详见 `evaluation/measure_shadow.m`。

也可使用 `test.py` 中的 Python 代码计算指标:
```bash
uv run python test.py --cal_metrics
```

## 实验结果

#### ISTD 数据集评估结果

| 方法 | PSNR | SSIM | RMSE |
| :-- | :--: | :--: | :--: |
| ST-CGAN | 27.44 | 0.929 | 6.65 |
| DSC | 29.00 | 0.944 | 5.59 |
| DHAN | 29.11 | 0.954 | 5.66 |
| Fu et al. | 27.19 | 0.945 | 5.88 |
| Zhu et al. | 29.85 | 0.960 | 4.27 |
| **ShadowFormer** | **32.21** | **0.968** | **4.09** |

#### 可视化结果
<p align=center><img width="80%" src="doc/res.jpg"/></p>

#### 测试结果下载
ISTD、ISTD+、SRD 数据集的测试结果: [下载链接](https://drive.google.com/file/d/1zcv7KBCIKgk-CGQJCWnM2YAKcSAj8Sc4/view?usp=share_link)

## 参考

本实现基于 [Uformer](https://github.com/ZhendongWang6/Uformer) 和 [Restormer](https://github.com/swz30/Restormer)，感谢原作者的贡献。

## 引用

预印本: [arXiv](https://arxiv.org/pdf/2302.01650.pdf)

如使用本工作，请引用:

L. Guo, S. Huang, D. Liu, H. Cheng and B. Wen, "ShadowFormer: Global Context Helps Image Shadow Removal," AAAI 2023.

```bibtex
@article{guo2023shadowformer,
  title={ShadowFormer: Global Context Helps Image Shadow Removal},
  author={Guo, Lanqing and Huang, Siyu and Liu, Ding and Cheng, Hao and Wen, Bihan},
  journal={arXiv preprint arXiv:2302.01650},
  year={2023}
}
```

## 联系方式

如有问题，请联系原作者: lanqing001@e.ntu.edu.sg
