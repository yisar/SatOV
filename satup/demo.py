#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as spio
from pathlib import Path

# 兼容 NumPy 2.x：np.trapz 已被移除，改用 np.trapezoid
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid

from HSI2RGB import HSI2RGB

## Load data
HSI_path = Path('satup/PaviaU.mat')
HSI_mat = spio.loadmat(HSI_path)

# 1) 动态获取高光谱数据变量名（跳过 __header__ 等元数据）
data_keys = [k for k in HSI_mat.keys() if not k.startswith('__')]
print('文件中可用的变量：', data_keys)

# Pavia.mat 里数据变量名是 'pavia'；用动态方式取第一个非元数据变量
HSI_data = HSI_mat[data_keys[0]]

(ydim, xdim, zdim) = HSI_data.shape

# 2) 波长信息：Pavia 通常没有 'wl' 变量，用 linspace 按已知范围生成
if 'wl' in HSI_mat:
    wl = np.squeeze(HSI_mat['wl']).tolist()
else:
    # Pavia 波长范围 430–860 nm，共 103 个波段
    wl = np.linspace(430, 860, zdim).tolist()

# Reorder data so that each column holds the spectra of one pixel
HSI_data = np.reshape(HSI_data, [-1, zdim]) / HSI_data.max()

# Use the D65 illuminant
illuminant = 65

# Do minor thresholding
threshold = 0.002

## Create and display RGB image
# 注意：HSI2RGB 定义是 HSI2RGB(wY, HSI, ydim, xdim, d, threshold)
# 这里按定义顺序传入 ydim, xdim，避免之前 xdim/ydim 颠倒的问题
RGB_image = HSI2RGB(wl, HSI_data, ydim, xdim, illuminant, threshold)

plt.figure(figsize=(10, 6))
plt.imshow(RGB_image)
plt.grid(False)
plt.xticks([])
plt.yticks([])

# ===== 保存 PNG（两种方式任选其一） =====

# 方式 A：仅保存图像内容本身（不含白边，保持原始像素分辨率）
out_png = Path('satup/PaviaU_RGB.png')
plt.imsave(out_png, RGB_image)
print(f'已保存: {out_png}')

# 方式 B：按 figure 当前外观保存（含边框、边距，figsize 决定分辨率）
fig_png = Path('satup/PaviaU_RGB_fig.png')
plt.savefig(fig_png, dpi=150, bbox_inches='tight', pad_inches=0)
print(f'已保存: {fig_png}')

plt.show()