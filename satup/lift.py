import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# 辅助函数（来自 UPLiFT）
# ============================================================
def residual_auto(x1, x2):
    """自动对齐通道数的残差连接"""
    s1 = x1.shape[1]
    s2 = x2.shape[1]
    if s1 == s2:
        return x1 + x2
    elif s1 > s2:  # truncation
        s = x2.shape[1]
        xr = x1[:, :s, :, :]
        return xr + x2
    else:  # padding
        s = x1.shape[1]
        pad = torch.zeros_like(x2)
        pad[:, :s, :, :] = x1
        return pad + x2


# ============================================================
# LocalAttender（UPLiFT 原版）
# ============================================================
class LocalAttender(nn.Module):
    """
    用 guide（高分辨率）为 value（低分辨率）生成局部注意力权重，
    在 value 的邻域偏移上做加权池化，输出高分辨率特征。

    guide: [B, C_guide, H_out, W_out]   高分辨率
    value: [B, C_value, H_in,  W_in ]   低分辨率
    输出:  [B, C_value, H_out, W_out]
    要求 H_out / H_in 为整数（UPLiFT 中 I=2）
    """
    def __init__(self, in_channels, num_connected=5, conv_res=True, low_mem=False):
        super().__init__()
        self.in_channels = in_channels
        self.num_connected = num_connected

        # 选择偏移集合
        if num_connected == 5:
            self.offsets = [(-1, 0), (0, -1), (0, 0), (0, 1), (1, 0)]
            self.pn = 1
        elif num_connected == 9:
            self.offsets = [
                (-1, -1), (-1, 0), (-1, 1),
                (0, -1),  (0, 0),  (0, 1),
                (1, -1),  (1, 0),  (1, 1),
            ]
            self.pn = 1
        elif num_connected == 13:
            self.offsets = [
                (-2, 0), (-1, -1), (-1, 0), (-1, 1),
                (0, -2), (0, -1),  (0, 0),  (0, 1),  (0, 2),
                (1, -1), (1, 0),   (1, 1),  (2, 0),
            ]
            self.pn = 2
        elif num_connected == 17:
            self.offsets = [
                (-2, -2), (-2, 0), (-2, 2),
                (-1, -1), (-1, 0), (-1, 1),
                (0, -2),  (0, -1), (0, 0),  (0, 1),  (0, 2),
                (1, -1),  (1, 0),  (1, 1),
                (2, -2),  (2, 0),  (2, 2),
            ]
            self.pn = 2
        elif num_connected == 25:
            self.offsets = [
                (-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
                (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
                (0, -2),  (0, -1),  (0, 0),  (0, 1),  (0, 2),
                (1, -2),  (1, -1),  (1, 0),  (1, 1),  (1, 2),
                (2, -2),  (2, -1),  (2, 0),  (2, 1),  (2, 2),
            ]
            self.pn = 2
        else:
            raise ValueError(f"LocalAttender invalid num_connected={num_connected}")

        # 从 guide 生成 num_connected 个通道的注意力图
        self.conv1 = nn.Conv2d(in_channels, num_connected, kernel_size=1)
        self.conv_res = conv_res
        self.pad = nn.ReplicationPad2d(self.pn)
        self.low_mem = low_mem

    def make_offsets(self, x):
        H, W = x.shape[2], x.shape[3]
        x = self.pad(x)  # [B, C, H+2*pn, W+2*pn]
        x_all = []
        for off in self.offsets:
            o0, o1 = off
            x_off = x[:, :,
                      self.pn + o0 : self.pn + o0 + H,
                      self.pn + o1 : self.pn + o1 + W]
            x_all.append(x_off)
        return torch.stack(x_all, dim=2)  # [B, C, D, H, W]

    def forward(self, guide, value):
        # guide: 高分辨率, value: 低分辨率
        x = value
        B, C, H, W = x.shape

        att = self.conv1(guide)                     # [B, D, H_out, W_out]
        if self.conv_res:
            att = residual_auto(guide, att)
        D = att.shape[1]
        H_out, W_out = att.shape[2], att.shape[3]

        # 整数倍缩放因子
        I = H_out // H
        assert I * H == H_out, f"H mismatch: {H_out} vs {H}*{I}"
        assert I * W == W_out, f"W mismatch: {W_out} vs {W}*{I}"

        # value → [B, C, D, H, 1, W, 1]
        x = self.make_offsets(x)
        x = x.unsqueeze(4).unsqueeze(6)

        # att → [B, 1, D, H, I, W, I]
        att = F.softmax(att, dim=1)
        att = att.reshape(B, D, H, I, W, I).unsqueeze(1)

        if not self.low_mem:
            res = x * att
            res = res.sum(dim=2)
            res = res.reshape(B, C, H_out, W_out)
        else:
            res = torch.zeros(B, C, H_out, W_out, device=x.device, dtype=x.dtype)
            for d in range(self.num_connected):
                res += (x[:, :, d] * att[:, :, d]).reshape(B, C, H_out, W_out)
        return res


# ============================================================
# LiFT 原始模块（保持不变）
# ============================================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv_1 = DoubleConv(in_channels // 2 + 32, out_channels // 2)

    def forward(self, x, guide):
        x = self.up(x)
        x = torch.cat([x, guide], dim=1)
        x = self.conv_1(x)
        return x


# ============================================================
# LiFT：UPLiFT 原版
# ============================================================
class LiFT(nn.Module):
    def __init__(
        self,
        in_channels,
        patch_size,
        pre_shape=True,
        post_shape=True,
        use_attender=True,
        num_connected=5,
        attender_conv_res=True,
        attender_low_mem=False,
    ):
        super(LiFT, self).__init__()
        self.patch_size = patch_size
        self.pre_shape = pre_shape
        self.post_shape = post_shape
        self.use_attender = use_attender

        self.up1 = Up(in_channels + 32, in_channels)
        self.outc = nn.Conv2d(in_channels // 2, in_channels, kernel_size=1)

        # UPLiFT 原版：attender 的 guide 是 logits（in_channels 通道）
        if use_attender:
            self.attender = LocalAttender(
                in_channels,
                num_connected=num_connected,
                conv_res=attender_conv_res,
                low_mem=attender_low_mem,
            )

        # 全分辨率编码器 [B, 32, H, W]
        self.image_convs = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        if patch_size % 2 != 0:
            raise ValueError("patch_size must be even, got {}".format(patch_size))
        pool1 = patch_size // 2
        self.down1 = nn.MaxPool2d(pool1, pool1)
        self.down2 = nn.MaxPool2d(2, 2)

    # [B, T, C] -> [B, C, H, W]
    def run_pre_shape(self, imgs, x):
        H = int(imgs.shape[2] / self.patch_size)
        W = int(imgs.shape[3] / self.patch_size)
        x = x.permute(0, 2, 1)
        x = x.reshape(x.shape[0], -1, H, W)
        return x

    # [B, C, H, W] -> [B, T, C]
    def run_post_shape(self, x):
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        return x

    def forward(self, imgs, x):
        if self.pre_shape:
            x = self.run_pre_shape(imgs, x)

        # 保存低分辨率 latent，供 attender 的 value 使用
        x_in = x

        # 1) 引导特征
        guide = self.image_convs(imgs)      # [B, 32, H_img, W_img]
        imgs_1 = self.down1(guide)          # 2*H_low
        imgs_2 = self.down2(imgs_1)         # H_low

        # 2) 上采样解码
        x = torch.cat([x, imgs_2], dim=1)
        x = self.up1(x, imgs_1)             # [B, in_channels//2, 2H_low, 2W_low]
        logits = self.outc(x)               # [B, in_channels,  2H_low, 2W_low]

        # 3) 局部注意力修正：消除语义漂移（UPLiFT 原版）
        if self.use_attender:
            # guide=logits 提供高层语义，value=x_in 保留原始 latent 的精确信息
            logits = self.attender(logits, x_in)

        if self.post_shape:
            logits = self.run_post_shape(logits)
        return logits