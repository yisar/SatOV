import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# 辅助函数（保持原版一致）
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
# LocalAttender（与原版完全一致，保持不动）
# ============================================================
class LocalAttender(nn.Module):
    """
    guide: [B, C_guide, H_out, W_out]   高分辨率
    value: [B, C_value, H_in,  W_in ]   低分辨率
    输出:  [B, C_value, H_out, W_out]
    """
    def __init__(self, in_channels, num_connected=5, conv_res=True, low_mem=False):
        super().__init__()
        self.in_channels = in_channels
        self.num_connected = num_connected

        if num_connected == 5:
            self.offsets = [(-1, 0), (0, -1), (0, 0), (0, 1), (1, 0)]
            self.pn = 1
        elif num_connected == 9:
            self.offsets = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]
            self.pn = 1
        elif num_connected == 13:
            self.offsets = [(-2,0),(-1,-1),(-1,0),(-1,1),(0,-2),(0,-1),(0,0),(0,1),(0,2),(1,-1),(1,0),(1,1),(2,0)]
            self.pn = 2
        elif num_connected == 17:
            self.offsets = [(-2,-2),(-2,0),(-2,2),(-1,-1),(-1,0),(-1,1),(0,-2),(0,-1),(0,0),(0,1),(0,2),(1,-1),(1,0),(1,1),(2,-2),(2,0),(2,2)]
            self.pn = 2
        elif num_connected == 25:
            self.offsets = [(-2,-2),(-2,-1),(-2,0),(-2,1),(-2,2),(-1,-2),(-1,-1),(-1,0),(-1,1),(-1,2),(0,-2),(0,-1),(0,0),(0,1),(0,2),(1,-2),(1,-1),(1,0),(1,1),(1,2),(2,-2),(2,-1),(2,0),(2,1),(2,2)]
            self.pn = 2
        else:
            raise ValueError(f"LocalAttender invalid num_connected={num_connected}")

        self.conv1 = nn.Conv2d(in_channels, num_connected, kernel_size=1)
        self.conv_res = conv_res
        self.pad = nn.ReplicationPad2d(self.pn)
        self.low_mem = low_mem

    def make_offsets(self, x):
        H, W = x.shape[2], x.shape[3]
        x = self.pad(x)
        x_all = []
        for off in self.offsets:
            o0, o1 = off
            x_off = x[:, :,
                      self.pn + o0 : self.pn + o0 + H,
                      self.pn + o1 : self.pn + o1 + W]
            x_all.append(x_off)
        return torch.stack(x_all, dim=2)

    def forward(self, guide, value):
        x = value
        B, C, H, W = x.shape

        att = self.conv1(guide)
        if self.conv_res:
            att = residual_auto(guide, att)
        D = att.shape[1]
        H_out, W_out = att.shape[2], att.shape[3]

        I = H_out // H
        assert I * H == H_out, f"H mismatch: {H_out} vs {H}*{I}"
        assert I * W == W_out, f"W mismatch: {W_out} vs {W}*{I}"

        x = self.make_offsets(x)
        x = x.unsqueeze(4).unsqueeze(6)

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
# DoubleConv（★修改：对齐原版，新增 residual + 1x1 one_by）
# ============================================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, residual=True, one_by=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if one_by:
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=True))
        self.double_conv = nn.Sequential(*layers)
        self.residual = residual

    def forward(self, x):
        out = self.double_conv(x)
        if self.residual:
            # residual_auto 自动处理通道对齐（本例 conv_1 输入 64+32 -> 输出 32，会截断）
            out = residual_auto(x, out)
        return out


# ============================================================
# Up（★修改：把 residual/one_by 透传到 DoubleConv）
# ============================================================
class Up(nn.Module):
    def __init__(self, in_channels, out_channels, residual=True, one_by=True):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv_1 = DoubleConv(
            in_channels // 2 + 32, out_channels // 2,
            residual=residual, one_by=one_by,
        )

    def forward(self, x, guide):
        x = self.up(x)
        x = torch.cat([x, guide], dim=1)
        x = self.conv_1(x)
        return x


# ============================================================
# LiFT（★修改：支持迭代 + outc residual 修复）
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
        iters=1,                 # ★新增：迭代次数
        conv_residual=True,      # ★新增：DoubleConv residual
        conv_one_by=True,        # ★新增：DoubleConv 1x1
    ):
        super(LiFT, self).__init__()
        self.patch_size = patch_size
        self.pre_shape = pre_shape
        self.post_shape = post_shape
        self.use_attender = use_attender
        self.iters = iters

        self.up1 = Up(
            in_channels + 32, in_channels,
            residual=conv_residual, one_by=conv_one_by,
        )
        self.outc = nn.Conv2d(in_channels // 2, in_channels, kernel_size=1)

        if use_attender:
            self.attender = LocalAttender(
                in_channels,
                num_connected=num_connected,
                conv_res=attender_conv_res,
                low_mem=attender_low_mem,
            )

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

    # ★新增：单步 upsampling（x 保持空间格式 [B, C, H, W]）
    def single_step(self, imgs, x):
        x_in = x

        # 1) 引导特征
        guide = self.image_convs(imgs)      # [B, 32, H_img, W_img]
        imgs_1 = self.down1(guide)          # 2*H_low
        imgs_2 = self.down2(imgs_1)         # H_low

        # 2) 上采样解码
        x = torch.cat([x, imgs_2], dim=1)
        x = self.up1(x, imgs_1)             # [B, in_channels//2, 2*H_low, 2*W_low]
        logits = self.outc(x)               # [B, in_channels,  2*H_low, 2*W_low]

        # 3) 局部注意力 或 residual（★修复：对齐原版）
        if self.use_attender:
            logits = self.attender(logits, x_in)
        else:
            logits = residual_auto(x, logits)   # 原版 UPLiFTDecoder 的行为

        return logits

    def enable_iterative(self, iters):
        assert iters > 0, "iters must be positive"
        self.iters = iters

    def forward(self, imgs, x, iters=None, return_steps=False):
        """
        imgs: [B, 3, H_img, W_img]
        x:    若 pre_shape=True  则 [B, T, C]
              若 pre_shape=False 则 [B, C, H, W]
        每次迭代会把分辨率提高 2 倍（imgs 也同步放大 2 倍）。
        """
        n_iters = self.iters if iters is None else iters
        assert n_iters > 0

        # 第一步：pre_shape（从 patch tokens 转空间格式）
        if self.pre_shape:
            x = self.run_pre_shape(imgs, x)

        # 迭代 upsampling
        steps = []
        for i in range(n_iters):
            if i > 0:
                # 图像放大 2 倍，与 x 分辨率增长同步
                imgs = F.interpolate(
                    imgs, scale_factor=2, mode='bilinear', align_corners=False
                )
            x = self.single_step(imgs, x)
            if return_steps:
                steps.append(x)

        # 最后一步：post_shape（转回 tokens 格式）
        if self.post_shape:
            x = self.run_post_shape(x)

        if return_steps:
            return x, steps
        return x