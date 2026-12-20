import torch
import torch.nn as nn
import torch.nn.functional as F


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
# LocalAttender（保持不动）
# ============================================================
class LocalAttender(nn.Module):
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
# DoubleConv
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
            out = residual_auto(x, out)
        return out


# ============================================================
# Up：guide 的唯一注入点就在 forward 里的 torch.cat
# ============================================================
class Up(nn.Module):
    """
    输入 x:     [B, C,   H,   W]
    输入 guide: [B, 32, 2H,  2W]   ← 目标分辨率的高分辨率引导
    输出:       [B, C, 2H,  2W]
    """
    def __init__(self, in_channels, out_channels, residual=True, one_by=True):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv_1 = DoubleConv(
            (in_channels // 2) + 32, out_channels // 2,
            residual=residual, one_by=one_by,
        )

    def forward(self, x, guide):
        x = self.up(x)                       # [B, C, H, W] → [B, C//2, 2H, 2W]
        x = torch.cat([x, guide], dim=1)     # ★ 注入 guide：此时空间已对齐 2H×2W
        x = self.conv_1(x)
        return x


# ============================================================
# LiFT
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
        iters=1,
        conv_residual=True,
        conv_one_by=True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.pre_shape = pre_shape
        self.post_shape = post_shape
        self.use_attender = use_attender
        self.iters = iters

        # ★ 关键：Up 的输入是纯 feat 通道（in_channels），不再 +32
        self.up1 = Up(
            in_channels, in_channels,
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

        # 全分辨率 CNN 引导编码器 [B,3,H,W] → [B,32,H,W]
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

    def run_pre_shape(self, imgs, x):
        H = int(imgs.shape[2] / self.patch_size)
        W = int(imgs.shape[3] / self.patch_size)
        x = x.permute(0, 2, 1)
        x = x.reshape(x.shape[0], -1, H, W)
        return x

    def run_post_shape(self, x):
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        return x

    def single_step(self, x, guide_level):
        x_in = x
        # ★ 已删除 torch.cat([x, guide_level]) —— Up.forward 内部才会 cat
        x = self.up1(x, guide_level)
        logits = self.outc(x)

        if self.use_attender:
            logits = self.attender(logits, x_in)
        else:
            logits = residual_auto(x, logits)
        return logits

    def enable_iterative(self, iters):
        assert iters > 0, "iters must be positive"
        self.iters = iters

    def forward(self, imgs, x, iters=None, return_steps=False):
        n_iters = self.iters if iters is None else iters

        if self.pre_shape:
            x = self.run_pre_shape(imgs, x)

        # 全分辨率 CNN 引导图，只算一次
        full_guide = self.image_convs(imgs)

        steps = []
        for _ in range(n_iters):
            B, C, H, W = x.shape
            target_h, target_w = H * 2, W * 2
            # 采样到本轮输出的目标尺寸（= 2H×2W），与 up(x) 输出空间一致
            guide_level = F.interpolate(
                full_guide, size=(target_h, target_w), mode="nearest"
            )
            x = self.single_step(x, guide_level)
            if return_steps:
                steps.append(x)

        if self.post_shape:
            x = self.run_post_shape(x)

        if return_steps:
            return x, steps
        return x