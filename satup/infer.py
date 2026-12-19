#!/usr/bin/env python
"""
Infer: 单张遥感影像的最终递归 PCA 可视化
----------------------------------------
用法：
    python infer.py --weight lift_runs/clip_b16/lift.pth \
                    --image  data/AID/test.jpg \
                    --output infer_result.png

逻辑与训练脚本 visualize_epoch() 的递归链路完全一致：
    img_4x (112)  --extractor--> L4 特征 (7x7)
        │
        ▼  循环（每次 ×2，最多 5 步）
    cur_feat ⊕ guide(cur_size)  --up1/outc/attender-->  cur_feat
        │
        ▼
    final_feat --interpolate--> 448x448  --PCA-->  RGB 可视化
"""
import os
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import open_clip
from lift import LiFT


# ========================== 常量（与训练脚本保持一致） ==========================
IMSIZE             = 448
MAX_RECURSIVE_SIZE = 128
MAX_RECURSIVE_STEP = 5

CLIP_CFG = {
    'clip_b16': dict(model='ViT-B-16', patch=16, channel=768),
    'clip_l14': dict(model='ViT-L-14', patch=14, channel=1024),
}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)
# =============================================================================


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ('yes', 'true', 't', '1', 'y')


# ---------------------- 滑窗版 ClearCLIP（与训练脚本一致） ----------------------
class SlidingWindowClearCLIPFeature(nn.Module):
    def __init__(self, model_name="ViT-B-16", device="cuda",
                 window_size=224, stride=112):
        super().__init__()
        self.device = device

        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained="openai", device=device
        )
        self.visual = model.visual.eval()
        for p in self.visual.parameters():
            p.requires_grad = False

        self.embed_dim    = self.visual.conv1.out_channels
        self.patch_size   = self.visual.conv1.kernel_size[0]
        self.window_size  = window_size
        self.stride       = stride
        self.win_patches  = window_size // self.patch_size
        self.stride_patches = stride // self.patch_size
        self.mean = CLIP_MEAN
        self.std  = CLIP_STD
        self._printed = False

    @torch.no_grad()
    def _extract_single(self, x):
        B, C, H, W = x.shape
        x = self.visual.conv1(x)
        grid_h, grid_w = x.shape[-2:]
        x_tokens = x.flatten(2).transpose(1, 2)

        cls_token = self.visual.class_embedding.to(x_tokens.dtype)
        pos_embed = self.visual.positional_embedding.to(x_tokens.dtype)
        cls_pos   = pos_embed[:1]
        patch_pos = pos_embed[1:]
        old_grid  = int(patch_pos.shape[0] ** 0.5)

        if old_grid != grid_h or old_grid != grid_w:
            patch_pos = patch_pos.reshape(1, old_grid, old_grid, -1).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(patch_pos, size=(grid_h, grid_w),
                                      mode="bicubic", align_corners=False)
            patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, -1)
            pos_embed = torch.cat([cls_pos, patch_pos.squeeze(0)], dim=0)

        x_tokens = torch.cat(
            [cls_token.unsqueeze(0).expand(B, 1, -1), x_tokens], dim=1
        )
        x_tokens = x_tokens + pos_embed
        x_tokens = self.visual.ln_pre(x_tokens)

        blocks = self.visual.transformer.resblocks
        for i in range(len(blocks) - 1):
            x_tokens = blocks[i](x_tokens)

        last = blocks[-1]
        x = last.ln_1(x_tokens)
        attn = last.attn
        qkv = F.linear(x, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        B, N, D = q.shape
        heads    = attn.num_heads
        dim_head = D // heads

        q = q.view(B, N, heads, dim_head).transpose(1, 2)
        v = v.view(B, N, heads, dim_head).transpose(1, 2)

        attn_map = (q @ q.transpose(-2, -1)) * (dim_head ** -0.5)
        attn_map = attn_map.softmax(dim=-1)
        out = (attn_map @ v).transpose(1, 2).reshape(B, N, D)
        out = F.linear(out, attn.out_proj.weight, attn.out_proj.bias)
        out = self.visual.ln_post(out)

        cls   = out[:, :1]
        patch = out[:, 1:] - cls
        feat  = patch.permute(0, 2, 1).reshape(B, D, grid_h, grid_w)
        return feat

    @torch.no_grad()
    def forward(self, x):
        B, C, H, W = x.shape

        if H <= self.window_size and W <= self.window_size:
            return self._extract_single(x)

        patch_h = H // self.patch_size
        patch_w = W // self.patch_size
        win     = self.win_patches
        stride  = self.stride_patches

        y_starts = list(range(0, patch_h - win + 1, stride))
        x_starts = list(range(0, patch_w - win + 1, stride))
        if y_starts[-1] + win < patch_h:
            y_starts.append(patch_h - win)
        if x_starts[-1] + win < patch_w:
            x_starts.append(patch_w - win)

        n_win = len(y_starts) * len(x_starts)
        if not self._printed:
            print(f"[SlidingWindow] input {H}x{W} → "
                  f"{len(y_starts)}x{len(x_starts)}={n_win} windows "
                  f"(win={self.window_size}, stride={self.stride})", flush=True)
            self._printed = True

        out_sum = torch.zeros(B, self.embed_dim, patch_h, patch_w,
                              device=x.device, dtype=torch.float32)
        out_cnt = torch.zeros(1, 1, patch_h, patch_w,
                              device=x.device, dtype=torch.float32)

        for iy in y_starts:
            for ix in x_starts:
                y0 = iy * self.patch_size
                x0 = ix * self.patch_size
                crop = x[:, :, y0:y0+self.window_size, x0:x0+self.window_size]
                feat = self._extract_single(crop)
                out_sum[:, :, iy:iy+win, ix:ix+win] += feat.float()
                out_cnt[:, :, iy:iy+win, ix:ix+win] += 1.0

        return (out_sum / out_cnt.clamp(min=1)).to(x.dtype)

    def extract(self, x):
        return self.forward(x)


# ---------------------- 可视化工具 ----------------------
def _to_img(t, mean, std):
    t = t.detach().cpu()
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (t * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def _to_pca(t):
    t = t[0] if t.dim() == 4 else t
    t = t.detach().float().cpu()
    C, H, W = t.shape
    flat = t.permute(1, 2, 0).reshape(-1, C)
    flat = flat - flat.mean(dim=0, keepdim=True)
    _, _, V = torch.pca_lowrank(flat, q=3, center=False)
    pca = (flat @ V).reshape(H, W, 3).numpy()
    for i in range(3):
        c = pca[:, :, i]
        pca[:, :, i] = (c - c.min()) / (c.max() - c.min() + 1e-8)
    return np.clip(pca, 0, 1)


# ---------------------- 递归上采样（核心，与 visualize_epoch 一致） ----------------------
@torch.no_grad()
def recursive_upsample(lift, extractor, img_t):
    """
    从 img_4x (112) 的 L4 特征开始，按 UPLiFT 递归逻辑迭代上采样，
    直到 cur_size >= min(IMSIZE, MAX_RECURSIVE_SIZE) 或达到 MAX_RECURSIVE_STEP。
    返回最终特征 [B, C, H, W]（patch 空间的最终层）。
    """
    img_4x     = img_t[:, :, ::4, ::4]                 # 112x112
    full_guide = lift.image_convs(img_t)               # 448 引导信号
    cur_feat   = extractor(img_4x)                     # L4: 7x7
    cur_size   = cur_feat.shape[-1]
    max_size   = min(IMSIZE, MAX_RECURSIVE_SIZE)
    step       = 0

    print(f"[Recursive] start: cur_size={cur_size}, max_size={max_size}", flush=True)

    while cur_size < max_size and step < MAX_RECURSIVE_STEP:
        step += 1
        next_size = cur_size * 2
        imgs_2 = F.adaptive_max_pool2d(full_guide, (cur_size, cur_size))
        imgs_1 = F.adaptive_max_pool2d(full_guide, (next_size, next_size))

        x_in = cur_feat
        x = torch.cat([cur_feat, imgs_2], dim=1)
        x = lift.up1(x, imgs_1)
        logits = lift.outc(x)
        if getattr(lift, 'use_attender', False):
            logits = lift.attender(logits, x_in)

        cur_feat = logits
        cur_size = cur_feat.shape[-1]
        print(f"[Recursive] step {step}: → {cur_size}x{cur_size}", flush=True)

    return cur_feat


# ---------------------- 参数 & 主流程 ----------------------
def parse_args():
    p = argparse.ArgumentParser('Single-image recursive PCA inference')
    p.add_argument('--weight', default='lift_runs/clip_b16/lift_30.pth', type=str,
                   help='LiFT 权重 .pth 文件路径')
    p.add_argument('--image',  default='data/AID/P0016654.jpg', type=str,
                   help='单张遥感影像路径')
    p.add_argument('--output', default='infer_result.png', type=str,
                   help='输出可视化 PNG 路径')

    # 模型配置（需与训练时一致）
    p.add_argument('--model_type', default='clip_b16',
                   choices=list(CLIP_CFG.keys()))
    p.add_argument('--window_size', type=int, default=224)
    p.add_argument('--stride', type=int, default=112)
    p.add_argument('--use_attender', type=str2bool, default=True)
    p.add_argument('--num_connected', type=int, default=5,
                   choices=[5, 9, 13, 17, 25])
    p.add_argument('--attender_conv_res', type=str2bool, default=True)
    p.add_argument('--attender_low_mem', action='store_true')

    # 可选：只保存 PCA，不画对比图
    p.add_argument('--pca_only', default=True, action='store_true',
                   help='仅输出 PCA 图，不并排显示原图')
    return p.parse_args()


def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg    = CLIP_CFG[args.model_type]
    clip_name, patch, channel = cfg['model'], cfg['patch'], cfg['channel']

    print("=" * 70)
    print(f"[Config] device={device}, model_type={args.model_type}, clip={clip_name}")
    print(f"[Config] patch={patch}, channel={channel}, imsize={IMSIZE}")
    print(f"[Config] weight={args.weight}")
    print(f"[Config] image ={args.image}")
    print("=" * 70, flush=True)

    # 1) 特征提取器（滑窗 ClearCLIP）
    extractor = SlidingWindowClearCLIPFeature(
        clip_name, device=device,
        window_size=args.window_size, stride=args.stride,
    ).to(device)
    mean, std = extractor.mean, extractor.std

    # 2) LiFT 模型
    lift = LiFT(
        channel, patch,
        pre_shape=False, post_shape=False,
        use_attender=args.use_attender,
        num_connected=args.num_connected,
        attender_conv_res=args.attender_conv_res,
        attender_low_mem=args.attender_low_mem,
    ).to(device)

    state = torch.load(args.weight, map_location=device)
    lift.load_state_dict(state)
    lift.eval()
    print(f"[Weight] loaded: {args.weight}", flush=True)

    # 3) 读取影像 → 448
    img_pil = Image.open(args.image).convert('RGB')
    orig_wh = img_pil.size
    img_pil = img_pil.resize((IMSIZE, IMSIZE), Image.BICUBIC)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    img_t = tf(img_pil).unsqueeze(0).to(device)
    print(f"[Image] {args.image}  orig={orig_wh}  resize={IMSIZE}x{IMSIZE}", flush=True)

    # 4) 递归上采样
    final_feat = recursive_upsample(lift, extractor, img_t)

    # 5) 对齐到 IMSIZE（与 visualize_epoch 中的最终插值保持一致）
    if final_feat.shape[-1] != IMSIZE:
        final_feat = F.interpolate(final_feat, size=(IMSIZE, IMSIZE),
                                   mode='bilinear', align_corners=False)
        print(f"[Align] interpolate → {IMSIZE}x{IMSIZE}", flush=True)

    # 6) PCA 可视化
    pca = _to_pca(final_feat)
    orig = _to_img(img_t[0], mean, std)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    if args.pca_only:
        plt.imsave(args.output, pca)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(orig)
        axes[0].set_title('Input Image (resized 448)', fontsize=11)
        axes[0].axis('off')

        axes[1].imshow(pca)
        axes[1].set_title(f'Final Recursive PCA ({IMSIZE}x{IMSIZE})', fontsize=11)
        axes[1].axis('off')

        plt.suptitle(
            f'infer: {os.path.basename(args.image)}  |  '
            f'weight={os.path.basename(args.weight)}  |  '
            f'model={args.model_type}',
            fontsize=10
        )
        plt.tight_layout()
        plt.savefig(args.output, bbox_inches='tight', dpi=150)
        plt.close(fig)

    print("=" * 70)
    print(f"[Done] saved → {args.output}")
    print("=" * 70, flush=True)


if __name__ == '__main__':
    main(parse_args())