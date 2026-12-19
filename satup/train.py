import os
import argparse
import random
import time
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import open_clip
from lift import LiFT, residual_auto


# ========================== 配置 ==========================
DATAROOT = "data/AID2"
OUTPUT_DIR = "lift_runs"
IMSIZE = 896
LR = 1e-3
BATCH_SIZE = 32
AUGMENT = True
VIS_EVERY = 1
SAVE_EVERY = 5
SEED = 0
MAX_RECURSIVE_SIZE = 128
MAX_RECURSIVE_STEP = 5
# =========================================================

CLIP_CFG = {
    "clip_b16": dict(model="ViT-B-16", patch=16, channel=768),
    "clip_l14": dict(model="ViT-L-14", patch=14, channel=1024),
}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("yes", "true", "t", "1", "y")


def infer_settings(args):
    if args.model_type not in CLIP_CFG:
        raise ValueError(f"Unknown model_type: {args.model_type}")
    cfg = CLIP_CFG[args.model_type]
    args.clip_name = cfg["model"]
    args.patch = cfg["patch"]
    args.channel = cfg["channel"]


# ---------------------- 滑窗版 ClearCLIP 特征提取器 ----------------------
class SlidingWindowClearCLIPFeature(nn.Module):
    """
    滑窗版 ClearCLIP（SPAR 风格 GT 生成器）。
    """

    def __init__(
        self, model_name="ViT-B-16", device="cuda", window_size=224, stride=112
    ):
        super().__init__()
        self.device = device

        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained="openai", device=device
        )
        self.visual = model.visual.eval()
        for p in self.visual.parameters():
            p.requires_grad = False

        self.embed_dim = self.visual.conv1.out_channels
        self.patch_size = self.visual.conv1.kernel_size[0]
        self.window_size = window_size
        self.stride = stride
        self.win_patches = window_size // self.patch_size
        self.stride_patches = stride // self.patch_size
        self.mean = CLIP_MEAN
        self.std = CLIP_STD
        self._printed = False

    @torch.no_grad()
    def _extract_single(self, x):
        B, C, H, W = x.shape
        x = self.visual.conv1(x)
        grid_h, grid_w = x.shape[-2:]
        x_tokens = x.flatten(2).transpose(1, 2)

        cls_token = self.visual.class_embedding.to(x_tokens.dtype)
        pos_embed = self.visual.positional_embedding.to(x_tokens.dtype)
        cls_pos = pos_embed[:1]
        patch_pos = pos_embed[1:]
        old_grid = int(patch_pos.shape[0] ** 0.5)

        if old_grid != grid_h or old_grid != grid_w:
            patch_pos = patch_pos.reshape(1, old_grid, old_grid, -1).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(
                patch_pos, size=(grid_h, grid_w), mode="bicubic", align_corners=False
            )
            patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, -1)
            pos_embed = torch.cat([cls_pos, patch_pos.squeeze(0)], dim=0)

        x_tokens = torch.cat([cls_token.unsqueeze(0).expand(B, 1, -1), x_tokens], dim=1)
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
        heads = attn.num_heads
        dim_head = D // heads

        q = q.view(B, N, heads, dim_head).transpose(1, 2)
        v = v.view(B, N, heads, dim_head).transpose(1, 2)

        attn_map = (q @ q.transpose(-2, -1)) * (dim_head**-0.5)
        attn_map = attn_map.softmax(dim=-1)
        out = (attn_map @ v).transpose(1, 2).reshape(B, N, D)
        out = F.linear(out, attn.out_proj.weight, attn.out_proj.bias)
        out = self.visual.ln_post(out)

        cls = out[:, :1]
        patch = out[:, 1:] - cls
        feat = patch.permute(0, 2, 1).reshape(B, D, grid_h, grid_w)
        return feat

    @torch.no_grad()
    def forward(self, x):
        B, C, H, W = x.shape

        if H <= self.window_size and W <= self.window_size:
            return self._extract_single(x)

        patch_h = H // self.patch_size
        patch_w = W // self.patch_size
        win = self.win_patches
        stride = self.stride_patches

        y_starts = list(range(0, patch_h - win + 1, stride))
        x_starts = list(range(0, patch_w - win + 1, stride))
        if y_starts[-1] + win < patch_h:
            y_starts.append(patch_h - win)
        if x_starts[-1] + win < patch_w:
            x_starts.append(patch_w - win)

        n_win = len(y_starts) * len(x_starts)
        if not self._printed:
            print(
                f"[SlidingWindow] input {H}x{W} → "
                f"{len(y_starts)}x{len(x_starts)}={n_win} windows "
                f"(win={self.window_size}, stride={self.stride})",
                flush=True,
            )
            self._printed = True

        out_sum = torch.zeros(
            B, self.embed_dim, patch_h, patch_w, device=x.device, dtype=torch.float32
        )
        out_cnt = torch.zeros(
            1, 1, patch_h, patch_w, device=x.device, dtype=torch.float32
        )

        for iy in y_starts:
            for ix in x_starts:
                y0 = iy * self.patch_size
                x0 = ix * self.patch_size
                crop = x[:, :, y0 : y0 + self.window_size, x0 : x0 + self.window_size]
                feat = self._extract_single(crop)
                out_sum[:, :, iy : iy + win, ix : ix + win] += feat.float()
                out_cnt[:, :, iy : iy + win, ix : ix + win] += 1.0

        out = (out_sum / out_cnt.clamp(min=1)).to(x.dtype)
        return out

    def extract(self, x):
        return self.forward(x)


# ---------------------- Dataset ----------------------
class FlatImageDataset(Dataset):
    def __init__(self, root, transform=None):
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
        self.paths = sorted([p for e in exts for p in glob(os.path.join(root, e))])
        self.transform = transform
        print(f"[Dataset] Found {len(self.paths)} images in {root}")
        assert len(self.paths) > 0, f"No images found in {root}"

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img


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


def plot_loss_curve(loss_history, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def visualize_epoch(
    fixed_img,
    extractor,
    lift,
    save_dir,
    epoch,
    orig_size,
    patch_size,
    mean,
    std,
    sw_window=None,
    sw_stride=None,
    gt_mode="downsample",
    train_iters=2,
):
    """
    可视化（对齐 UPLiFT 多尺度链）：
      第一行：orig / gt母本 / gt_ds(下采样) / ...
      第二行：L4 / step1..stepN / final
    """
    os.makedirs(save_dir, exist_ok=True)
    L4_vis = int(orig_size / patch_size / 4)

    with torch.no_grad():
        img = fixed_img
        img_4x = img[:, :, ::4, ::4]  # 112

        # 母本 GT：448 原图 → 滑窗拼接 28×28
        feat_gt = extractor(img)

        # UPLiFT 式动态下采样 GT 链
        L1 = feat_gt.shape[-1]
        feat_gt_ds2 = F.adaptive_avg_pool2d(feat_gt, (L1 // 2, L1 // 2))
        feat_gt_ds4 = F.adaptive_avg_pool2d(feat_gt, (L1 // 4, L1 // 4))

        # ★ 递归起点：112→224(bilinear)→CLIP(原生224,不插值位置编码)→avgpool 7×7
        img_4x_up = F.interpolate(
            img_4x, size=(224, 224), mode="bilinear", align_corners=False
        )
        cur_feat = F.adaptive_avg_pool2d(extractor(img_4x_up), (L4_vis, L4_vis))

        # 递归链路：从 L4 (7×7) 逐步 ×2 上采样
        full_guide = lift.image_convs(img)
        rec = [(cur_feat, "L4")]
        cur_size = cur_feat.shape[-1]
        max_size = min(orig_size, MAX_RECURSIVE_SIZE)
        step = 0
        while cur_size < max_size and step < MAX_RECURSIVE_STEP:
            step += 1
            next_size = cur_size * 2
            imgs_2 = F.adaptive_max_pool2d(full_guide, (cur_size, cur_size))
            imgs_1 = F.adaptive_max_pool2d(full_guide, (next_size, next_size))

            x_in = cur_feat
            x = torch.cat([cur_feat, imgs_2], dim=1)
            x = lift.up1(x, imgs_1)
            logits = lift.outc(x)

            if getattr(lift, "use_attender", False):
                logits = lift.attender(logits, x_in)
            else:
                logits = residual_auto(x, logits)

            cur_feat = logits
            cur_size = cur_feat.shape[-1]
            rec.append((cur_feat, f"step{step}"))

    sw_info = ""
    if sw_window is not None and sw_stride is not None:
        sw_info = (
            f"  [SW win={sw_window} stride={sw_stride} | "
            f"gt_mode={gt_mode} iters={train_iters}]"
        )

    # 第一行：orig + 母本 + 下采样 GT 链
    top_imgs = [
        _to_img(img[0], mean, std),
        _to_pca(feat_gt),
        _to_pca(feat_gt_ds2),
        _to_pca(feat_gt_ds4),
    ]
    top_titles = [
        "orig",
        f"gt {feat_gt.shape[-1]}",
        f"gt_ds {feat_gt_ds2.shape[-1]}",
        f"gt_ds {feat_gt_ds4.shape[-1]}",
    ]

    # 第二行：递归链路 + final
    bot_imgs = [_to_pca(f) for f, _ in rec]
    bot_titles = [f"{tag} {f.shape[-1]}" for f, tag in rec]

    final_feat = rec[-1][0]
    if final_feat.shape[-1] != orig_size:
        final_feat = F.interpolate(
            final_feat,
            size=(orig_size, orig_size),
            mode="bilinear",
            align_corners=False,
        )
    bot_imgs.append(_to_pca(final_feat))
    bot_titles.append(f"final {orig_size}")

    n_col = max(len(top_imgs), len(bot_imgs))
    fig, axes = plt.subplots(2, n_col, figsize=(3 * n_col, 6))
    if n_col == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for i in range(n_col):
        if i < len(top_imgs):
            axes[0, i].imshow(top_imgs[i])
            axes[0, i].set_title(top_titles[i], fontsize=9)
        axes[0, i].axis("off")

    for i in range(n_col):
        if i < len(bot_imgs):
            axes[1, i].imshow(bot_imgs[i])
            axes[1, i].set_title(bot_titles[i], fontsize=9)
        axes[1, i].axis("off")

    plt.suptitle(f"Epoch {epoch}{sw_info}", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"epoch{epoch:04d}.png"), bbox_inches="tight")
    plt.close()


# ---------------------- 训练主流程 ----------------------
def main(args):
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    run_dir = os.path.join(OUTPUT_DIR, args.model_type)
    vis_dir = os.path.join(run_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 70)
    print(f"[Config] device={device}, model={args.model_type}, clip={args.clip_name}")
    print(f"[Config] patch={args.patch}, channel={args.channel}, imsize={IMSIZE}")
    print(f"[Config] batch={BATCH_SIZE}, lr={LR}, epochs={args.epochs}")
    print(
        f"[Config] GT=sliding window: window={args.window_size}, stride={args.stride}"
    )
    print(
        f"[Config] use_attender={args.use_attender}, num_connected={args.num_connected}, "
        f"attender_conv_res={args.attender_conv_res}, attender_low_mem={args.attender_low_mem}"
    )
    print(
        f"[Config] conv_residual={args.conv_residual}, conv_one_by={args.conv_one_by}"
    )
    print(
        f"[Config] UPLiFT-aligned: train_iters={args.train_iters}, gt_mode={args.gt_mode}, "
        f"multiscale_weight={args.multiscale_weight}"
    )
    print(
        f"[Config] 母本: 滑窗(448→3x3窗口)→28×28  |  "
        f"起点: 112→224→CLIP(原生224不插值)→avgpool→7×7"
    )
    print(f"[Config] GT_d = avgpool(母本, 2^d)（UPLiFT 动态下采样，语义一致）")
    print(f"[Config] output={run_dir}")
    print("=" * 70, flush=True)

    extractor = SlidingWindowClearCLIPFeature(
        args.clip_name,
        device=device,
        window_size=args.window_size,
        stride=args.stride,
    ).to(device)
    mean, std = extractor.mean, extractor.std

    lift = LiFT(
        args.channel,
        args.patch,
        pre_shape=False,
        post_shape=False,
        use_attender=args.use_attender,
        num_connected=args.num_connected,
        attender_conv_res=args.attender_conv_res,
        attender_low_mem=args.attender_low_mem,
        iters=args.train_iters,  # UPLiFT 式链式多步
        conv_residual=args.conv_residual,
        conv_one_by=args.conv_one_by,
    ).to(device)

    total_p = sum(p.numel() for p in lift.parameters())
    if args.use_attender:
        att_p = sum(p.numel() for p in lift.attender.parameters())
        print(f"[Model] LiFT params={total_p:,} (attender={att_p:,})", flush=True)
    else:
        print(f"[Model] LiFT params={total_p:,} (no attender)", flush=True)

    L1 = int(IMSIZE / args.patch)
    L2 = int(L1 / 2)
    L4 = int(L1 / 4)
    print(f"[Shape] L1={L1}, L2={L2}, L4={L4}", flush=True)

    # GT 覆盖上限：CLIP 母本只有 L1（28×28），最多 2 步（7→14→28）
    max_iters_covered = 2
    if args.train_iters > max_iters_covered:
        print(
            f"[Warn] train_iters={args.train_iters} 超过 GT 覆盖范围"
            f"（CLIP 母本上限 {L1}×{L1}，最多 {max_iters_covered} 步），"
            f"超出步数不参与损失。",
            flush=True,
        )

    tf = [transforms.Resize((IMSIZE, IMSIZE))]
    if AUGMENT:
        tf.append(
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2
            )
        )
    tf += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    dataset = FlatImageDataset(DATAROOT, transform=transforms.Compose(tf))
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8
    )

    FIXED_IMG = "asset/img.jpg"  # 你的绝对路径

    img = Image.open(FIXED_IMG).convert("RGB")
    fixed_sample = (
        transforms.Compose(
            [
                transforms.Resize((IMSIZE, IMSIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )(img)
        .unsqueeze(0)
        .to(device)
    )
    print(f"[Vis] fixed sample = {FIXED_IMG}", flush=True)

    optimizer = torch.optim.Adam(lift.parameters(), lr=LR)
    criterion = torch.nn.CosineEmbeddingLoss()

    loss_history = []
    global_step = 0

    for epoch in range(args.epochs):
        t0 = time.time()
        epoch_loss, num_batches = 0.0, 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        print("-" * 70)
        print(
            f"[Epoch {epoch + 1}/{args.epochs}] start, batches={len(dataloader)}",
            flush=True,
        )

        for batch_index, image_batch in enumerate(dataloader):
            bt0 = time.time()
            image_batch = image_batch.to(device)

            # ============ UPLiFT 式 GT 构造 ============
            with torch.no_grad():
                # 母本：滑窗拼接 28×28（窗口 224 原生，位置编码不插值）
                feat1 = extractor(image_batch)

                # ★ 起点：112→224(bilinear)→CLIP(原生224,不插值)→avgpool→7×7
                img_112 = image_batch[:, :, ::4, ::4]
                img_112_up = F.interpolate(
                    img_112, size=(224, 224), mode="bilinear", align_corners=False
                )
                feat3_224 = extractor(img_112_up)  # 224 → 14×14
                feat3_indep = F.adaptive_avg_pool2d(feat3_224, (L4, L4))  # → 7×7 起点

                # UPLiFT 动态下采样 GT（从母本池化，语义一致）
                feat2_ds = F.adaptive_avg_pool2d(feat1, (L2, L2))  # 14×14

                # 独立 GT（hybrid/independent 模式补充信号；同样走 224 原生路径）
                if args.gt_mode in ("independent", "hybrid"):
                    img_224 = image_batch[:, :, ::2, ::2]  # 224 原生
                    feat2_indep = extractor(img_224)  # 14×14，不插值

            start_feat = feat3_indep

            # ★ UPLiFT 式链式多步：7×7 → 14×14 → 28×28
            gen, steps = lift(
                image_batch[:, :, ::4, ::4],  # 112×112 输入图（每步 ×2）
                start_feat,  # 7×7 独立起点
                iters=args.train_iters,
                return_steps=True,
            )

            # ============ 多步损失 ============
            loss = 0.0
            step_losses = []
            for step_idx, step in enumerate(steps):
                if step_idx == 0:  # 14×14 步
                    g = step.permute(0, 2, 3, 1).reshape(-1, step.shape[1])
                    ones = torch.ones(g.shape[0], device=device)

                    if args.gt_mode == "downsample":
                        f = feat2_ds.permute(0, 2, 3, 1).reshape(-1, feat2_ds.shape[1])
                        step_loss = criterion(g, f, ones)
                    elif args.gt_mode == "independent":
                        f = feat2_indep.permute(0, 2, 3, 1).reshape(
                            -1, feat2_indep.shape[1]
                        )
                        step_loss = criterion(g, f, ones)
                    else:  # hybrid
                        f_i = feat2_indep.permute(0, 2, 3, 1).reshape(
                            -1, feat2_indep.shape[1]
                        )
                        f_d = feat2_ds.permute(0, 2, 3, 1).reshape(
                            -1, feat2_ds.shape[1]
                        )
                        step_loss = criterion(
                            g, f_i, ones
                        ) + args.multiscale_weight * criterion(g, f_d, ones)

                    loss = loss + step_loss
                    step_losses.append(step_loss.item())

                elif step_idx == 1:  # 28×28 步
                    g = step.permute(0, 2, 3, 1).reshape(-1, step.shape[1])
                    f = feat1.permute(0, 2, 3, 1).reshape(-1, feat1.shape[1])
                    ones = torch.ones(g.shape[0], device=device)
                    step_loss = criterion(g, f, ones)
                    loss = loss + step_loss
                    step_losses.append(step_loss.item())

                else:
                    break  # 超出 CLIP GT 覆盖范围

            loss_val = loss.item()
            loss_history.append(loss_val)
            epoch_loss += loss_val
            num_batches += 1
            global_step += 1

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            avg_recent = sum(loss_history[-20:]) / min(len(loss_history), 20)
            step_str = " ".join([f"s{i}={sl:.3f}" for i, sl in enumerate(step_losses)])
            msg = (
                f"Epoch [{epoch + 1}/{args.epochs}] Batch [{batch_index + 1}/{len(dataloader)}] "
                f"step={global_step} loss={loss_val:.4f} [{step_str}] avg20={avg_recent:.4f} "
                f"time={time.time() - bt0:.2f}s"
            )
            if torch.cuda.is_available():
                msg += f" mem={torch.cuda.memory_allocated() / 1e9:.1f}GB"
            print(msg, flush=True)

        epoch_avg = epoch_loss / max(num_batches, 1)
        msg = f"[Epoch {epoch + 1}/{args.epochs}] done avg_loss={epoch_avg:.4f} time={time.time() - t0:.1f}s"
        if torch.cuda.is_available():
            msg += f" peak_mem={torch.cuda.max_memory_allocated() / 1e9:.1f}GB"
        print(msg, flush=True)

        plot_loss_curve(loss_history, os.path.join(vis_dir, "loss_curve.png"))

        if (epoch + 1) % VIS_EVERY == 0:
            print(
                f"[Vis] saving single visualization image at epoch {epoch + 1}",
                flush=True,
            )
            visualize_epoch(
                fixed_sample,
                extractor,
                lift,
                vis_dir,
                epoch + 1,
                IMSIZE,
                args.patch,
                mean,
                std,
                sw_window=args.window_size,
                sw_stride=args.stride,
                gt_mode=args.gt_mode,
                train_iters=args.train_iters,
            )

        if (epoch + 1) % SAVE_EVERY == 0:
            ckpt = os.path.join(run_dir, f"lift_{epoch + 1}.pth")
            torch.save(lift.state_dict(), ckpt)
            print(f"[Save] {ckpt}", flush=True)

    plot_loss_curve(loss_history, os.path.join(vis_dir, "loss_curve.png"))
    print("[Vis] final visualization", flush=True)
    visualize_epoch(
        fixed_sample,
        extractor,
        lift,
        vis_dir,
        args.epochs,
        IMSIZE,
        args.patch,
        mean,
        std,
        sw_window=args.window_size,
        sw_stride=args.stride,
        gt_mode=args.gt_mode,
        train_iters=args.train_iters,
    )

    final_ckpt = os.path.join(run_dir, "lift.pth")
    torch.save(lift.state_dict(), final_ckpt)
    print("=" * 70)
    print(
        f"[Done] final_loss={loss_history[-1] if loss_history else float('nan'):.4f}, ckpt={final_ckpt}"
    )
    print("=" * 70, flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_type", default="clip_b16", type=str, choices=list(CLIP_CFG.keys())
    )
    parser.add_argument("--epochs", default=30, type=int)

    parser.add_argument(
        "--window_size",
        type=int,
        default=224,
        help="滑窗 GT 的窗口大小（ViT 原生 224）",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=112,
        help="滑窗步长：112=50%% 重叠（SPAR 风格），224=无重叠",
    )

    parser.add_argument(
        "--use_attender",
        type=str2bool,
        default=True,
        help="启用 LocalAttender 消除语义漂移",
    )
    parser.add_argument(
        "--num_connected",
        type=int,
        default=5,
        choices=[5, 9, 13, 17, 25],
        help="LocalAttender 邻域连接数",
    )
    parser.add_argument(
        "--attender_conv_res",
        type=str2bool,
        default=True,
        help="attender conv1 是否与 guide 做残差",
    )
    parser.add_argument(
        "--attender_low_mem", action="store_true", help="低显存模式（顺序聚合而非并行）"
    )

    parser.add_argument(
        "--conv_residual",
        type=str2bool,
        default=True,
        help="DoubleConv 是否启用残差连接（对齐原版 UPLiFT）",
    )
    parser.add_argument(
        "--conv_one_by",
        type=str2bool,
        default=True,
        help="DoubleConv 末尾是否加 1x1 conv 输出投影（对齐原版 UPLiFT）",
    )

    parser.add_argument(
        "--train_iters",
        type=int,
        default=2,
        help="UPLiFT 式多步迭代次数："
        "2 = 7×7→14×14→28×28（推荐，覆盖全部 CLIP GT）；"
        "1 = 7×7→14×14",
    )
    parser.add_argument(
        "--gt_mode",
        type=str,
        default="downsample",
        choices=["downsample", "independent", "hybrid"],
        help="GT 来源模式："
        "downsample=严格 UPLiFT（起点独立 + GT 从母本下采样）; "
        "independent=原版（起点独立 + GT 独立提取）; "
        "hybrid=混合（独立 GT 为主 + 下采样 GT 正则）",
    )
    parser.add_argument(
        "--multiscale_weight",
        type=float,
        default=0.5,
        help="hybrid 模式下下采样 GT 的正则权重",
    )

    args = parser.parse_args()
    infer_settings(args)
    return args


if __name__ == "__main__":
    main(parse_args())
