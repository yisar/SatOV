import os, argparse, random, time
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import open_clip
from lift import LiFT


# ========================== 配置 ==========================
DATAROOT   = 'data/AID2'
OUTPUT_DIR = 'lift_runs'
IMSIZE     = 448
LR         = 1e-3
BATCH_SIZE = 32
AUGMENT    = True
VIS_EVERY  = 1
SAVE_EVERY = 5
SEED       = 0
MULTI_STEP = True
# =========================================================

CLIP_CFG = {
    'clip_b16': dict(model='ViT-B-16', patch=16, channel=768),
    'clip_l14': dict(model='ViT-L-14', patch=14, channel=1024),
}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)


def str2bool(v):
    return v if isinstance(v, bool) else str(v).lower() in ('yes','true','t','1','y')


def infer_settings(args):
    cfg = CLIP_CFG[args.model_type]
    args.clip_name = cfg['model']
    args.patch     = cfg['patch']
    args.channel   = cfg['channel']


# ---------------------- ClearCLIP 特征提取器 ----------------------
class ClearCLIPFeature(nn.Module):
    def __init__(self, model_name="ViT-B-16", device="cuda"):
        super().__init__()
        self.device = device
        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained="openai", device=device)
        self.visual = model.visual.eval()
        for p in self.visual.parameters():
            p.requires_grad = False
        self.embed_dim  = self.visual.conv1.out_channels
        self.patch_size = self.visual.conv1.kernel_size[0]
        self.mean, self.std = CLIP_MEAN, CLIP_STD

    @torch.no_grad()
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.visual.conv1(x)
        grid_h, grid_w = x.shape[-2:]
        x_tokens = x.flatten(2).transpose(1, 2)

        cls_token = self.visual.class_embedding.to(x_tokens.dtype)
        pos_embed = self.visual.positional_embedding.to(x_tokens.dtype)
        cls_pos, patch_pos = pos_embed[:1], pos_embed[1:]
        old_grid = int(patch_pos.shape[0] ** 0.5)

        if old_grid != grid_h or old_grid != grid_w:
            patch_pos = patch_pos.reshape(1, old_grid, old_grid, -1).permute(0,3,1,2)
            patch_pos = F.interpolate(patch_pos, size=(grid_h, grid_w),
                                      mode="bicubic", align_corners=False)
            patch_pos = patch_pos.permute(0,2,3,1).reshape(1, grid_h*grid_w, -1)
            pos_embed = torch.cat([cls_pos, patch_pos.squeeze(0)], dim=0)

        x_tokens = torch.cat([cls_token.unsqueeze(0).expand(B,1,-1), x_tokens], dim=1)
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

        attn_map = (q @ q.transpose(-2, -1)) * (dim_head ** -0.5)
        attn_map = attn_map.softmax(dim=-1)
        out = (attn_map @ v).transpose(1, 2).reshape(B, N, D)
        out = F.linear(out, attn.out_proj.weight, attn.out_proj.bias)
        out = self.visual.ln_post(out)

        cls   = out[:, :1]
        patch = out[:, 1:] - cls
        return patch.permute(0, 2, 1).reshape(B, D, grid_h, grid_w)


# ---------------------- Dataset ----------------------
class FlatImageDataset(Dataset):
    def __init__(self, root, transform=None):
        exts = ('*.jpg','*.jpeg','*.png','*.bmp','*.webp')
        self.paths = sorted([p for e in exts for p in glob(os.path.join(root, e))])
        self.transform = transform
        print(f"[Dataset] Found {len(self.paths)} images in {root}")
        assert self.paths

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img) if self.transform else img


# ---------------------- 可视化 ----------------------
def _to_img(t, mean, std):
    t = t.detach().cpu()
    m = torch.tensor(mean).view(3,1,1)
    s = torch.tensor(std).view(3,1,1)
    return (t*s + m).clamp(0,1).permute(1,2,0).numpy()


def _to_pca(t):
    t = t[0] if t.dim() == 4 else t
    t = t.detach().float().cpu()
    C, H, W = t.shape
    flat = t.permute(1,2,0).reshape(-1, C)
    flat = flat - flat.mean(dim=0, keepdim=True)
    _, _, V = torch.pca_lowrank(flat, q=3, center=False)
    pca = (flat @ V).reshape(H, W, 3).numpy()
    for i in range(3):
        c = pca[:,:,i]
        pca[:,:,i] = (c - c.min()) / (c.max() - c.min() + 1e-8)
    return np.clip(pca, 0, 1)


def plot_loss_curve(loss_history, save_path):
    plt.figure(figsize=(8,5))
    plt.plot(loss_history)
    plt.xlabel('Iteration'); plt.ylabel('Loss'); plt.title('Training Loss')
    plt.grid(True); plt.tight_layout()
    plt.savefig(save_path); plt.close()


def visualize_epoch(fixed_img, extractor, lift, save_dir, epoch,
                    orig_size, patch_size, mean, std):
    """
    Row 1: CNN 引导分支 —— 一次编码，按需下采样
         orig → CNN full guide 448 → guide ↓28 (给 448 步) → guide ↓14 (给 224 步)
    Row 2: CLIP 特征分支 —— 迭代 2× 上采样
         CLIP(112) 7×7 → gen 14×14 → gen 28×28 → CLIP(448) GT 对照
    """
    os.makedirs(save_dir, exist_ok=True)
    grid_full = orig_size // patch_size   # 28 (448 下的 patch grid)

    with torch.no_grad():
        img = fixed_img                                # [B,3,448,448]
        img_224 = img[:, :, ::2, ::2]                  # [B,3,224,224]
        img_112 = img[:, :, ::4, ::4]                  # [B,3,112,112]

        # === CNN 引导分支：一次编码 → 按需下采样到 patch grid ===
        full_guide = lift.image_convs(img)             # [B,32,448,448] 全分辨率
        guide_28 = F.interpolate(full_guide, size=(grid_full, grid_full),
                                 mode='nearest')       # 给 448 步用，28×28
        guide_14 = F.interpolate(full_guide, size=(grid_full // 2, grid_full // 2),
                                 mode='nearest')       # 给 224 步用，14×14

        # === CLIP 特征分支：迭代上采样 ===
        feat_112 = extractor(img_112)                  # 7×7   起点
        feat_224 = extractor(img_224)                  # 14×14 GT（step1 目标）
        feat_448 = extractor(img)                      # 28×28 GT（step2 目标）

        gen_224 = lift(img_224, feat_112)              # 7 → 14  (step1)
        gen_448 = lift(img, gen_224)                   # 14 → 28 (step2)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))

    # --- Row 1: CNN 引导分支 ---
    row1 = [
        (_to_img(img[0], mean, std),
         f'orig {orig_size}×{orig_size} (RGB)'),
        (_to_pca(full_guide),
         f'CNN full {full_guide.shape[-1]}×{full_guide.shape[-1]}  (encode once)'),
        (_to_pca(guide_28),
         f'CNN guide ↓{guide_28.shape[-1]}×{guide_28.shape[-1]}  (for 448 step)'),
        (_to_pca(guide_14),
         f'CNN guide ↓{guide_14.shape[-1]}×{guide_14.shape[-1]}  (for 224 step)'),
    ]
    for i, (im, title) in enumerate(row1):
        axes[0, i].imshow(im)
        axes[0, i].set_title(title, fontsize=8)
        axes[0, i].axis('off')

    # --- Row 2: CLIP 上采样分支 ---
    row2 = [
        (_to_pca(feat_112),
         f'CLIP start {feat_112.shape[-1]}×{feat_112.shape[-1]}  (112 input)'),
        (_to_pca(gen_224),
         f'CLIP ↑ {gen_224.shape[-1]}×{gen_224.shape[-1]}  (step1: 7→14)'),
        (_to_pca(gen_448),
         f'CLIP ↑ {gen_448.shape[-1]}×{gen_448.shape[-1]}  (step2: 14→28)'),
        (_to_pca(feat_448),
         f'CLIP GT {feat_448.shape[-1]}×{feat_448.shape[-1]}  (448 ref)'),
    ]
    for i, (im, title) in enumerate(row2):
        axes[1, i].imshow(im)
        axes[1, i].set_title(title, fontsize=8)
        axes[1, i].axis('off')

    plt.suptitle(
        f'Epoch {epoch}  |  Row1: CNN guide (encode once → downsample per-step)  '
        f'Row2: CLIP feature (iterative 2× upsample)',
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'epoch{epoch:04d}.png'),
                bbox_inches='tight')
    plt.close()


# ---------------------- 训练主流程 ----------------------
def main(args):
    random.seed(SEED); torch.manual_seed(SEED); np.random.seed(SEED)

    run_dir = os.path.join(OUTPUT_DIR, args.model_type)
    vis_dir = os.path.join(run_dir, 'vis')
    os.makedirs(vis_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("=" * 70)
    print(f"[Config] device={device}, model={args.model_type}, clip={args.clip_name}")
    print(f"[Config] patch={args.patch}, channel={args.channel}, imsize={IMSIZE}")
    print(f"[Config] multi_step={MULTI_STEP}")
    print(f"[Config] guidance = full-resolution CNN encoder (encode once → downsample)")
    print(f"[Config] CLIP     = iterative 2× upsampling")
    print("=" * 70, flush=True)

    extractor = ClearCLIPFeature(args.clip_name, device=device).to(device)
    mean, std = extractor.mean, extractor.std

    lift = LiFT(
        args.channel, args.patch,
        pre_shape=False, post_shape=False,
        use_attender=args.use_attender,
        num_connected=args.num_connected,
        attender_conv_res=args.attender_conv_res,
        attender_low_mem=args.attender_low_mem,
    ).to(device)
    print(f"[Model] LiFT params={sum(p.numel() for p in lift.parameters()):,}", flush=True)

    tf = [transforms.Resize((IMSIZE, IMSIZE))]
    if AUGMENT:
        tf.append(transforms.ColorJitter(0.2, 0.2, 0.2, 0.2))
    tf += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    dataset = FlatImageDataset(DATAROOT, transform=transforms.Compose(tf))
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8)

    fixed_sample = dataset[0].unsqueeze(0).to(device)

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
        print(f"[Epoch {epoch+1}/{args.epochs}] start, batches={len(dataloader)}", flush=True)

        for batch_index, image_batch in enumerate(dataloader):
            bt0 = time.time()
            image_batch = image_batch.to(device)

            img_448 = image_batch
            img_224 = image_batch[:, :, ::2, ::2]
            img_112 = image_batch[:, :, ::4, ::4]

            with torch.no_grad():
                feat_448 = extractor(img_448)
                feat_224 = extractor(img_224)
                feat_112 = extractor(img_112)

            loss = 0.0

            # 224 → 448 (direct)
            gen_448_direct = lift(img_448, feat_224)
            g = gen_448_direct.permute(0,2,3,1).reshape(-1, gen_448_direct.shape[1])
            f = feat_448.permute(0,2,3,1).reshape(-1, feat_448.shape[1])
            loss = loss + criterion(g, f, torch.ones(g.shape[0], device=device))

            # 112 → 224 (direct)
            gen_224 = lift(img_224, feat_112)
            g = gen_224.permute(0,2,3,1).reshape(-1, gen_224.shape[1])
            f = feat_224.permute(0,2,3,1).reshape(-1, feat_224.shape[1])
            loss = loss + criterion(g, f, torch.ones(g.shape[0], device=device))

            if MULTI_STEP:
                # 112 → 224 → 448 (iter)
                gen_448_iter = lift(img_448, gen_224)
                g = gen_448_iter.permute(0,2,3,1).reshape(-1, gen_448_iter.shape[1])
                f = feat_448.permute(0,2,3,1).reshape(-1, feat_448.shape[1])
                loss = loss + criterion(g, f, torch.ones(g.shape[0], device=device))

            loss_val = loss.item()
            loss_history.append(loss_val); epoch_loss += loss_val
            num_batches += 1; global_step += 1

            loss.backward(); optimizer.step(); optimizer.zero_grad()

            avg_recent = sum(loss_history[-20:]) / min(len(loss_history), 20)
            msg = (f'Epoch [{epoch+1}/{args.epochs}] Batch [{batch_index+1}/{len(dataloader)}] '
                   f'step={global_step} loss={loss_val:.4f} avg20={avg_recent:.4f} '
                   f'time={time.time()-bt0:.2f}s')
            if torch.cuda.is_available():
                msg += f' mem={torch.cuda.memory_allocated()/1e9:.1f}GB'
            print(msg, flush=True)

        epoch_avg = epoch_loss / max(num_batches, 1)
        msg = f'[Epoch {epoch+1}/{args.epochs}] done avg_loss={epoch_avg:.4f} time={time.time()-t0:.1f}s'
        if torch.cuda.is_available():
            msg += f' peak_mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB'
        print(msg, flush=True)

        plot_loss_curve(loss_history, os.path.join(vis_dir, 'loss_curve.png'))

        if (epoch + 1) % VIS_EVERY == 0:
            visualize_epoch(fixed_sample, extractor, lift, vis_dir,
                            epoch + 1, IMSIZE, args.patch, mean, std)

        if (epoch + 1) % SAVE_EVERY == 0:
            ckpt = os.path.join(run_dir, f'lift_{epoch+1}.pth')
            torch.save(lift.state_dict(), ckpt)
            print(f'[Save] {ckpt}', flush=True)

    plot_loss_curve(loss_history, os.path.join(vis_dir, 'loss_curve.png'))
    visualize_epoch(fixed_sample, extractor, lift, vis_dir,
                    args.epochs, IMSIZE, args.patch, mean, std)

    final_ckpt = os.path.join(run_dir, 'lift.pth')
    torch.save(lift.state_dict(), final_ckpt)
    print("=" * 70)
    print(f'[Done] final_loss={loss_history[-1] if loss_history else float("nan"):.4f}, '
          f'ckpt={final_ckpt}')
    print("=" * 70, flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_type', default='clip_b16', type=str, choices=list(CLIP_CFG.keys()))
    p.add_argument('--epochs', default=30, type=int)
    p.add_argument('--use_attender', type=str2bool, default=True)
    p.add_argument('--num_connected', type=int, default=5, choices=[5,9,13,17,25])
    p.add_argument('--attender_conv_res', type=str2bool, default=True)
    p.add_argument('--attender_low_mem', action='store_true')
    args = p.parse_args()
    infer_settings(args)
    return args


if __name__ == '__main__':
    main(parse_args())