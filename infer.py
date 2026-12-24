import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision import transforms
from torchvision.utils import draw_segmentation_masks

from model import CLIPResQQ
from HSI2RGB import HSI2RGB

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid


def load_hsi_rgb(hsi_path: str):
    ext = os.path.splitext(hsi_path)[1].lower()
    if ext == ".mat":
        import scipy.io as spio

        try:
            mat = spio.loadmat(hsi_path)
            data_keys = [k for k in mat.keys() if not k.startswith("__")]
            if not data_keys:
                raise ValueError(f"MAT 文件中未找到数据变量: {hsi_path}")
            hsi = mat[data_keys[0]].astype(np.float32)
            wl = np.squeeze(mat["wl"]).tolist() if "wl" in mat else None
        except NotImplementedError:
            import h5py

            with h5py.File(hsi_path, "r") as f:
                data_keys = [k for k in f.keys() if not k.startswith("#")]
                if not data_keys:
                    raise ValueError(f"HDF5/MAT v7.3 文件中未找到数据变量: {hsi_path}")
                raw = np.array(f[data_keys[0]], dtype=np.float32)
                # MATLAB v7.3 常见存储为 [B, W, H] 或 [C, H, W]，统一转为 [H, W, B]
                if raw.ndim == 3:
                    hsi = np.transpose(raw, (2, 1, 0))
                else:
                    raise ValueError(f"期望 3D 高光谱数据，得到 {raw.shape}")

                if "wl" in f:
                    wl = np.array(f["wl"]).squeeze().tolist()
                else:
                    wl = None

        if hsi.ndim != 3:
            raise ValueError(f"期望 [H,W,B] 高光谱数据，得到 {hsi.shape}")
        ydim, xdim, zdim = hsi.shape
        if wl is None:
            wl = np.linspace(430, 860, zdim).tolist()

        hsi_flat = hsi.reshape(-1, zdim)
        hsi_flat = hsi_flat / (hsi_flat.max() + 1e-8)
        rgb = HSI2RGB(wl, hsi_flat, ydim, xdim, 65, 0.002)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        return np.clip(rgb, 0.0, 1.0).astype(np.float32), (ydim, xdim, zdim)

    if ext in [".tif", ".tiff"]:
        import rasterio
        with rasterio.open(hsi_path) as src:
            hsi = src.read().astype(np.float32).transpose(1, 2, 0)
        H, W, B = hsi.shape
        rgb = hsi[:, :, -3:].copy()
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
        return np.clip(rgb, 0.0, 1.0).astype(np.float32), (H, W, B)

    raise ValueError(f"不支持的高光谱格式: {ext}")


@torch.no_grad()
def infer_single_hsi(
    hsi_path: str,
    out_save_path: str,
    model: CLIPResQQ,
    device: str,
    window_size: int,
    stride: int,
    classnames: list,
    custom_palette: list,
    show_plot: bool = False,
):
    win = window_size
    clip_norm = transforms.Normalize((0.4814, 0.4578, 0.4082), (0.2686, 0.2613, 0.2757))
    legend_colors = [tuple(ch / 255 for ch in rgb) for rgb in custom_palette]

    rgb_np, (H, W, _) = load_hsi_rgb(hsi_path)
    rgb_pil = Image.fromarray((rgb_np * 255).astype(np.uint8))
    img_tensor = TF.to_tensor(rgb_pil).multiply(255).to(torch.uint8)

    device_t = torch.device(device)
    all_probs = []
    all_features = []
    all_positions = []

    y_steps = sorted(set(list(range(0, max(H - win, 0), stride)) + [max(H - win, 0)]))
    x_steps = sorted(set(list(range(0, max(W - win, 0), stride)) + [max(W - win, 0)]))
    print(f">>> {os.path.basename(hsi_path)}: 滑动窗口 {len(y_steps)}x{len(x_steps)}")

    for y in y_steps:
        for x in x_steps:
            crop_rgb = rgb_pil.crop((x, y, min(x + win, W), min(y + win, H)))
            if crop_rgb.size != (win, win):
                crop_rgb = crop_rgb.resize((win, win), Image.BILINEAR)

            input_clip = transforms.Compose([
                transforms.Resize((win, win)),
                transforms.ToTensor(),
                clip_norm,
            ])(crop_rgb).unsqueeze(0).to(device_t)

            input_guide = transforms.Compose([
                transforms.Resize((win * 2, win * 2)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])(crop_rgb).unsqueeze(0).to(device_t)

            feat = model.extract_patch_features(input_clip)
            all_features.append(feat.squeeze(0).cpu())

            output = model(input_clip, hr_guide=input_guide)
            output = F.interpolate(output, size=(win, win), mode="bilinear", align_corners=False)
            probs = F.softmax(output, dim=1).squeeze(0)
            all_probs.append(probs.cpu())
            all_positions.append((y, x))

    all_feats = torch.stack([f.to(device_t) for f in all_features], dim=0)
    N, D, Hf, Wf = all_feats.shape

    global_anchor = F.normalize(all_feats.mean(dim=(0, 2, 3), keepdim=True), dim=1)
    keys = F.normalize(all_feats.flatten(start_dim=2), dim=1)
    scores = torch.einsum("d, n d l -> n l", global_anchor.squeeze(), keys)
    attn = F.softmax(scores / 0.3, dim=0)
    attn_maps_win = F.interpolate(attn.reshape(N, 1, Hf, Wf), size=(win, win), mode="bilinear", align_corners=False)

    C = len(classnames)
    acc_probs = torch.zeros((C, H, W), dtype=torch.float32, device=device_t)
    acc_weights = torch.zeros((H, W), dtype=torch.float32, device=device_t)

    hann_1d = torch.hann_window(win, device=device_t)
    hann_2d = torch.outer(hann_1d, hann_1d)

    for idx, (y, x) in enumerate(all_positions):
        prob = all_probs[idx].to(device_t)
        attn_map = attn_maps_win[idx] * hann_2d + 1e-4
        y_end, x_end = min(y + win, H), min(x + win, W)
        ph, pw = y_end - y, x_end - x
        acc_probs[:, y:y_end, x:x_end] += prob[:, :ph, :pw] * attn_map[:, :ph, :pw]
        acc_weights[y:y_end, x:x_end] += attn_map.squeeze(0)[:ph, :pw]

    full_probs = acc_probs / acc_weights.clamp(min=1e-6)
    if classnames[0].lower() in ["background", "bg"]:
        full_probs[0] = full_probs[0] * 0.8
        full_probs = full_probs / full_probs.sum(dim=0, keepdim=True).clamp(min=1e-6)

    max_idx = full_probs.argmax(dim=0).cpu().numpy()
    masks = torch.stack([torch.from_numpy(max_idx == i) for i in range(C)])
    seg_result = draw_segmentation_masks(img_tensor, masks, colors=custom_palette, alpha=1.0)
    TF.to_pil_image(seg_result).save(out_save_path)
    print(f">>> 保存分割结果: {out_save_path}")

    if show_plot:
        fig, ax = plt.subplots(1, 2, figsize=(20, 10))
        ax[0].imshow(rgb_np)
        ax[0].set_title("RGB Proxy")
        ax[0].axis("off")
        ax[1].imshow(seg_result.permute(1, 2, 0).numpy())
        ax[1].set_title("CLIPResQQ + SatUp")
        ax[1].axis("off")
        patches = [mpatches.Patch(color=legend_colors[i], label=classnames[i]) for i in range(C)]
        fig.legend(handles=patches, loc="center right", title="Land Cover Classes")
        plt.subplots_adjust(right=0.88)
        plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description="CLIPResQQ 高光谱推理")
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", type=str, default=default_device)
    parser.add_argument("--hsi_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./res_output")
    parser.add_argument("--window_size", type=int, default=224)
    parser.add_argument("--stride", type=int, default=112)
    parser.add_argument("--show_plot", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"使用设备: {args.device}")

    classnames = [
        "background",
        "bareland,barren",
        "pavement",
        "road",
        "water,pool",
        "tree,vegetation",
        "grass",
        "cropland,field",
        "building,roof,house",
    ]
    custom_palette = [
        (68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142),
        (38, 130, 142), (31, 158, 137), (73, 193, 110),
        (160, 218, 57), (253, 231, 37),
    ]

    model = CLIPResQQ("ViT-B-16", classnames, device=args.device, upsampler="satup")
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.hsi_path))[0]
    out_path = os.path.join(args.output_dir, f"{base_name}_pred.png")

    infer_single_hsi(
        hsi_path=args.hsi_path,
        out_save_path=out_path,
        model=model,
        device=args.device,
        window_size=args.window_size,
        stride=args.stride,
        classnames=classnames,
        custom_palette=custom_palette,
        show_plot=args.show_plot,
    )


if __name__ == "__main__":
    main()