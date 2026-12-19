import argparse
import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision import transforms
from torchvision.utils import draw_segmentation_masks

# 核心后处理包
import pydensecrf.densecrf as dcrf
from pydensecrf.utils import (
    unary_from_softmax,
)

from model import CLIPResQQ


IMSIZE = 448   # 与 infer.py 一致；LiFT 训练时 img_4x = 448/4 = 112


def apply_dense_crf(img_np, probs_np):
    """使用 Dense CRF 优化分割结果"""
    C, H, W = probs_np.shape
    d = dcrf.DenseCRF2D(W, H, C)

    unary = unary_from_softmax(probs_np)
    d.setUnaryEnergy(unary)

    d.addPairwiseGaussian(
        sxy=(3, 3),
        compat=3,
        kernel=dcrf.DIAG_KERNEL,
        normalization=dcrf.NORMALIZE_SYMMETRIC,
    )

    d.addPairwiseBilateral(
        sxy=(40, 40),
        srgb=(13, 13, 13),
        rgbim=img_np,
        compat=10,
        kernel=dcrf.DIAG_KERNEL,
        normalization=dcrf.NORMALIZE_SYMMETRIC,
    )

    Q = d.inference(10)
    return np.array(Q).reshape((C, H, W))


# ===== 新增：PCA 可视化工具（从 infer.py 移植） =====
def _to_pca(t):
    """
    输入: [1, C, H, W] 或 [C, H, W] 的特征张量
    输出: (H, W, 3) 的 PCA 前 3 主成分 RGB，归一化到 [0,1]
    """
    t = t[0] if t.dim() == 4 else t
    t = t.detach().float().cpu()
    C, H, W = t.shape
    flat = t.permute(1, 2, 0).reshape(-1, C)          # [H*W, C]
    flat = flat - flat.mean(dim=0, keepdim=True)
    _, _, V = torch.pca_lowrank(flat, q=3, center=False)
    pca = (flat @ V).reshape(H, W, 3).numpy()
    for i in range(3):
        c = pca[:, :, i]
        pca[:, :, i] = (c - c.min()) / (c.max() - c.min() + 1e-8)
    return np.clip(pca, 0, 1)
# ================================================


# python infer.py --filename out/UDD6/DJI_0421.jpg --show_plot
# python infer.py --input_dir ./out/UDD6 --output_dir ./out/UDD6_out --use_crf

@torch.no_grad()
def infer_single_image(
    img_path: str,
    out_save_path: str,
    model,
    device: str,
    classnames: list,
    custom_palette: list,
    imsize: int = IMSIZE,
    use_crf: bool = True,
    show_plot: bool = False,
):
    clip_norm = transforms.Normalize(
        (0.4814, 0.4578, 0.4082), (0.2686, 0.2613, 0.2757)
    )
    legend_colors = [tuple(ch / 255 for ch in rgb) for rgb in custom_palette]
    C = len(classnames)

    with Image.open(img_path, "r").convert("RGB") as raw_image:
        orig_w, orig_h = raw_image.size
        img_np_orig = np.array(raw_image)                                 # 原始分辨率
        img_tensor_orig = TF.to_tensor(raw_image).multiply(255).to(torch.uint8)

        # 1) 整图 → 448（CLIP 归一化）
        input_clip = transforms.Compose([
            transforms.Resize((imsize, imsize)),
            transforms.ToTensor(),
            clip_norm,
        ])(raw_image).unsqueeze(0).to(device)

        print(f">>> {os.path.basename(img_path)}: {orig_w}x{orig_h} → {imsize}x{imsize}")

        # 2) 取 LiFT 递归上采样后的特征（PCA 用）
        lift_feat = model._stem(input_clip)                 # [1, feat_dim, 448, 448]
        lift_pca = _to_pca(lift_feat)                       # (448, 448, 3) in [0,1]

        pca_save_path = os.path.splitext(out_save_path)[0] + "_lift_pca.png"
        plt.imsave(pca_save_path, lift_pca)
        print(f">>> 保存 LiFT PCA 特征: {pca_save_path}")

        # 3) 前向：v_proj → 分类
        output = model(input_clip)                          # [1, C, 448, 448]
        probs = F.softmax(output, dim=1).squeeze(0)         # [C, 448, 448]

        # 4) 拉回原图尺寸
        probs_full = F.interpolate(
            probs.unsqueeze(0),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)                                        # [C, orig_h, orig_w]
        probs_np = probs_full.cpu().numpy()

        # 5) 后处理（CRF）
        if use_crf:
            print(f">>> {os.path.basename(img_path)} 执行 Dense CRF 优化...")
            probs_np = apply_dense_crf(img_np_orig, probs_np)

        # 6) argmax → 上色 → 保存
        max_idx = probs_np.argmax(axis=0)
        masks = torch.stack([torch.from_numpy(max_idx == i) for i in range(C)])

        seg_result = draw_segmentation_masks(
            img_tensor_orig, masks, colors=custom_palette, alpha=1.0
        )
        seg_result_pil = TF.to_pil_image(seg_result)
        seg_result_pil.save(out_save_path)
        print(f">>> 保存分割结果: {out_save_path}")

        # 7) 可视化：原图 / LiFT PCA / 分割结果
        if show_plot:
            fig, axes = plt.subplots(1, 3, figsize=(30, 10))
            axes[0].imshow(raw_image)
            axes[0].set_title("Original Image")
            axes[0].axis("off")

            axes[1].imshow(lift_pca)
            axes[1].set_title(f"LiFT PCA Feature ({imsize}x{imsize})")
            axes[1].axis("off")

            axes[2].imshow(seg_result.permute(1, 2, 0).numpy())
            axes[2].set_title("ResQQ + LiFT Segmentation")
            axes[2].axis("off")

            patches = [
                mpatches.Patch(color=legend_colors[i], label=classnames[i])
                for i in range(C)
            ]
            fig.legend(handles=patches, loc="center right", title="Land Cover Classes")
            plt.subplots_adjust(right=0.88)
            plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description="CLIPResQQ 遥感影像批量分割推理 (LiFT, 无滑动窗口)")
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", type=str, default=default_device)
    # 单文件模式
    parser.add_argument("--filename", type=str, default=None, help="单张图片路径")
    # 批量文件夹模式
    parser.add_argument("--input_dir", type=str, default=None, help="输入图片文件夹")
    parser.add_argument("--output_dir", type=str, default="./res_output", help="输出结果文件夹")
    # 可选开关
    parser.add_argument("--use_crf", action="store_true", help="启用Dense CRF后处理")
    parser.add_argument("--show_plot", action="store_true", help="每张图推理后弹出可视化窗口")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"使用设备: {args.device}")

    classnames = [
        "background",
        "bareland,barren",
        "pavement",
        "road",
        "water,river",
        "tree,forest",
        "grass",
        "cropland,field",
        "building,roof,house",
    ]
    custom_palette = [
        (68, 1, 84),
        (72, 40, 120),
        (62, 74, 137),
        (49, 104, 142),
        (38, 130, 142),
        (31, 158, 137),
        (73, 193, 110),
        (160, 218, 57),
        (253, 231, 37),
    ]

    # ===== LiFT 配置（写死，参考 infer.py 逻辑） =====
    LIFT_WEIGHT            = "lift_runs/clip_b16/lift_30.pth"
    LIFT_USE_ATTENDER      = True
    LIFT_NUM_CONNECTED     = 5
    LIFT_ATTENDER_CONV_RES = True
    LIFT_ATTENDER_LOW_MEM  = False
    # =================================================

    # 加载模型并固定eval
    print(f"[Model] upsampler=lift, weight={LIFT_WEIGHT}, "
          f"attender={LIFT_USE_ATTENDER}, num_connected={LIFT_NUM_CONNECTED}")
    model = CLIPResQQ(
        "ViT-B-16",
        classnames,
        device=args.device,
        upsampler="lift",
        lift_weight=LIFT_WEIGHT,
        lift_use_attender=LIFT_USE_ATTENDER,
        lift_num_connected=LIFT_NUM_CONNECTED,
        lift_attender_conv_res=LIFT_ATTENDER_CONV_RES,
        lift_attender_low_mem=LIFT_ATTENDER_LOW_MEM,
    )
    model.eval()

    # 创建输出文件夹
    os.makedirs(args.output_dir, exist_ok=True)

    # 分支1：单文件推理
    if args.filename is not None and os.path.exists(args.filename):
        base_name = os.path.splitext(os.path.basename(args.filename))[0]
        out_path = os.path.join(args.output_dir, f"{base_name}_ours.png")
        infer_single_image(
            img_path=args.filename,
            out_save_path=out_path,
            model=model,
            device=args.device,
            classnames=classnames,
            custom_palette=custom_palette,
            use_crf=args.use_crf,
            show_plot=args.show_plot,
        )

    # 分支2：批量文件夹推理
    elif args.input_dir is not None and os.path.isdir(args.input_dir):
        img_exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG", "*.tif")
        img_paths = []
        for ext in img_exts:
            img_paths.extend(glob.glob(os.path.join(args.input_dir, ext)))
        img_paths = sorted(list(set(img_paths)))

        if len(img_paths) == 0:
            print(f"警告：输入文件夹 {args.input_dir} 未找到任何图片！")
            return

        print(f"共检测到 {len(img_paths)} 张待推理图片")
        for img_path in img_paths:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(args.output_dir, f"{base_name}_ours.png")
            infer_single_image(
                img_path=img_path,
                out_save_path=out_path,
                model=model,
                device=args.device,
                classnames=classnames,
                custom_palette=custom_palette,
                use_crf=args.use_crf,
                show_plot=args.show_plot,
            )
        print("===== 全部批量推理完成 =====")

    else:
        print("参数错误！请指定 --filename 单图 或 --input_dir 批量文件夹")
        print("示例1(单图): python infer.py --filename test.jpg --show_plot")
        print("示例2(批量): python infer.py --input_dir ./dataset --output_dir ./result --use_crf")


if __name__ == "__main__":
    main()