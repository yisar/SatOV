import argparse
import os
from pathlib import Path

import numpy as np
import scipy.io as sio

# MSUANet 官方数据集空间尺寸及波段数
# 注意：这里的尺寸用于验证/恢复，不根据文件名猜测数组排列。
DATASET_SPECS = {
    "DC": (1280, 307, 191),
    "IP": (145, 145, 200),
    "HU": (349, 1905, 144),
    "BE": (1723, 476, 244),
    "PU": (610, 340, 103),
}


def load_mat(path):
    """读取普通 MAT 或 MATLAB v7.3 MAT。"""
    try:
        mat = sio.loadmat(path)
        return {k: v for k, v in mat.items() if not k.startswith("__")}
    except NotImplementedError:
        import h5py
        result = {}
        with h5py.File(path, "r") as f:
            for k in f.keys():
                if not k.startswith("#"):
                    result[k] = np.asarray(f[k])
        return result


def to_hwb(arr, H, W, B, variable_name):
    """
    将 HSI 数组转换为 [H,W,B]。
    对 MSUANet 的二维 Y，严格复现官方：
        Y.reshape(B, W, H).permute(0, 2, 1)
    """
    arr = np.asarray(arr)
    print(f"  原始变量 {variable_name}: shape={arr.shape}, dtype={arr.dtype}")

    if arr.ndim == 2:
        # 官方常见格式 [B, H*W]
        if arr.shape == (B, H * W):
            # 等价于官方 PyTorch: reshape(B, W, H).permute(0, 2, 1)
            hsi = arr.reshape(B, W, H).transpose(2, 1, 0)

        # 兼容转置后的 [H*W, B]
        elif arr.shape == (H * W, B):
            # 先转回官方 [B, H*W] 再按官方顺序恢复
            hsi = arr.T.reshape(B, W, H).transpose(2, 1, 0)

        else:
            raise ValueError(
                f"二维变量尺寸不符合预期：{arr.shape}；"
                f"预期 {(B, H*W)} 或 {(H*W, B)}"
            )

    elif arr.ndim == 3:
        # 常见 HWC
        if arr.shape == (H, W, B):
            hsi = arr

        # BHW
        elif arr.shape == (B, H, W):
            hsi = arr.transpose(1, 2, 0)

        # BWH：对应官方二维 Y reshape 后的排列
        elif arr.shape == (B, W, H):
            hsi = arr.transpose(2, 1, 0)

        # MATLAB v7.3/HDF5 可能呈现的其他排列，仅在尺寸唯一匹配时转换
        elif sorted(arr.shape) == sorted((H, W, B)):
            axes = [arr.shape.index(s) for s in (H, W, B)]
            if len(set(axes)) != 3:
                raise ValueError(
                    f"维度存在歧义，无法安全转换：{arr.shape}"
                )
            hsi = arr.transpose(*axes)
        else:
            raise ValueError(
                f"无法识别三维 HSI 排列：{arr.shape}；"
                f"预期 HWC={(H,W,B)}, BHW={(B,H,W)} 或 BWH={(B,W,H)}"
            )
    else:
        raise ValueError(f"HSI 变量必须为二维或三维，当前 ndim={arr.ndim}")

    hsi = np.asarray(hsi, dtype=np.float32)

    if hsi.shape != (H, W, B):
        raise RuntimeError(
            f"转换后尺寸错误：{hsi.shape}，预期 {(H,W,B)}"
        )
    return hsi


def process_one(input_path, output_path, dataset):
    H, W, B = DATASET_SPECS[dataset]
    mat = load_mat(input_path)

    print(f"\n输入文件: {input_path}")
    print(f"数据集: {dataset}")
    print(f"目标尺寸: H={H}, W={W}, B={B}")
    print("MAT 变量:")
    for key, value in mat.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: {value.shape}, {value.dtype}")

    # MSUANet 的原始高光谱变量为 Y；A 是丰度矩阵，不可当作 HSI。
    if "Y" in mat:
        variable_name = "Y"
    else:
        # 仅在没有 Y 时，寻找尺寸严格匹配的候选变量。
        candidates = []
        for key, value in mat.items():
            arr = np.asarray(value)
            if arr.shape in (
                (B, H * W),
                (H * W, B),
                (H, W, B),
                (B, H, W),
                (B, W, H),
            ):
                candidates.append(key)

        if len(candidates) == 1:
            variable_name = candidates[0]
            print(f"警告：未找到变量 Y，使用唯一尺寸匹配变量 {variable_name}")
        elif len(candidates) == 0:
            raise KeyError(
                "没有找到变量 Y，也没有找到尺寸匹配的 HSI 变量。"
                "请检查 MAT 文件变量列表。"
            )
        else:
            raise KeyError(
                f"未找到变量 Y，且存在多个尺寸匹配候选：{candidates}。"
                "请检查文件后显式指定正确变量，避免误把丰度/标签当成 HSI。"
            )

    hsi = to_hwb(mat[variable_name], H, W, B, variable_name)

    # 数据质量检查，不做归一化，保留原始数值尺度
    finite = np.isfinite(hsi)
    if not finite.all():
        bad = int((~finite).sum())
        raise ValueError(f"HSI 包含 {bad} 个 NaN/Inf，请先检查原始文件。")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    # 保存为 MAT 文件，变量名统一为 hsi，排列为 [H, W, B]
    # 使用压缩保存，保留 float32 数值，不做归一化。
    sio.savemat(
        output_path,
        {
            "hsi": hsi,
            "H": np.array([[H]], dtype=np.int32),
            "W": np.array([[W]], dtype=np.int32),
            "B": np.array([[B]], dtype=np.int32),
            "layout": "HWB",
            "source_variable": variable_name,
        },
        do_compression=True,
    )

    print("\n转换成功")
    print(f"输出文件: {output_path}")
    print("MAT 变量名: hsi")
    print(f"输出 shape: {hsi.shape}  (H, W, B)")
    print(f"dtype: {hsi.dtype}")
    print(f"value range: [{hsi.min():.6g}, {hsi.max():.6g}]")
    print(f"文件大小: {os.path.getsize(output_path) / (1024**2):.2f} MB")

    # 保存元信息，便于后续确认来源与维度
    meta_path = os.path.splitext(output_path)[0] + "_meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"source={os.path.abspath(input_path)}\n")
        f.write(f"dataset={dataset}\n")
        f.write(f"source_variable={variable_name}\n")
        f.write(f"shape_HWB={hsi.shape}\n")
        f.write("dtype=float32\n")
        f.write("normalization=none\n")
        f.write("layout=HWB\n")
    print(f"元信息: {meta_path}")


def main():
    parser = argparse.ArgumentParser(
        description="将 MSUANet 高光谱 MAT 数据转换为标准 [H,W,B] NPY"
    )
    parser.add_argument("--input", required=True, help="输入 .mat 文件路径")
    parser.add_argument("--dataset", required=True, choices=DATASET_SPECS.keys(),
                        help="数据集类型：DC/IP/HU/BE/PU")
    parser.add_argument("--output", default=None, help="输出 .npy 路径")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(args.input)

    output = args.output
    if output is None:
        stem = Path(args.input).stem
        output = str(Path(args.input).with_name(stem + "_HWB.mat"))
    elif Path(output).suffix.lower() != ".mat":
        raise ValueError("输出文件必须使用 .mat 扩展名")

    process_one(args.input, output, args.dataset)


if __name__ == "__main__":
    main()
