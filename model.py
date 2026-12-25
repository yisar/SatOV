import os
from typing import Union, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import open_clip
from dino_splat_ov.gsup import GaussianUpsamplerWrapper
from satup.model import SatUp

ROOT = os.path.dirname(os.path.abspath(__file__))


class CLIPResQQ(nn.Module):
    def __init__(
        self,
        name: str,
        classnames: List[str] = None,
        templates: List[str] = None,
        device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu",
        jit: bool = False,
        only_clear: bool = False,
        upsampler: str = "gfup",
        # ResCLIP 相关参数
        use_resclip: bool = True,
        resclip_alpha: float = 0.5,
        resclip_layer: int = -2,
        # ===== AMP / 光谱描述子参数（保留接口兼容） =====
        use_amp: bool = False,
        amp_lambda_att: float = 0.3,
        amp_descriptor_dim: int = 24,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.model_name = name
        self.only_clear = only_clear
        self.use_resclip = use_resclip
        self.resclip_alpha = resclip_alpha
        self.resclip_layer = resclip_layer

        self.use_amp = use_amp
        self.amp_lambda_att = amp_lambda_att
        self.amp_descriptor_dim = amp_descriptor_dim

        # 1. 加载 OpenCLIP 模型
        pretrained_tag = "openai" if "laion" not in name else "laion2b_s34b_b88k"
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=name, pretrained=pretrained_tag, device=str(self.device), jit=jit
        )
        self.clip_model = model.to(self.device)
        self.preprocess = preprocess
        self.visual = self.clip_model.visual

        # 2. 维度定义
        self.feat_dim = self.visual.conv1.out_channels
        self.embed_dim = (
            model.text_projection.shape[1]
            if hasattr(model, "text_projection")
            else self.feat_dim
        )
        self.up = None

        # 3. 上采样器初始化
        if upsampler == "anyup":
            self.up = (
                torch.hub.load("wimmerth/anyup", "anyup", verbose=False)
                .to(self.device)
                .eval()
            )
        elif upsampler == "satup":
            self.up = SatUp(dim=128, v_dim=768).to(self.device)
            ckpt_path = os.path.join(ROOT, "satup.pth") if not os.path.exists("satup.pth") else "satup.pth"
            ckpt = torch.load(ckpt_path, map_location=self.device)
            self.up.load_state_dict(ckpt, strict=True)
            self.up.eval()
        elif upsampler == "gsu":
            self.up = GaussianUpsamplerWrapper()

        # 4. 视觉投影层
        self.v_proj = nn.Conv2d(self.feat_dim, self.embed_dim, 1).to(self.device)
        if hasattr(self.visual, "proj") and self.visual.proj is not None:
            with torch.no_grad():
                self.v_proj.weight.data.copy_(
                    self.visual.proj.data.T.unsqueeze(-1).unsqueeze(-1)
                )
                if self.v_proj.bias is not None:
                    nn.init.constant_(self.v_proj.bias, 0)

        # 5. 文本分支
        self.classnames = classnames if classnames is not None else ["object"]
        self.templates = templates if templates is not None else ["a photo of a {}."]
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)

        # 6. 初始化零样本分类器
        self._init_zeroshot_classifier()

    def extract_patch_features(self, images: torch.Tensor, hsi_descriptors: Optional[torch.Tensor] = None):
        images = images.to(self.device)
        lr_features = self._extract_clearclip_features(images)
        return lr_features

    @torch.no_grad()
    def _init_zeroshot_classifier(self):
        final_text_embeds = []
        for class_group in self.classnames:
            synonyms = [s.strip() for s in class_group.split(",")]
            group_embeds = []
            for cls_name in synonyms:
                texts = [t.format(cls_name) for t in self.templates]
                tokens = open_clip.tokenize(texts).to(self.device)
                class_embed = self.clip_model.encode_text(tokens)
                class_embed = F.normalize(class_embed, dim=-1)
                group_embeds.append(class_embed.mean(dim=0))
            combined_embed = torch.stack(group_embeds, dim=0).mean(dim=0)
            combined_embed = F.normalize(combined_embed, dim=-1)
            final_text_embeds.append(combined_embed)
        weights = torch.stack(final_text_embeds, dim=1).to(self.device)
        self.zeroshot_weights = nn.Parameter(weights)

    @staticmethod
    def _extract_spectral_descriptors(hsi: np.ndarray, descriptor_dim: int = 24) -> np.ndarray:
        if hsi.ndim == 3:
            hsi = hsi.reshape(-1, hsi.shape[-1])
        N, B = hsi.shape
        hsi = hsi.astype(np.float64)
        half_dim = max(1, descriptor_dim // 2)

        # 视图 1：L2 归一化光谱上的 PCA
        hsi_l2 = hsi / (np.linalg.norm(hsi, axis=1, keepdims=True) + 1e-8)
        X1 = hsi_l2 - hsi_l2.mean(axis=0)
        if N > 5000:
            from sklearn.utils.extmath import randomized_svd
            U1, S1, _ = randomized_svd(X1, n_components=half_dim, n_iter=3, random_state=42)
        else:
            U1, S1, _ = np.linalg.svd(X1, full_matrices=False)
            U1 = U1[:, :half_dim]
        view1 = U1 * S1[:half_dim]

        # 视图 2：波段标准化光谱上的 PCA + shrinkage whitening
        band_std = hsi.std(axis=0, keepdims=True) + 1e-8
        hsi_std = (hsi - hsi.mean(axis=0, keepdims=True)) / band_std
        X2 = hsi_std - hsi_std.mean(axis=0)
        if N > 5000:
            from sklearn.utils.extmath import randomized_svd
            U2, S2, _ = randomized_svd(X2, n_components=half_dim, n_iter=3, random_state=42)
        else:
            U2, S2, _ = np.linalg.svd(X2, full_matrices=False)
            U2 = U2[:, :half_dim]
        lam = 1e-2 * S2[:half_dim].mean()
        view2 = U2 * (S2[:half_dim] / (S2[:half_dim] + lam))

        desc = np.concatenate([view1, view2], axis=1)
        desc = desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8)
        return desc.astype(np.float32)

    # ===================== 特征提取（不修改注意力，不做平滑） =====================
    def _extract_clearclip_features(self, img: torch.Tensor):
        B, C, H, W = img.shape

        # 1. conv1 + 位置编码插值
        x = self.visual.conv1(img)
        grid_h, grid_w = x.shape[2], x.shape[3]
        x_tokens = x.flatten(2).permute(0, 2, 1)

        cls_token = self.visual.class_embedding.to(x_tokens.dtype)
        pos_embed = self.visual.positional_embedding.to(x_tokens.dtype)
        cls_pos = pos_embed[:1, :]
        patch_pos = pos_embed[1:, :]
        old_grid = int(patch_pos.shape[0] ** 0.5)
        if old_grid != grid_h or old_grid != grid_w:
            patch_pos = patch_pos.reshape(1, old_grid, old_grid, -1).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(patch_pos, size=(grid_h, grid_w), mode="bicubic", align_corners=False)
            patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(grid_h * grid_w, -1)
            new_pos_embed = torch.cat([cls_pos, patch_pos], dim=0)
        else:
            new_pos_embed = pos_embed

        x_tokens = torch.cat([cls_token.expand(B, 1, -1), x_tokens], dim=1)
        x_tokens = x_tokens + new_pos_embed
        x_tokens = self.visual.ln_pre(x_tokens)

        # 2. Transformer 层（ResCLIP 中间层提取，完全不动）
        blocks = self.visual.transformer.resblocks
        num_layers = len(blocks)
        intermediate_attn = None

        for i in range(num_layers - 1):
            if self.use_resclip and i == num_layers + self.resclip_layer:
                block = blocks[i]
                x_norm_mid = block.ln_1(x_tokens)
                attn_mid = block.attn
                qkv_mid = F.linear(x_norm_mid, attn_mid.in_proj_weight, attn_mid.in_proj_bias)
                q_mid, k_mid, _ = qkv_mid.chunk(3, dim=-1)
                B_mid, N_mid, D_mid = q_mid.shape
                num_heads_mid = attn_mid.num_heads
                head_dim_mid = D_mid // num_heads_mid
                q_mid = q_mid.view(B_mid, N_mid, num_heads_mid, head_dim_mid).transpose(1, 2)
                k_mid = k_mid.view(B_mid, N_mid, num_heads_mid, head_dim_mid).transpose(1, 2)
                mid_attn_matrix = (q_mid @ k_mid.transpose(-2, -1)) * (head_dim_mid ** -0.5)
                intermediate_attn = mid_attn_matrix.softmax(dim=-1)
                x_tokens = block(x_tokens)
            else:
                x_tokens = blocks[i](x_tokens)

        # 3. 最后一层 Q-Q 注意力 + ResCLIP 融合（完全不动）
        last_block = blocks[-1]
        x_norm = last_block.ln_1(x_tokens)
        attn = last_block.attn

        qkv = F.linear(x_norm, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        B, N, D = q.shape
        num_heads = attn.num_heads
        head_dim = D // num_heads
        q = q.view(B, N, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, N, num_heads, head_dim).transpose(1, 2)

        attn_matrix = (q @ q.transpose(-2, -1)) * (head_dim ** -0.5)
        attn_matrix_qq = attn_matrix.softmax(dim=-1)

        if self.use_resclip and intermediate_attn is not None:
            if intermediate_attn.shape[1] != num_heads:
                intermediate_attn = intermediate_attn.mean(dim=1, keepdim=True)
                intermediate_attn = intermediate_attn.expand(-1, num_heads, -1, -1)
            intermediate_attn = intermediate_attn.to(device=attn_matrix_qq.device, dtype=attn_matrix_qq.dtype)
            attn_matrix_fused = (1 - self.resclip_alpha) * attn_matrix_qq + self.resclip_alpha * intermediate_attn
            attn_matrix_fused = attn_matrix_fused / (attn_matrix_fused.sum(dim=-1, keepdim=True) + 1e-8)
            base_attn = attn_matrix_fused
        else:
            base_attn = attn_matrix_qq

        attn_out = (base_attn @ v).transpose(1, 2).reshape(B, N, -1)
        x_feat = F.linear(attn_out, attn.out_proj.weight, attn.out_proj.bias)
        x_feat = self.visual.ln_post(x_feat)

        # 4. De-biasing
        cls_token_out = x_feat[:, :1, :]
        patch_tokens_out = x_feat[:, 1:, :]
        debiased_patches = patch_tokens_out - cls_token_out

        # 5. 还原为 2D 特征图
        features = debiased_patches.permute(0, 2, 1).reshape(B, self.feat_dim, grid_h, grid_w)
        return features

    def _stem(
        self,
        x: torch.Tensor,
        hr_guide: Optional[torch.Tensor] = None,
        hsi_descriptors: Optional[torch.Tensor] = None,
    ):
        B, C, H, W = x.shape

        if isinstance(self.up, SatUp):
            lr_img = x
            lr_features = self._extract_clearclip_features(lr_img)
            up_features = self.up(lr_img, lr_features, output_size=(H, W))
            return up_features

        lr_features = self._extract_clearclip_features(x)
        guide = x
        if self.up is not None:
            up_features = self.up(guide, lr_features)
        else:
            up_features = F.interpolate(lr_features, size=(H, W), mode='bilinear', align_corners=False)
        return up_features

    def forward(
        self,
        images: torch.Tensor,
        hr_guide: Optional[torch.Tensor] = None,
        hsi_descriptors: Optional[torch.Tensor] = None,
    ):
        features = self._stem(
            images.to(self.device),
            hr_guide=hr_guide.to(self.device) if hr_guide is not None else None,
            hsi_descriptors=hsi_descriptors.to(self.device) if hsi_descriptors is not None else None,
        )
        features = self.v_proj(features)
        features = F.normalize(features, dim=1)
        B, C, H_f, W_f = features.shape
        flat_features = features.permute(0, 2, 3, 1).reshape(-1, C)
        logits = (flat_features @ self.zeroshot_weights) / self.temperature
        return logits.reshape(B, H_f, W_f, -1).permute(0, 3, 1, 2)