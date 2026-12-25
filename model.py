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
        use_resclip: bool = True,
        resclip_alpha: float = 0.5,
        resclip_layer: int = -2,
        # ===== AMP 参数 =====
        use_amp: bool = True,
        amp_num_prototypes: int = 64,
        amp_global_prop: bool = True,
        amp_local_prop: bool = True,
        amp_prop_strength: float = 0.2,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.model_name = name
        self.only_clear = only_clear
        self.use_resclip = use_resclip
        self.resclip_alpha = resclip_alpha
        self.resclip_layer = resclip_layer

        self.use_amp = use_amp
        self.amp_num_prototypes = amp_num_prototypes
        self.amp_global_prop = amp_global_prop
        self.amp_local_prop = amp_local_prop
        self.amp_prop_strength = amp_prop_strength

        pretrained_tag = "openai" if "laion" not in name else "laion2b_s34b_b88k"
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=name, pretrained=pretrained_tag, device=str(self.device), jit=jit
        )
        self.clip_model = model.to(self.device)
        self.preprocess = preprocess
        self.visual = self.clip_model.visual

        self.feat_dim = self.visual.conv1.out_channels
        self.embed_dim = (
            model.text_projection.shape[1]
            if hasattr(model, "text_projection")
            else self.feat_dim
        )
        self.up = None

        if upsampler == "anyup":
            self.up = torch.hub.load("wimmerth/anyup", "anyup", verbose=False).to(self.device).eval()
        elif upsampler == "satup":
            self.up = SatUp(dim=128, v_dim=768).to(self.device)
            ckpt_path = os.path.join(ROOT, "satup.pth") if not os.path.exists("satup.pth") else "satup.pth"
            ckpt = torch.load(ckpt_path, map_location=self.device)
            self.up.load_state_dict(ckpt, strict=True)
            self.up.eval()
        elif upsampler == "gsu":
            self.up = GaussianUpsamplerWrapper()

        self.v_proj = nn.Conv2d(self.feat_dim, self.embed_dim, 1).to(self.device)
        if hasattr(self.visual, "proj") and self.visual.proj is not None:
            with torch.no_grad():
                self.v_proj.weight.data.copy_(
                    self.visual.proj.data.T.unsqueeze(-1).unsqueeze(-1)
                )
                if self.v_proj.bias is not None:
                    nn.init.constant_(self.v_proj.bias, 0)

        self.classnames = classnames if classnames is not None else ["object"]
        self.templates = templates if templates is not None else ["a photo of a {}."]
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)

        self._init_zeroshot_classifier()

    def extract_patch_features(self, images: torch.Tensor):
        images = images.to(self.device)
        return self._extract_clearclip_features(images)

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

    def _extract_clearclip_features(self, img: torch.Tensor):
        B, C, H, W = img.shape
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

        cls_token_out = x_feat[:, :1, :]
        patch_tokens_out = x_feat[:, 1:, :]
        debiased_patches = patch_tokens_out - cls_token_out

        features = debiased_patches.permute(0, 2, 1).reshape(B, self.feat_dim, grid_h, grid_w)
        return features

    def _stem(self, x: torch.Tensor, hr_guide: Optional[torch.Tensor] = None):
        B, C, H, W = x.shape
        if isinstance(self.up, SatUp):
            lr_features = self._extract_clearclip_features(x)
            return self.up(x, lr_features, output_size=(H, W))
        lr_features = self._extract_clearclip_features(x)
        if self.up is not None:
            return self.up(x, lr_features)
        return F.interpolate(lr_features, size=(H, W), mode='bilinear', align_corners=False)

    # ===================== AMP: Associate =====================
    @torch.no_grad()
    def _amp_associate(self, spectral_flat: torch.Tensor):
        """
        Associate: 类别无关的光谱原型构建 + 像素-原型隶属矩阵 U + 原型图 A。
        spectral_flat: [N_pix, B_spectral]
        """
        N = spectral_flat.shape[0]
        M = min(self.amp_num_prototypes, N)
        spectral_norm = F.normalize(spectral_flat.float(), dim=-1)

        # 随机初始化 + 3 轮 k-means（无训练，纯聚类）
        idx = torch.randperm(N, device=spectral_flat.device)[:M]
        prototypes = spectral_norm[idx].clone()
        for _ in range(3):
            sim = spectral_norm @ prototypes.T
            assign = sim.argmax(dim=-1)
            for m in range(M):
                mask = assign == m
                if mask.any():
                    prototypes[m] = F.normalize(spectral_norm[mask].mean(dim=0), dim=0)

        # U: 每个像素只保留 top-1 原型（one-hot）
        sim = spectral_norm @ prototypes.T
        U = torch.zeros_like(sim)
        U[torch.arange(N), sim.argmax(dim=-1)] = 1.0

        # A: 原型-原型余弦相似度图（归一化）
        proto_sim = prototypes @ prototypes.T
        A = F.relu(proto_sim)
        A = A / (A.sum(dim=-1, keepdim=True) + 1e-8)
        return U, A

    # ===================== AMP: Propagate =====================
    def _amp_propagate(self, logits: torch.Tensor, U: torch.Tensor, A: torch.Tensor):
        """
        Propagate: 全局原型传播 + 局部簇内平滑。
        logits: [N_pix, C]
        """
        if not (self.amp_global_prop or self.amp_local_prop):
            return logits

        probs = F.softmax(logits, dim=-1)
        N_pix = probs.shape[0]
        if U.shape[0] != N_pix:
            return logits

        strength = self.amp_prop_strength
        refined = probs.clone()
        cluster_size = U.sum(dim=0, keepdim=True).T  # [M, 1]

        if self.amp_global_prop:
            proto_probs = (U.T @ probs) / (cluster_size + 1e-8)        # [M, C] 簇内均值
            proto_probs_smooth = A @ proto_probs                        # [M, C] 原型间传播
            global_correction = U @ proto_probs_smooth                  # [N_pix, C] 回传
            refined = (1 - strength) * refined + strength * global_correction

        if self.amp_local_prop:
            cluster_mean = (U.T @ refined) / (cluster_size + 1e-8)      # [M, C]
            local_smooth = U @ cluster_mean                             # [N_pix, C] 簇内均值广播
            refined = (1 - strength * 0.5) * refined + (strength * 0.5) * local_smooth

        refined = refined / (refined.sum(dim=-1, keepdim=True) + 1e-8)
        return torch.log(refined + 1e-8) * self.temperature

    # ===================== 光谱 → 特征图对齐 =====================
    def _align_spectral_to_features(self, hsi_spectral: torch.Tensor, target_n: int):
        """
        将 [N_src, B] 的光谱向量下采样到 [target_n, B]，与特征图 patch 网格对齐。
        这里用自适应池化：把源光谱 reshape 为正方形，池化到特征图边长。
        """
        n_src = hsi_spectral.shape[0]
        if n_src == target_n:
            return hsi_spectral

        side_src = int(round(n_src ** 0.5))
        side_dst = int(round(target_n ** 0.5))
        # 仅当两边都是正方形时才做空间对齐，否则退化为等间隔采样
        if side_src * side_src == n_src and side_dst * side_dst == target_n:
            B_sp = hsi_spectral.shape[1]
            spec_2d = hsi_spectral.reshape(side_src, side_src, B_sp).permute(2, 0, 1).unsqueeze(0)
            spec_2d = F.adaptive_avg_pool2d(spec_2d, (side_dst, side_dst))
            return spec_2d.squeeze(0).permute(1, 2, 0).reshape(target_n, B_sp)
        # 退化路径：均匀采样（保持最小改动，仅用于非正方形输入）
        idx = torch.linspace(0, n_src - 1, target_n).long().to(hsi_spectral.device)
        return hsi_spectral[idx]

    # ===================== 完整 forward（集成 AMP） =====================
    def forward(
        self,
        images: torch.Tensor,
        hr_guide: Optional[torch.Tensor] = None,
        hsi_spectral: Optional[torch.Tensor] = None,
    ):
        images = images.to(self.device)

        features = self._stem(images, hr_guide=hr_guide.to(self.device) if hr_guide is not None else None)
        features = self.v_proj(features)
        features = F.normalize(features, dim=1)
        B, C_embed, H_f, W_f = features.shape

        flat_feat = features.permute(0, 2, 3, 1).reshape(-1, C_embed)
        flat_feat = F.normalize(flat_feat, dim=-1)
        logits_flat = (flat_feat @ F.normalize(self.zeroshot_weights, dim=0)) / self.temperature

        if self.use_amp and hsi_spectral is not None:
            # 关键修复：把光谱从窗口分辨率对齐到特征图 patch 网格
            hsi_spectral = self._align_spectral_to_features(hsi_spectral, flat_feat.shape[0])
            U, A = self._amp_associate(hsi_spectral)
            logits_flat = self._amp_propagate(logits_flat, U, A)

        logits = logits_flat.reshape(B, H_f, W_f, -1).permute(0, 3, 1, 2)
        return logits