import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from ..SubNets.FeatureNets import BERTEncoder

__all__ = ['PRD']


class PRD(nn.Module):
    """
    PRD student/teacher share this architecture.
    Teacher ⇒ trained on complete modalities.
    Student ⇒ trained under LMMT masking + distillation (§3.2).
    """

    def __init__(self, args):
        super().__init__()
        self.num_labels = args.num_labels
        d_t = args.text_feat_dim          # 768
        d_a = args.audio_feat_dim         # e.g. 30
        d_v = args.video_feat_dim         # e.g. 35
        d_uni = args.dst_feature_dims     # unified dim d (§3.1)

        self.text_encoder = BERTEncoder.from_pretrained(
            args.text_backbone, cache_dir=args.cache_path
        )

        self.proj_t = nn.Sequential(
            nn.Linear(d_t, d_uni), nn.ReLU(), nn.Dropout(0.01)
        )
        self.proj_a = nn.Sequential(
            nn.Linear(d_a, d_uni), nn.ReLU(), nn.Dropout(0.0)
        )
        self.proj_v = nn.Sequential(
            nn.Linear(d_v, d_uni), nn.ReLU(), nn.Dropout(0.0)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_uni,
            nhead=4,
            dim_feedforward=d_uni * 4,
            dropout=0.02,
            activation='gelu',
            batch_first=True,
        )
        self.fusion = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.classifier = nn.Sequential(
            nn.Dropout(0.1), nn.ReLU(), nn.Linear(d_uni, self.num_labels)
        )

        self.lmmt_t = nn.Parameter(torch.randn(d_t))
        self.lmmt_a = nn.Parameter(torch.randn(d_a))
        self.lmmt_v = nn.Parameter(torch.randn(d_v))

    def forward(
        self,
        text: torch.Tensor,
        audio: torch.Tensor,
        video: torch.Tensor,
        mask_mode: bool = False,
        drop_prob: float = 0.1,
        intra_ratio: float = 0.1,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            text:   [B, L_t]  (token ids)
            audio:  [B, T, d_a]
            video:  [B, T, d_v]
            mask_mode: 是否启用 LMMT 模拟缺失
            drop_prob:  inter-modality missing 概率 p
            intra_ratio: intra-modality  masking 比例 r
            lengths:    [B] 真实长度，用于 intra-mask
        Returns:
            logits: [B, C]
            fused:  [B, d_uni]  (用于蒸馏的表征 h^s 或 h^t)
        """
        h_t = self.text_encoder(text)                      # [B, L_t, d_t]
        h_a = audio
        h_v = video

        if mask_mode:
            h_t = self._lmtt_mask(h_t, self.lmmt_t, drop_prob, intra_ratio, lengths)
            h_a = self._lmtt_mask(h_a, self.lmmt_a, drop_prob, intra_ratio, lengths)
            h_v = self._lmtt_mask(h_v, self.lmmt_v, drop_prob, intra_ratio, lengths)

        z_t = self.proj_t(h_t).mean(dim=1)                 # [B, d_uni]
        z_a = self.proj_a(h_a).mean(dim=1)
        z_v = self.proj_v(h_v).mean(dim=1)

        z = torch.stack([z_t, z_a, z_v], dim=1)            # [B, 3, d_uni]
        z = self.fusion(z).mean(dim=1)                     # [B, d_uni]

        logits = self.classifier(z)

        return logits, z

    # ---------- LMMT utils ----------
    @staticmethod
    def _lmtt_mask(
        feat: torch.Tensor,
        token: torch.Tensor,
        drop_prob: float,
        intra_ratio: float,
        lengths: Optional[torch.Tensor],
    ) -> torch.Tensor:

        B, T, D = feat.shape
        masked = feat.clone()
        device = feat.device

        # ---- inter-modality missing ----
        for b in range(B):
            if torch.rand(1, device=device) < drop_prob:
                masked[b] = token.unsqueeze(0).expand(T, -1)
                continue

            # ---- intra-modality missing ----
            if lengths is not None:
                len_b = lengths[b].item()
            else:
                len_b = T
            num_mask = max(1, int(len_b * intra_ratio))
            idx = torch.randperm(len_b, device=device)[:num_mask]
            masked[b].index_copy_(0, idx, token.expand(idx.size(0), -1))

        return masked