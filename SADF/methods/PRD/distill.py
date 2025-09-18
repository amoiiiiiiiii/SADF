import torch
import torch.nn.functional as F


class DistillationLosses:
    """
    Compute L_STD and L_BAD exactly as defined in PRD paper.
    """

    # ------------------------------------------------------------------
    #  L_STD  –  Semantic Topology Distillation
    # ------------------------------------------------------------------
    def _build_prototypes(self, h: torch.Tensor, y: torch.Tensor, num_classes: int) -> torch.Tensor:
        """
        Compute class prototypes p_c = 1/|S_c| * Σ_{i∈S_c} h_i   (eq.5)
        If class c is absent in this batch, p_c = 0.

        Args:
            h: (B, D)  –  feature matrix  (h^s or h^t)
            y: (B,)    –  ground-truth labels
            num_classes: C

        Returns:
            p: (C, D)  –  prototype matrix  (P^s or P^t)
        """
        prototypes = []
        for c in range(num_classes):
            mask = (y == c)
            if mask.any():
                prototypes.append(h[mask].mean(dim=0))
            else:
                prototypes.append(torch.zeros_like(h[0]))
        return torch.stack(prototypes)                       # (C, D)

    def prototype_distill_loss(self,
                               h_s: torch.Tensor,
                               h_t: torch.Tensor,
                               y: torch.Tensor,
                               num_classes: int) -> torch.Tensor:
        """
        L_STD in paper (eq.7):
            L_STD = 1/(B·C) * Σ_{i=1}^B Σ_{c=1}^C (sim^s_{i,c} - sim^t_{i,c})^2
        where
            sim_{i,c} = cosine(h_i, p_c)                     (eq.6)

        Args:
            h_s, h_t: (B, D)  –  student / teacher features
            y: (B,)           –  labels
            num_classes: C

        Returns:
            scalar  –  L_STD
        """
        B, C = h_s.size(0), num_classes

        p_s = self._build_prototypes(h_s, y, num_classes)    # (C, D)
        p_t = self._build_prototypes(h_t, y, num_classes)

        # cosine similarity  (B, C)
        sim_s = F.cosine_similarity(h_s.unsqueeze(1), p_s.unsqueeze(0), dim=2)
        sim_t = F.cosine_similarity(h_t.unsqueeze(1), p_t.unsqueeze(0), dim=2)

        return F.mse_loss(sim_s, sim_t)                      # already averaged over B×C

    # ------------------------------------------------------------------
    #  L_BAD  –  Boundary-Aware Distillation
    # ------------------------------------------------------------------
    def response_disentangled_loss(self,
                                   logits_s: torch.Tensor,
                                   logits_t: torch.Tensor,
                                   labels: torch.Tensor) -> torch.Tensor:
        """
        L_BAD = L_TCR + L_NTCR                            (eq.10)

        TCR  –  True-Class Response    (eq.8)
        NTCR –  Non-True-Class Response (eq.9)

        Args:
            logits_s, logits_t: (B, C)  –  student / teacher logits
            labels: (B,)                –  ground-truth

        Returns:
            scalar  –  L_BAD
        """
        probs_s = F.softmax(logits_s, dim=1)                 # d^s
        probs_t = F.softmax(logits_t, dim=1)                 # d^t

        eye = F.one_hot(labels, num_classes=probs_s.size(1)).float()

        # TCR
        tcr_s = (probs_s * eye).sum(dim=1)                   # (B,)
        tcr_t = (probs_t * eye).sum(dim=1)
        loss_tcr = F.mse_loss(tcr_s, tcr_t)                  # (eq.8)

        # NTCR
        ntcr_s = probs_s * (1 - eye)                         # (B, C)
        ntcr_t = probs_t * (1 - eye)
        loss_ntcr = F.mse_loss(ntcr_s, ntcr_t)               # (eq.9)

        return loss_tcr + loss_ntcr                          # (eq.10)

    # ------------------------------------------------------------------
    #  Total distillation loss  (eq.11)
    # ------------------------------------------------------------------
    def __call__(self,
                 h_s: torch.Tensor,
                 h_t: torch.Tensor,
                 logits_s: torch.Tensor,
                 logits_t: torch.Tensor,
                 y: torch.Tensor,
                 num_classes: int,
                 alpha: float = 0.8,
                 beta: float = 0.8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return:
            total_loss = α·L_STD + β·L_BAD,
            L_STD,
            L_BAD
        """
        loss_std = self.prototype_distill_loss(h_s, h_t, y, num_classes)
        loss_bad = self.response_disentangled_loss(logits_s, logits_t, y)

        total = alpha * loss_std + beta * loss_bad
        return total, loss_std, loss_bad