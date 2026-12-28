"""Top-k Mixture-of-Experts router with fp32 logits, z-loss, and load-balancing loss."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor, nn


class MoeRouter(nn.Module):
    """Routes each token to its top-k experts using fp32 logits for loop stability."""

    def __init__(
        self,
        model_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        capacity_factor: float = 1.25,
    ) -> None:
        super().__init__()
        if num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {num_experts}")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k ({top_k}) must be in [1, num_experts={num_experts}]")
        if capacity_factor <= 0.0:
            raise ValueError(f"capacity_factor must be > 0, got {capacity_factor}")
        self.model_dim = int(model_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.capacity_factor = float(capacity_factor)
        self.gate = nn.Linear(self.model_dim, self.num_experts, bias=False)

    def forward(self, tokens: Tensor) -> dict[str, Tensor]:
        """Compute top-k routing weights, expert indices, z-loss, and balance loss."""
        # Step 1: compute router logits in fp32 (bypassing autocast) to prevent bf16 drift.
        with torch.amp.autocast(tokens.device.type, enabled=False):
            logits = functional.linear(tokens.float(), self.gate.weight.float())  # (B, T, E)
            # Step 2: compute router z-loss (mean squared logsumexp).
            log_z = torch.logsumexp(logits, dim=-1)  # (B, T)
            z_loss = (log_z * log_z).mean()  # ()
            # Step 3: softmax probabilities and top-k selection.
            probs = logits.softmax(dim=-1)  # (B, T, E)
            top_vals, expert_index = torch.topk(probs, self.top_k, dim=-1)  # (B, T, K)
            weights = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # (B, T, K)
            # Step 4: Switch-style load-balancing loss across experts.
            mean_prob = probs.mean(dim=(0, 1))  # (E,)
            one_hot = functional.one_hot(expert_index, num_classes=self.num_experts).float()  # (B, T, K, E)
            load_frac = one_hot.mean(dim=(0, 1, 2))  # (E,)
            balance_loss = float(self.num_experts) * (mean_prob * load_frac).sum()  # ()
        return {
            "weights": weights.to(dtype=tokens.dtype),
            "expert_index": expert_index,
            "z_loss": z_loss,
            "balance_loss": balance_loss,
        }
