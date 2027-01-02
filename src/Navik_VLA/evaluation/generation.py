"""Autoregressive text generation that also samples actions."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.visualization.text_generation import stop_token_ids


# Greedy auto-regressive generation
@torch.no_grad()
def generate(
    model: NavikVLM,
    tokenizer,
    images: torch.Tensor,       # [1, N_img, 3, H, W]
    input_ids: torch.Tensor,    # [1, seq_len]
    attention_mask: torch.Tensor,
    states: torch.Tensor,       # [1, N_state, state_dim]
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
):
    """
    Auto-regressive greedy / top-k / nucleus generation.

    Returns:
        generated_ids : list[int]  - newly generated token ids
        action_preds  : Tensor or None - action predictions (from last step)
    """
    device = input_ids.device
    config = model.config
    generated_ids: list[int] = []
    action_preds = None

    stop_ids = stop_token_ids(tokenizer) if eos_token_id is None else {eos_token_id}

    # Generate one token per iteration.
    for _ in range(max_new_tokens):
        logits, action_hiddens, _, _ = model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            states=states,
        )

        # 1. Scores for the next token.
        next_logits = logits[:, -1, :]  # [1, vocab]

        # 2. Actions from the flow head.
        act_preds = model.sample_actions(action_hiddens) if action_hiddens is not None else None

        # 3. Temperature.
        if temperature != 1.0:
            next_logits = next_logits / temperature

        # 4. Optional top-k filter.
        if top_k > 0:
            top_k_vals, _ = torch.topk(next_logits, top_k)
            threshold = top_k_vals[:, -1].unsqueeze(-1)
            next_logits[next_logits < threshold] = -float("inf")

        # 5. Optional top-p (nucleus) filter.
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove_mask = cumulative_probs > top_p
            # Shift so the first token above threshold is kept
            remove_mask[:, 1:] = remove_mask[:, :-1].clone()
            remove_mask[:, 0] = False
            indices_to_remove = sorted_idx[remove_mask]
            next_logits[:, indices_to_remove] = -float("inf")

        # 6. Pick the token.
        if temperature == 0 or (top_k == 0 and top_p >= 1.0):
            next_token = next_logits.argmax(dim=-1, keepdim=True)  # [1, 1]
        else:
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)   # [1, 1]

        token_id = next_token.item()
        generated_ids.append(token_id)

        # 7. Stop at end of sequence.
        if token_id in stop_ids:
            break

        # 8. Append and continue.
        input_ids = torch.cat([input_ids, next_token], dim=1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones(1, 1, dtype=torch.long, device=device)],
            dim=1,
        )

    # If the token budget ran out right after <halo_action>, one more pass reads its state.
    if generated_ids and generated_ids[-1] == config.action_token_id:
        _, action_hiddens, _, _ = model(images=images, input_ids=input_ids, attention_mask=attention_mask, states=states)
        act_preds = model.sample_actions(action_hiddens)

    # Keep last action predictions
    if act_preds is not None:
        action_preds = act_preds

    return generated_ids, action_preds
