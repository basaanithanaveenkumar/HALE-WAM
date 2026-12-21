"""A tokens-only model trains one step and decodes a valid action chunk (tiny model, CPU)."""

import numpy as np
import torch

from Halo_VLA.data.action_tokens import ActionTokenizer, ActionTokenVocab
from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.evaluation.action_token_decoder import ActionTokenDecoder
from Halo_VLA.nn.models.halo_vla import HaloVLM
from Halo_VLA.training.training_step import HaloVLATrainingStep

TINY = dict(
    emb_dim=64,
    vit_num_layers=1,
    vit_num_heads=2,
    vit_mlp_dim=64,
    dec_num_layers=1,
    dec_num_heads=2,
    dec_mlp_dim=64,
    use_moe=False,
    img_size=32,
    patch_size=16,
    enable_visual_dit=False,
    action_dim=2,
    state_dim=2,
    action_chunk_size=2,
    gradient_checkpointing=False,
)


def test_tokens_only_step_uses_the_language_loss_and_decodes_actions():
    torch.manual_seed(0)
    config = HaloVLMConfig(**TINY, action_decoding="tokens", action_token_bins=8)
    model = HaloVLM(config)
    vocab = ActionTokenVocab(8)
    # prompt: <image> <state> word <halo_action> then 2 steps x 2 values of action tokens
    prompt = [config.image_token_id, config.state_token_id, 7, config.action_token_id]
    gt = [vocab.first_id + k for k in (1, 6, 2, 5)]
    ids = torch.tensor([prompt + gt])
    labels = ids.clone()
    labels[0, : len(prompt)] = -100
    batch = {
        "images": torch.randn(1, 1, 3, 32, 32),
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "actions": torch.zeros(1, 2, 2),
        "action_mask": torch.ones(1, 2, dtype=torch.long),
        "states": torch.zeros(1, 1, 2),
        "image_mask": torch.ones(1, 1, dtype=torch.long),
    }
    step = HaloVLATrainingStep(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        out = step(batch)
        assert float(out.act) == 0.0  # the flow head is not trained with tokens only
        optimizer.zero_grad()
        out.total.backward()
        optimizer.step()
        losses.append(float(out.lang))
    assert losses[-1] < 0.2 * losses[0]

    model.eval()
    p = torch.tensor([prompt])
    bins = ActionTokenDecoder(model, vocab).decode(
        batch["images"],
        p,
        torch.ones_like(p),
        batch["states"],
        count=4,
        image_mask=batch["image_mask"],
    )
    assert bins.tolist() == [1, 6, 2, 5]  # it memorised the chunk
    actions = ActionTokenizer(np.zeros(2), np.ones(2), bins=8).decode(bins.view(2, 2).numpy())
    assert actions.shape == (2, 2) and np.all((actions > 0) & (actions < 1))
