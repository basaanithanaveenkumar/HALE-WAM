"""Same weights, same inputs: our modules against the released VITA-WAM code.

Skipped unless ``VITA_UPSTREAM`` points at a checkout of github.com/ucd-dare/VITA-WAM
(written against commit 63b1396). It imports that code, so point it only at a copy you trust.
"""

import os
import sys

import pytest
import torch

from Navik_VLA.nn.blocks.vita import (
    ActionEncoder,
    LatentFlow,
    SourceQFormer,
    TemporalActionDecoder,
    VelocityNetwork,
)

UPSTREAM = os.environ.get("VITA_UPSTREAM")
pytestmark = pytest.mark.skipif(not UPSTREAM, reason="set VITA_UPSTREAM to a VITA-WAM checkout")


@pytest.fixture(scope="module", name="upstream")
def fixture_upstream():
    sys.path.insert(0, os.path.join(UPSTREAM, "src"))
    from vita_wam.models.wan22 import action_autoencoder, action_decoder_temporal, action_dit
    from vita_wam.models.wan22 import action_source_token_query_video_kv as source
    from vita_wam.models.wan22.schedulers import scheduler_continuous

    return dict(
        encoder=action_autoencoder,
        decoder=action_decoder_temporal,
        dit=action_dit,
        source=source,
        scheduler=scheduler_continuous,
    )


def test_training_weight_and_sampler_schedule(upstream):
    theirs = upstream["scheduler"].WanContinuousFlowMatchScheduler(shift=1.0)
    ours = LatentFlow()
    sigma = torch.rand(64)
    torch.testing.assert_close(
        ours.training_weight(sigma), theirs.training_weight(sigma * 1000), atol=1e-5, rtol=1e-5
    )
    for steps in (1, 2, 10):
        timesteps, deltas = theirs.build_inference_schedule(steps, "cpu", torch.float32)
        net = torch.nn.Linear(6, 6)
        source = torch.randn(3, 6)
        latent = source
        for timestep, delta in zip(timesteps, deltas):
            latent = theirs.step(net(latent) + timestep / 1000, delta, latent)
        ours_end = ours.rollout(lambda z, t: net(z) + t[:, None] / 1000, source, steps)
        torch.testing.assert_close(ours_end, latent)


def test_action_encoder(upstream):
    ours = ActionEncoder(32, 7, 512)
    theirs = upstream["encoder"].VitaActionEncoder(pred_horizon=32, action_dim=7, latent_dim=512)
    theirs.load_state_dict(
        {k.replace("latent_projection", "latent_proj"): v for k, v in ours.state_dict().items()}
    )
    actions = torch.randn(2, 32, 7)
    torch.testing.assert_close(ours(actions), theirs(actions))


def test_action_decoder(upstream):
    ours = TemporalActionDecoder(32, 7, 512)
    theirs = upstream["decoder"].TemporalUpsampleActionDecoder(
        pred_horizon=32,
        action_dim=7,
        latent_dim=512,
        seed_length=2,
        channels=(256, 256, 192, 128, 64),
        norm_groups=8,
    )
    theirs.load_state_dict(ours.state_dict())
    latent = torch.randn(2, 512)
    torch.testing.assert_close(ours(latent), theirs(latent))
    assert sum(p.numel() for p in ours.parameters()) == sum(p.numel() for p in theirs.parameters())


def _source_name(name: str) -> str:
    """Our parameter name -> the released module's."""
    name = name.replace("language_type", "_base.language_type_embedding").replace(
        "proprio_type", "_base.proprio_type_embedding"
    )
    if name == "queries":
        return "query_slots"
    if name.startswith("blocks."):
        _, index, rest = name.split(".", 2)
        for ours, theirs in (
            ("self_norm.", "query_self_norms."),
            ("self_attention.", "query_self_attentions."),
        ):
            if rest.startswith(ours):
                return f"{theirs}{index}.{rest[len(ours):]}"
        return f"_base.blocks.{index}.{rest}"
    if name.startswith(
        ("text_projection", "proprio_projection", "output_norm", "output_projection")
    ):
        return "_base." + name
    return name


def test_source_qformer_at_released_size(upstream):
    ours = SourceQFormer(video_dim=3072, text_dim=4096, proprio_dim=8, latent_dim=512).eval()
    theirs = (
        upstream["source"]
        .VideoKVQueryLatentActionSource(
            video_kv_dim=3072, latent_dim=48, text_dim=4096, action_dim=512, proprio_dim=8
        )
        .eval()
    )
    theirs.load_state_dict({_source_name(k): v for k, v in ours.state_dict().items()}, strict=True)
    torch.manual_seed(0)
    keys, values, text = (
        torch.randn(2, 98, 3072),
        torch.randn(2, 98, 3072),
        torch.randn(2, 12, 4096),
    )
    mask, state = torch.arange(12)[None].expand(2, -1) < 9, torch.randn(2, 8)
    expected = theirs(
        first_frame_latents=torch.zeros(2, 48, 1, 14, 28),
        video_kv={"k": keys, "v": values},
        text_context=text,
        text_context_mask=mask,
        action_horizon=1,
        current_proprio=state,
    )[:, 0]
    torch.testing.assert_close(
        ours(keys, values, text, mask, state), expected, atol=1e-4, rtol=1e-4
    )
    assert sum(p.numel() for p in ours.parameters()) == pytest.approx(27.6e6, rel=0.01)


def test_velocity_network_equals_the_released_transformer_without_cross_attention(upstream):
    size = dict(width=96, num_layers=3, num_heads=4, head_dim=24, ffn_dim=128, frequency_dim=64)
    ours = VelocityNetwork(32, **size).eval()
    theirs = (
        upstream["dit"]
        .ActionDiT(
            hidden_dim=96,
            action_dim=32,
            ffn_dim=128,
            text_dim=20,
            freq_dim=64,
            eps=1e-6,
            num_heads=4,
            attn_head_dim=24,
            num_layers=3,
        )
        .eval()
    )
    renamed = {
        k.replace("input_projection", "action_encoder").replace(
            ".self_attention.", ".self_attn."
        ): v
        for k, v in ours.state_dict().items()
    }
    missing, unexpected = theirs.load_state_dict(renamed, strict=False)
    assert not unexpected and all(
        k.startswith("text_embedding") or "cross_attn" in k or "norm3" in k for k in missing
    )
    for (
        block
    ) in theirs.blocks:  # a zero output projection is the same as skipping the cross-attention
        torch.nn.init.zeros_(block.cross_attn.o.weight)
        torch.nn.init.zeros_(block.cross_attn.o.bias)
    torch.manual_seed(0)
    latent, timestep = torch.randn(4, 32), torch.tensor([1000.0, 750.0, 333.0, 1.0])
    expected = theirs(latent.unsqueeze(1), timestep, torch.randn(4, 5, 20))[:, 0]
    torch.testing.assert_close(ours(latent, timestep), expected, atol=1e-4, rtol=1e-4)


def test_query_and_key_weights_of_the_released_action_transformer_have_no_effect(upstream):
    """Attention over one token puts all its weight on that token, whatever q and k are."""
    theirs = (
        upstream["dit"]
        .ActionDiT(
            hidden_dim=96,
            action_dim=32,
            ffn_dim=128,
            text_dim=20,
            freq_dim=64,
            eps=1e-6,
            num_heads=4,
            attn_head_dim=24,
            num_layers=2,
        )
        .eval()
    )
    torch.manual_seed(0)
    latent, timestep, text = (
        torch.randn(3, 1, 32),
        torch.tensor([1000.0, 500.0, 10.0]),
        torch.randn(3, 5, 20),
    )
    before = theirs(latent, timestep, text)
    with torch.no_grad():
        for block in theirs.blocks:
            for layer in (block.self_attn.q, block.self_attn.k):
                layer.weight.normal_()
                layer.bias.normal_()
    torch.testing.assert_close(theirs(latent, timestep, text), before)
