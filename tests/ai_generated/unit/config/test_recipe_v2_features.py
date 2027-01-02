"""Tests for v2 recipe features: keep-best checkpoints, simulation_bc 3D+consistency, and full-tier RL trunk."""

from __future__ import annotations

from pathlib import Path

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.data.datasets.hf_streaming.hf_streaming_dataset import StreamingRobotDataset
from Navik_VLA.data.datasets.simulation_bc_dataset import build_simulation_bc_dataloader
from Navik_VLA.nn.models.consistency import DepthActionConsistency
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.rl.config.trunk_config import TrunkConfig
from Navik_VLA.rl.policy.hale_trunk import HaleTrunk
from Navik_VLA.training.checkpoint_manager import CheckpointManager
from Navik_VLA.training.training_step import NavikVLATrainingStep


class _TinyTokenizer:
    pad_token = "<pad>"
    eos_token = "</s>"
    pad_token_id = 0
    unk_token_id = 0

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {
            "<pad>": 0,
            "</s>": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<image>": 4,
            "<state>": 5,
            "<halo_action>": 6,
            "<halo_world_video>": 7,
        }
        for b in range(256):
            self.vocab[f"<act_{b}>"] = 8 + b

    def __len__(self) -> int:
        return len(self.vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def add_special_tokens(self, mapping: dict[str, list[str]]) -> int:
        added = 0
        for tok in mapping.get("additional_special_tokens", []):
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
                added += 1
        return added

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, 0)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        import re

        tokens = re.findall(r"<\|[^|>]+\|>|<[^>]+>|[^\s<]+", text)
        ids: list[int] = []
        for piece in tokens:
            if piece not in self.vocab:
                self.vocab[piece] = len(self.vocab)
            ids.append(self.vocab[piece])
        return ids or [1]

    def __call__(
        self,
        text: str,
        *,
        max_length: int = 256,
        truncation: bool = True,
        padding: bool = False,
        return_tensors: str | None = None,
        **_kwargs,
    ) -> dict[str, torch.Tensor | list[int]]:
        ids = self.encode(text)
        if truncation:
            ids = ids[:max_length]
        mask = [1] * len(ids)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long).unsqueeze(0),
                "attention_mask": torch.tensor(mask, dtype=torch.long).unsqueeze(0),
            }
        return {"input_ids": ids, "attention_mask": mask}


def test_checkpoint_manager_keeps_only_best_when_keep_last_1(tmp_path: Path) -> None:
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    mgr = CheckpointManager(tmp_path, keep_last=1)

    with torch.no_grad():
        model.weight.fill_(1.0)
    mgr.save(1, 10, NavikVLMConfig(), model, opt, sched, scaler, metric=5.0)
    assert (tmp_path / "navik_vla_best.pt").is_file()
    assert not list(tmp_path.glob("navik_vla_epoch*.pt"))

    with torch.no_grad():
        model.weight.fill_(2.0)
    mgr.save(2, 20, NavikVLMConfig(), model, opt, sched, scaler, metric=3.0)
    best = torch.load(tmp_path / "navik_vla_best.pt", map_location="cpu", weights_only=False)
    assert best["epoch"] == 2
    assert float(best["model_state_dict"]["weight"][0, 0]) == 2.0

    with torch.no_grad():
        model.weight.fill_(9.0)
    mgr.save(3, 30, NavikVLMConfig(), model, opt, sched, scaler, metric=4.0)
    best_after = torch.load(tmp_path / "navik_vla_best.pt", map_location="cpu", weights_only=False)
    assert best_after["epoch"] == 2
    assert float(best_after["model_state_dict"]["weight"][0, 0]) == 2.0
    assert list(tmp_path.glob("*.pt")) == [tmp_path / "navik_vla_best.pt"]


def test_simulation_bc_emits_depth_normals_flow_egomotion_and_consistency_step(monkeypatch) -> None:
    tok = _TinyTokenizer()

    # Inject minimal tokenizer binding without HF Hub network calls.
    def _setup(self, tokenizer) -> None:
        from Navik_VLA.core.prompts import get_prompt_template

        self.tokenizer = tok
        self.pad_token_id = 0
        self._image_tok = "<image>"
        self._action_tok = "<halo_action>"
        self._state_tok = "<state>"
        self._world_video_tok = "<halo_world_video>"
        self.prompt_template = get_prompt_template("chatml")
        self.action_vocab = None

    monkeypatch.setattr(StreamingRobotDataset, "_setup_tokenizer", _setup)

    loader = build_simulation_bc_dataloader(
        batch_size=1,
        tokenizer=tok,
        img_size=32,
        max_seq_len=128,
        action_dim=14,
        state_dim=14,
        num_sample_frames=2,
        num_predict_frames=5,
        frame_stride=5,
        action_horizon=16,
        max_samples=1,
        action_tokens=False,
    )
    batch = next(iter(loader))
    assert batch["future_geometry"].shape == (1, 5, 4, 32, 32)
    assert batch["future_valid"].shape == (1, 5, 1, 32, 32)
    assert batch["future_optical_flow"].shape == (1, 5, 2, 32, 32)
    assert batch["future_ego_motion"].shape == (1, 5, 6)
    assert batch["depth_now"].shape == (1, 1, 1, 32, 32)
    assert batch["joint_states"].shape == (1, 6, 14)
    assert batch["joint_offsets"].shape == (1, 5, 14)
    assert torch.isfinite(batch["future_geometry"]).all()

    cfg = NavikVLMConfig(
        img_size=32,
        patch_size=8,
        emb_dim=64,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=128,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=128,
        vocab_size=512,
        image_token_id=4,
        state_token_id=5,
        action_token_id=6,
        world_video_token_id=7,
        state_dim=14,
        state_hidden_dims=(64, 64),
        action_dim=14,
        action_chunk_size=16,
        flow_hidden_dim=64,
        flow_num_layers=1,
        flow_num_heads=4,
        enable_visual_dit=True,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_patch_size=8,
        num_visual_predict_frames=5,
        world_model_targets=("rgb", "depth", "normal", "optical_flow"),
        ego_motion_enabled=True,
        depth_action_consistency_enabled=True,
        gradient_checkpointing=False,
    )
    model = NavikVLM(cfg).train()
    tree, rigs, action_scale = loader.dataset.consistency_metadata(32)
    consistency = DepthActionConsistency(
        tree,
        rigs,
        frame_stride=5,
        chunk_size=16,
        warmup_steps=0,
        ramp_steps=1,
        action_mode="delta",
        action_scale=action_scale,
    )
    step = NavikVLATrainingStep(model, consistency=consistency)
    out = step(batch)
    assert torch.isfinite(out.total)
    assert "loss_depth_action" in out.vis_sub
    assert "loss_optical_flow" in out.vis_sub
    assert "loss_ego_motion" in out.vis_sub
    out.total.backward()


def test_hale_trunk_builds_from_tier_vla_config_yaml(tmp_path: Path) -> None:
    cfg_path = tmp_path / "tiny_vla.yaml"
    cfg_path.write_text(
        """
variant: tiny_vla_rl_test
model:
  latent_dim: 64
  vision:
    choice: navik_vit
    image_size: 32
    navik_vit:
      patch_size: 8
      num_layers: 1
      num_heads: 4
      mlp_dim: 128
  lifter:
    choice: none
  llm:
    choice: navik_decoder
    navik_decoder:
      num_layers: 1
      num_heads: 4
      mlp_dim: 128
  action:
    choice: navik_flow
    action_dim: 14
    state_dim: 14
    chunk_size: 16
    navik_flow:
      hidden_dim: 64
      num_layers: 1
      num_heads: 4
  world_model:
    choice: none
  consistency:
    choice: none
"""
    )
    def_cfg = NavikVLMConfig()
    trunk_cfg = TrunkConfig(vla_config=str(cfg_path), img_size=32)
    prompt = (
        torch.tensor([def_cfg.image_token_id, def_cfg.state_token_id, def_cfg.action_token_id]),
        torch.tensor([1, 1, 1]),
    )
    trunk = HaleTrunk(trunk_cfg, state_dim=33, prompt=prompt)
    assert trunk.feature_dim == 64 + 33
    assert trunk.model_config.enable_visual_dit is False
    imgs = torch.randint(0, 255, (2, 32, 32, 3), dtype=torch.uint8)
    states = torch.randn(2, 33)
    feats = trunk(imgs, states)
    assert feats.shape == (2, 64 + 33)
    assert torch.isfinite(feats).all()
