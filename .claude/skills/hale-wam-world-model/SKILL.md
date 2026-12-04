---
name: hale-wam-world-model
description: Modify or extend the HALE-WAM DiT world model (future-frame prediction) or the flow-matching action head — conditioning, samplers (Euler for actions, MeanFlow for frames), classifier-free guidance, auxiliary losses, adding depth/optical-flow heads. Use for any change to rgb_frame_predictor.py, DiT.py or flow_action_decoder.py.
---

# Working on the world model and flow head

Read `docs/world_model.md` first: it is the authoritative write-up, including six
past bug fixes you should not reintroduce.

## Conditioning path for frame i (`RGBFramePredictor._create_all_frame_contexts`)

1. Query = `world_video_query_hiddens[:, i]` (decoder hidden state at the i-th
   `<halo_world_video>` token, through `wv_query_proj`) or the learnable
   `world_action_tokens[frame_offset + i]`.
2. Cross-attention: Q = query, K/V = the context embedding, then residual + LN + FFN + LN.
3. `+ frame_pos_proj(sinusoidal(frame_offset + i))` gives an unambiguous frame identity.
4. `+ context_frame_enc(last_observed_frame)` adds a pixel-level scene anchor (dropout 0.2).
5. CFG: with p = 0.1 in training, replace the result with the learned `cfg_null_context`.
6. In the DiT: `c = sigmoid(W_gate·ctx) ⊙ t_emb + W_ctx·ctx` drives adaLN-Zero in every block.

Keep all six when refactoring. Removing step 3 or 4 is the usual cause of identical
frames or scene drift.

## Invariants

- Flow convention: `x_t = (1−t)·x₀ + t·x₁`, target `v* = x₁ − x₀`, `t ~ U(0,1)`, and
  sampling goes from t=0 (noise) to t=1 (data). Actions (flow matching) and frames (MeanFlow) use the same time direction.
- Frames use MeanFlow (`mean_flow.py`): `u` is the average velocity at the interval **start** `r`; the JVP
  tangent is `(v, 1, 0)`. Keep that convention, or samples degrade without any error.
- `x1_hat = x_t + (1−t)·v_pred` is the clean-frame estimate used by the SSIM/VGG losses.
  Frames are normalised: map them back to `[0, 1]` pixels (`_to_pixels`) before those losses.
- Don't name a local variable `F` inside modules that import `torch.nn.functional as F`
  (bug #4 in the docs).
- New tensors created inside `forward` must use the input's `device`/`dtype` (bugs #1 and #3).

## Recipes

- **Better action sampler.** `sample_actions` is Euler. A Heun variant is the natural next step;
  `MeanFlow.trajectory`. Keep `num_steps` configurable via `flow_num_ode_steps`.
- **Stronger flow head.** `FlowActionDecoder` is a 4-layer ReLU MLP on
  `[x_t, t_emb, cond]`. A DiT-style or cross-attention head must keep the call
  `flow_decoder(x_t[B, chunk·dim], t[B], cond[B, emb_dim]) -> [B, chunk·dim]`.
