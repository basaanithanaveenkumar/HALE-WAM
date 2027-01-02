# HALE-WAM documentation

HALE-WAM (Navik-VLA world-action model) is one transformer that **perceives** camera frames and
robot state, **reasons** in language, **acts** with a flow-matching action head and
**imagines** future frames with a DiT world model.

| Page | Contents |
|---|---|
| [Getting started](getting-started.md) | install, smoke test, first runs |
| [Running experiments](experiments.md) | base config, DROID run, variants, your own config, flags |
| [Mixture of Transformers](mixture_of_transformers.md) | the three-expert decoder |
| [Architecture](architecture.md) | Mermaid diagrams: system, token routing, flow head, DiT conditioning, training step |
| [Configuration](configuration.md) | `NavikVLMConfig` fields and training flags |
| [Pretrained LLM backbones](llm_backbone.md) | LoRA/frozen/full, LFM3, measured parameter counts |
| [LFM3-Omni-2B](omni_backbone.md) | one any-to-any backbone, pre-projector lifting, measured smoke checks |
| [Vision encoders, lifters, LoRA & templates](vision_and_lifting.md) | full reference of all 13 vision encoder keys/sub-variants, all 8 Halos-lift lifters, `lora_target: all`, `PromptTemplate`, and `resume` vs `init_from` |
| [Spatial lifting](lifting.md) | 2D features -> metric BEV, techniques, TensorBoard metrics |
| [VLM-reward PPO](vlm_ppo.md) | plug-and-play VLM reward judges (LFM3-VL-2B, Qwen-VL, SmolVLM2) for PPO |
| [Dataset on the Hub](hf_dataset.md) | the published simulation data, per-robot streaming and restore |
| [World model reference](world_model.md) | detailed write-up of the DiT head, losses and bug fixes |
| [PPO with a VLM reward](vlm_ppo.md) | judge registry, fidelity probe, PPO pipeline |
| [Blog](blog/README.md) | long-form posts, grouped by topic |

Also: the [technical report](../technical_report/main.tex).
