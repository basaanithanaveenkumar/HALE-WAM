"""Which architecture and decoder a model uses, as far as the diagram needs to know."""

from __future__ import annotations

from dataclasses import dataclass

from Halo_VLA.dual_system.config import resolve_dual_system_config


@dataclass(frozen=True)
class DecoderInfo:
    """The numbers, modules, and mode flags printed across the showcase diagram.

    Args:
        kind: ``"single"`` (built-in causal decoder), ``"mot"``, ``"llm"``, ``"omni"``, or ``"dual_system"``.
        name: the pretrained backbone name, for ``"llm"`` / ``"omni"`` / ``"dual_system"``.
        layers: decoder layers.
        mixture_of_experts: the built-in feed-forward nets are mixtures of experts.
        action_steps: Euler steps of the action head.
        vision_encoder: configured vision backbone identifier.
        lifting_type: 2D->3D lifting module (``"none"``, ``"tpvformer"``, ``"bevformer"``, etc.).
        output_triplanes: whether the lifter emits ``xy/xz/yz`` tri-planes via 3 projectors.
        omni_pre_projector_lift: whether Omni runs pre-projector 3D lifting before ``multi_modal_projector``.
        projector_type: image-to-LLM projector type (``"mlp"``, ``"qformer"``, ``"gated_cross_attention"``).
        llm_finetune: LLM adaptation strategy (``"lora"``, ``"full"``, ``"frozen"``, or ``""``).
        use_action_tokens: whether universal ``<act_k>`` discrete action tokens are active.
        depth_action_consistency: whether FK depth-action geometry consistency links DiT depth and actions.
        world_model_targets: predicted targets for the DiT world model (e.g. ``("rgb", "depth", "normal")``).
        dual_system_preset: System 2 -> System 1 preset name when ``kind == "dual_system"``.
        dual_system_policy: System 1 action policy type (``"flow_matching"``, ``"diffusion"``, ``"regression"``).
        dual_system_async_steps: System 1 rollout steps per System 2 update.
    """

    kind: str = "single"
    name: str = ""
    layers: int = 8
    mixture_of_experts: bool = True
    action_steps: int = 24
    vision_encoder: str = "vit"
    lifting_type: str = "none"
    output_triplanes: bool = False
    omni_pre_projector_lift: bool = False
    projector_type: str = "mlp"
    llm_finetune: str = ""
    use_action_tokens: bool = False
    depth_action_consistency: bool = False
    world_model_targets: tuple[str, ...] = ("rgb",)
    dual_system_preset: str = ""
    dual_system_policy: str = "flow_matching"
    dual_system_async_steps: int = 1

    @classmethod
    def from_config(cls, config) -> DecoderInfo:
        """Read architecture metadata from a :class:`HaloVLMConfig`."""
        uses_omni = bool(getattr(config, "uses_omni_backbone", False))
        dual_name = str(getattr(config, "dual_system", "none") or "none")
        dual_opts = getattr(config, "dual_system_options", None)
        llm = getattr(config, "llm_backbone", None)

        if uses_omni:
            kind = "omni"
        elif dual_name != "none":
            kind = "dual_system"
        elif getattr(config, "use_mot", False):
            kind = "mot"
        elif llm:
            kind = "llm"
        else:
            kind = "single"

        lifting = str(getattr(config, "lifting_type", "none") or "none")
        omni_lift = bool(uses_omni and getattr(config, "omni_allow_lifting_before_projector", False) and lifting != "none")
        triplanes = bool(not uses_omni and lifting == "tpvformer" and getattr(config, "lifting_output_triplanes", True))

        dual_cfg = resolve_dual_system_config(dual_name, dual_opts) if kind == "dual_system" else None
        vision_name = "omni_vision" if uses_omni else str(getattr(config, "vision_encoder", "vit") or "vit")

        return cls(
            kind=kind,
            name=str(llm or ""),
            layers=int(getattr(config, "dec_num_layers", 8)),
            mixture_of_experts=bool(getattr(config, "use_moe", True)),
            action_steps=int(getattr(config, "flow_num_ode_steps", 24)),
            vision_encoder=vision_name,
            lifting_type=lifting if (not uses_omni or omni_lift) else "none",
            output_triplanes=triplanes,
            omni_pre_projector_lift=omni_lift,
            projector_type="native" if uses_omni else str(getattr(config, "proj_type", "mlp")),
            llm_finetune=str(getattr(config, "llm_finetune", "") or "") if (llm or uses_omni) else "",
            use_action_tokens=bool(getattr(config, "uses_action_tokens", False)),
            depth_action_consistency=bool(getattr(config, "depth_action_consistency_enabled", False)),
            world_model_targets=tuple(getattr(config, "world_model_targets", ("rgb",))),
            dual_system_preset=dual_name if dual_cfg else "",
            dual_system_policy=dual_cfg.policy if dual_cfg else "flow_matching",
            dual_system_async_steps=int(dual_cfg.async_steps) if dual_cfg else 1,
        )

    @property
    def is_triplane(self) -> bool:
        """True when 3-D lifting emits orthogonal xy/xz/yz planes."""
        return self.lifting_type == "tpvformer" and self.output_triplanes

    @property
    def has_lifting(self) -> bool:
        """True when a 2-D -> 3-D spatial lifter is active."""
        return self.lifting_type != "none"

    @property
    def vision_card_lines(self) -> tuple[str, ...]:
        """Short 2- or 3-line label shown on the top encoder card."""
        if self.kind == "omni":
            if self.omni_pre_projector_lift:
                return ("Omni vision", f"+ {self.lifting_type} lift", "-> native proj")
            return ("Omni vision", "native projector", "no 3-D lifting")
        enc = self.vision_encoder.replace("_", "-")
        if self.is_triplane:
            return (enc, "TPVFormer lift", "3x plane proj")
        if self.has_lifting:
            return (enc, f"+ {self.lifting_type}", "BEV + projector")
        proj = "+ Q-Former" if self.projector_type == "qformer" else "+ projector"
        return (enc, proj)

    @property
    def banner_subtitle(self) -> str:
        """Header subtitle under the main HALE-WAM banner."""
        if self.kind == "omni":
            lift = f"pre-projector {self.lifting_type} + " if self.omni_pre_projector_lift else "native multimodal (no lifting), "
            return f"world-action model: LFM3-Omni-2B ({lift}MeanFlow DiT, Flow)"
        if self.kind == "dual_system":
            return f"dual-system VLA: System 2 VLM -> <ACT> -> System 1 ({self.dual_system_preset})"
        if self.depth_action_consistency:
            return "world-action model: TPVFormer + LFM3 LoRA + depth-action FK consistency"
        if self.is_triplane:
            return "world-action model: 3-D TPVFormer tri-planes + modular LLM + heads"
        if self.kind == "mot":
            return "world-action model: 3 modality experts sharing one causal sequence"
        return "world-action model: encoders, one multimodal transformer, heads"

    @property
    def title(self) -> str:
        """Heading of the decoder block."""
        return {
            "single": "MULTIMODAL TRANSFORMER",
            "mot": "MIXTURE OF TRANSFORMERS",
            "llm": "PRETRAINED LLM + LoRA" if self.llm_finetune == "lora" else "MULTIMODAL LLM",
            "omni": "OMNI BACKBONE + LoRA" if self.llm_finetune == "lora" else "LFM3-OMNI BACKBONE",
            "dual_system": "SYSTEM 2 (SLOW VLM)",
        }[self.kind]

    @property
    def detail(self) -> str:
        """Line under the heading."""
        if self.kind == "mot":
            return f"{self.layers} layers  ·  3 experts, 1 causal attention"
        if self.kind == "omni":
            mode = "BEV->proj" if self.omni_pre_projector_lift else "native proj, no lift"
            return f"{self.name or 'lfm3-omni-2b'}  ·  {mode}"
        if self.kind == "dual_system":
            return f"preset: {self.dual_system_preset}  ·  <ACT> latent"
        if self.kind == "llm":
            lift = f" + {self.lifting_type}" if self.has_lifting else " · 2-D"
            adapt = f" · {self.llm_finetune.upper()}" if self.llm_finetune else ""
            return f"{self.name}{adapt}{lift}"
        forward = "MoE" if self.mixture_of_experts else "dense"
        return f"{self.layers} layers  ·  causal, RoPE, {forward}"
