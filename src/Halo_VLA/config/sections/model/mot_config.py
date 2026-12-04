"""``model.mot``: a Mixture of Transformers as the decoder."""

from __future__ import annotations

from Halo_VLA.config.sections.base import VLASection


class MoTConfig(VLASection):
    """Replace the built-in decoder by a Mixture of Transformers (``Halo_VLA.nn.mot``).

    A context, a world and an action transformer with their own weights share one causal
    attention. Layers, heads, widths and the feed-forward type come from ``decoder`` and
    ``moe``. Cannot be combined with ``llm.backbone``.
    """

    OVERRIDES = {"enabled": "use_mot"}

    enabled: bool = False
