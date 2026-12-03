"""Neural-network building blocks owned by this repo.

Layout (lower layers never import higher ones)::

    positional, moe, attention  ->  blocks  ->  backbones, projectors, heads, video_vae
"""
