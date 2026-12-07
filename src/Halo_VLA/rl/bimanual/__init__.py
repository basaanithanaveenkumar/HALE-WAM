"""Behaviour cloning, then PPO fine-tuning, on a bimanual ALOHA task in MuJoCo (CPU).

``sim`` is the shared environment; ``datagen`` and ``bc`` make the starting policy; ``rollout``
and ``ppo`` fine-tune it in simulation. See ``docs/bimanual_rl.md``.
"""
