# HALE-WAM blog

Posts are grouped by topic, not by the date they were written. The reading version of
each post lives on the [project page](../project-page/blog/index.html), in the page's
own theme; the Markdown file is the source copy for reading inside the repository.

## World-action models

One trunk that reads, acts and imagines.

- [Teaching a robot policy to imagine](2026-09-28-teaching-a-policy-to-imagine.md) —
  one backbone, four kinds of token, three heads, and the tricks that kept the imagined
  frames from collapsing into blur. (28 September 2026)

## Geometry and alignment

What the world model predicts, and how its pictures, depth and actions are kept
consistent.

- [Making a robot's eyes and hands agree](../project-page/blog/depth-action-consistency/index.html) —
  the depth and the arm motion the model predicts must describe the same movement; we
  turned that into a loss, for every camera. (December 2026)
- [Teaching a robot's imagination to see in 3-D, with sharp edges](../project-page/blog/sharp-geometry/index.html) —
  depth and surface directions instead of colour, labels from an open teacher, and
  sharper edges. (December 2026)

## RL with learned rewards

PPO with a vision-language model reward probe and fidelity measurement.

- [PPO with a VLM reward](ppo-vlm-reward/index.html) —
  yes/no verdict from a vision-language model as a plug‑in reward for PPO, with measured
  AUC and Spearman correlation against a real ALOHA lifting task. (December 2026)
