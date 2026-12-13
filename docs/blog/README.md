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

- [PPO with a VLM reward](../../project-page/blog/ppo-vlm-reward/index.html) —
  draft: a vision-language model's yes/no verdict as a reward for PPO. (December 2026)

## Adding a post

Write the reading copy as `project-page/blog/<topic-slug>/index.html`, following the
sibling posts, and the source copy as `YYYY-MM-DD-slug.md` here. List it under its
topic in both this file and `project-page/blog/index.html`. Every post opens with a
**Why** and a **What** section before any detail.
