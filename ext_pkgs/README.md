# ext_pkgs

Third-party sources as git submodules, pinned to the commit this project was tested with, so a run
can be reproduced exactly. `robocasa` is for reference only; the others are used by the code.

| directory | upstream | licence | used for |
|---|---|---|---|
| `robocasa` | robocasa/robocasa | MIT | kitchen manipulation simulator (reference) |
| `Hale-NeuralLens` | basaanithanaveenkumar/Hale-NeuralLens | MIT | turns a PyTorch model into an interactive architecture diagram linked to its code |
| `Depth-Anything-3` | ByteDance-Seed/Depth-Anything-3 | Apache-2.0 | the default depth teacher (`data_gen/teachers/da3_teacher.py`); weights DA3-BASE and DA3METRIC-LARGE are Apache-2.0 |
| `MoGe` | microsoft/MoGe @ `07444410f1` (v2 release) | MIT code; the `moge-2-vitl-normal` weights are CC BY-NC-SA 4.0 | the optional `moge2` teacher (non-commercial) |
| `utils3d` | EasternJournalist/utils3d @ `f790a93` | MIT | needed by MoGe |
| `mujoco_menagerie` | google-deepmind/mujoco_menagerie @ `526cc49` | per model (ALOHA and Unitree G1: see their folders) | robot models of the ALOHA and G1 simulator scenes |

```bash
git submodule update --init --depth 1 ext_pkgs/robocasa ext_pkgs/Hale-NeuralLens
git submodule update --init ext_pkgs/Depth-Anything-3 ext_pkgs/MoGe ext_pkgs/utils3d ext_pkgs/mujoco_menagerie
```

Install the geometry teachers without their full dependency lists, which would downgrade numpy
and OpenCV in this environment; labelling needs only a few small packages:

```bash
uv pip install --no-deps -e ext_pkgs/Depth-Anything-3 -e ext_pkgs/MoGe -e ext_pkgs/utils3d
uv pip install omegaconf addict einops click
```

The ALOHA and G1 scenes (`hale-wam-rollout`, `hale-wam-teacher-benchmark`) read the robot models
from `ext_pkgs/mujoco_menagerie` (`--menagerie_dir`).

Draw HALE-WAM with NeuralLens (needs the submodule and torch; see its README for the Rust viewer):

```bash
uv pip install -e 'ext_pkgs/Hale-NeuralLens[torch]'
cd ext_pkgs/Hale-NeuralLens && neurallens show examples/halewam_out/graph.json --view code
```
