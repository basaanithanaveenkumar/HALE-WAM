# Aligning depth, language, and robot action

## Why

In a multi-head VLA world model, language, continuous actions, and future depth predictions can contradict each other unless tied together by shared representations and physical constraints.

## What

HALE-WAM pairs:
1. **Unified causal sequence:** `<image>`, `<state>`, text instructions, `<halo_world_video>`, `<halo_action>`, and optional discrete `<act_k>` tokens share one transformer trunk.
2. **Depth–Action Consistency (`src/Navik_VLA/models/consistency/`):** PyTorch forward kinematics (`TorchKinematics`) transforms observed depth using predicted actions and checks agreement against the DiT's predicted depth for both moving wrist cameras and static exterior cameras.

See `docs/depth_action_consistency.md` and `project-page/blog/depth-action-consistency/` for full measured residuals. Note that depth-to-action alignment is enforced by an explicit kinematic loss, while language-to-depth alignment is currently mediated through shared causal attention.
