"""CLI argument group registrar for dataset, horizon, geometry, and action-token options."""

from __future__ import annotations

import argparse


class DataArgGroup:
    """Registers all dataset and data-pipeline CLI flags on an ArgumentParser."""

    @staticmethod
    def register(p: argparse.ArgumentParser) -> None:
        """Attach data arguments matching ``hale-wam-train`` defaults."""
        p.add_argument(
            "--dataset",
            choices=("eo", "moma", "droid", "language", "hf_stream", "egocentric", "airbot_mmk2", "pretrain_mix", "simulation_bc", "libero"),
            default="eo",
            help="eo: EO-Data1.5M; moma: local AIRoA MoMa clone; droid: lerobot/droid_100 clone; "
                 "hf_stream: per-robot HF streaming datasets (aloha/g1/droid/libero*); "
                 "libero: all LIBERO Hugging Face streaming suites (all/spatial/object/goal/10/pi); "
                 "egocentric: streaming human egocentric hand video + 3D actions (arete-robotics/egocentric-10k-actions-sample); "
                 "simulation_bc: MuJoCo ALOHA Behavior Cloning demonstrations; "
                 "language: text in, the model dreams the next chunks as words and as text-on-white pictures",
        )
        p.add_argument("--hf_robot", default="aloha",
                       choices=("aloha", "g1", "droid", "libero", "libero_all", "libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_100", "libero_pi"),
                       help="Robot or LIBERO suite key for --dataset hf_stream.")
        p.add_argument("--hf_repo_id", default=None,
                       help="Optional custom HF dataset repo override for --dataset hf_stream, libero, or egocentric.")
        p.add_argument("--hf_stage", default="pretrain", choices=("pretrain", "midtrain", "finetune"),
                       help="Training stage split for --dataset hf_stream.")
        p.add_argument("--libero_suite", default="all",
                       choices=("all", "spatial", "object", "goal", "10", "100", "pi"),
                       help="LIBERO suite to stream when --dataset libero (default: all 40 tasks in HuggingFaceVLA/libero).")
        p.add_argument("--libero_wrist_camera", default=True, action=argparse.BooleanOptionalAction,
                       help="Include wrist camera frame alongside primary camera when available in LIBERO.")
        p.add_argument("--egocentric_config", default="default",
                       help="Dataset config/subset for --dataset egocentric (default: default).")
        p.add_argument("--prediction_horizon_seconds", type=float, default=3.0,
                       help="Shared time span in seconds for world-model future frames and action chunk "
                            "in egocentric and simulation_bc (<= 0 disables and falls back to legacy frame_stride spacing).")
        p.add_argument("--history_horizon_seconds", type=float, default=1.0,
                       help="Time span in seconds for past + current input frames and states "
                            "(<= 0 disables multi-state history horizon).")
        p.add_argument("--stride_horizon_seconds", type=float, default=1.0,
                       help="Sliding-window stride in seconds between consecutive sample anchors across each episode.")
        p.set_defaults(temporal_curriculum=None)
        p.add_argument("--prompt_template", default="auto",
                       help="Conversation prompt template (LLaMA-Factory style: auto, chatml, qwen, "
                            "llama3, gemma, mistral, alpaca, vicuna, plain).")
        p.add_argument("--sim_cameras", nargs="+", default=["overhead_cam"],
                       help="MuJoCo cameras rendered for simulation_bc (e.g. overhead_cam wrist_cam_left wrist_cam_right)")
        p.add_argument("--sim_predict_cameras", nargs="+", default=None,
                       help="Subset of sim_cameras predicted by the world model (default: all sim_cameras)")
        p.add_argument("--droid_data_root", default=None,
                       help="Path to local lerobot/droid_100 clone. Required for --dataset droid.")
        p.add_argument("--droid_camera", default="observation.images.exterior_image_1_left",
                       help="Which camera view to use for image frames: a key under videos/ (DROID, or a replayed sim dataset).")
        p.add_argument("--droid_cameras", nargs="+", default=None,
                       help="several cameras in one sample (first = primary); --num_predict_frames counts every "
                            "camera's frames, and the world model must not predict rgb")
        p.add_argument("--droid_normalize", default=False, action=argparse.BooleanOptionalAction,
                       help="standardise actions and states per joint; statistics go to meta/joint_stats.json")
        p.add_argument("--droid_frame_cache_dir", default=None,
                       help="decode videos once into this folder instead of holding all frames in memory")
        p.add_argument("--droid_geometry_teacher", default="da3", choices=("da3", "moge2", "sim"),
                       help="Teacher that labels depth and normals: da3 (Apache-2.0), moge2 (non-commercial weights) or "
                            "sim (exact simulator depth from hale-wam-sim-replay).")
        p.add_argument("--droid_geometry_tile_scale", type=int, default=None,
                       help="Also label zoomed tiles at this scale (Depth-Pro style; about 15x slower).")
        p.add_argument("--consistency_enabled", default=True, action=argparse.BooleanOptionalAction,
                       help="depth-action consistency loss (docs/depth_action_consistency.md)")
        p.add_argument("--consistency_weight", type=float, default=1.0)
        p.add_argument("--consistency_warmup_steps", type=int, default=2000)
        p.add_argument("--consistency_ramp_steps", type=int, default=2000)
        p.add_argument("--consistency_detach_depth", default=True, action=argparse.BooleanOptionalAction)
        p.add_argument("--consistency_tolerance_cm", type=float, default=1.5)
        p.add_argument("--consistency_delta_cm", type=float, default=1.0)
        p.add_argument("--consistency_dynamic_threshold_cm", type=float, default=3.0)
        p.add_argument("--consistency_visibility_tolerance_cm", type=float, default=2.0)
        p.add_argument("--world_model_targets", nargs="+", default=["depth", "normal"],
                       choices=("rgb", "depth", "normal", "optical_flow"),
                       help="What the world model predicts. Any subset (e.g. depth optical_flow, omitting rgb/normal).")
        p.add_argument("--droid_geometry_cache_dir", default=None,
                       help="Label every video with depth and normals (--droid_geometry_teacher) into this folder before "
                            "training; needed when the world model predicts geometry.")
        p.add_argument("--droid_all_moments", default=False, action=argparse.BooleanOptionalAction,
                       help="also train on the first and last moments of each episode")
        p.add_argument("--moma_data_root", default=None,
                       help="Path to local airoa-moma clone (episodes.jsonl + videos/). Required for --dataset moma.")
        p.add_argument("--language_dataset", default="roneneldan/TinyStories",
                       help="Hugging Face text dataset for --dataset language.")
        p.add_argument("--language_text_column", default="text", help="Column holding the text.")
        p.add_argument("--language_split", default="train", help="Split to read (train / validation).")
        p.add_argument("--language_streaming", action="store_true",
                       help="Stream the dataset instead of loading it; --max_samples is then the windows per epoch.")
        p.add_argument("--language_words_per_frame", type=int, default=8,
                       help="Words typed on one picture (--dataset language).")
        p.add_argument("--language_context_chunks", type=int, default=8,
                       help="Chunks of words the model reads as text (--dataset language); "
                            "--num_predict_frames chunks are dreamed.")
        p.add_argument("--moma_camera", default="head", choices=("hand", "head"))
        p.add_argument("--moma_num_frames", type=int, default=5,
                       help="Context frames per sample fed to the model as input")
        p.add_argument("--num_predict_frames", type=int, default=None,
                       help="Future frames to predict beyond the context window (None = derived from prediction_horizon_seconds * world_model_fps)")
        p.add_argument("--world_model_fps", type=float, default=2.0,
                       help="World-model sampling rate (fps) used to derive num_predict_frames from prediction_horizon_seconds")
        p.add_argument("--system_prompt", type=str, default=None,
                       help="Optional custom system prompt overriding the default VLA system prompt")
        p.add_argument("--moma_frame_stride", type=int, default=25)
        p.add_argument("--moma_max_action_len", type=int, default=256)
        p.add_argument("--moma_num_workers", type=int, default=0,
                       help="Video decoding is safest with 0 workers; increase if you use a thread-safe backend")
        p.add_argument("--subset", default="interleave-temporal")
        p.add_argument("--batch_size", type=int, default=1)
        p.add_argument("--num_workers", type=int, default=4)
        p.add_argument("--max_seq_len", type=int, default=256)
        p.add_argument("--action_dim", type=int, default=32)
        p.add_argument("--state_dim", type=int, default=32)
        p.add_argument("--action_chunk_size", type=int, default=16)
        p.add_argument("--action_decoding", default="flow", choices=("flow", "tokens", "both"),
                       help="flow head, RT-2-style action tokens (needs hale-wam-action-tokens), or both")
        p.add_argument("--action_token_bins", type=int, default=256,
                       help="tokens per action value; must match meta/action_tokens.json")
        p.add_argument("--action_token_steps", type=int, default=None,
                       help="future steps written as tokens (default: --action_chunk_size)")
        p.add_argument("--projector_type", default="mlp",
                       choices=("mlp", "pixel_unshuffle", "qformer", "gated_cross_attention"),
                       help="Vision -> decoder projector: per-patch MLP, Q-Former, or gated cross-attention.")
        p.add_argument("--num_query_tokens", type=int, default=None,
                       help="Image tokens per image for qformer / gated_cross_attention (default: config value).")
        p.add_argument("--max_samples", type=int, default=2000,
                       help="Limit dataset to N samples for fast loading (None = all)")
        p.add_argument("--max_episodes", type=int, default=None,
                       help="Limit streaming/sim datasets to N episodes (e.g. 1 for smoke overfit)")
