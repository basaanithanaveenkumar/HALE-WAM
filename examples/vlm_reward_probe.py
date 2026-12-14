"""Score one ALOHA episode with a vision-language model and check the score against the simulator.

    python examples/vlm_reward_probe.py --episode 74 --camera observation.images.exterior_image_1_left \
        --question "Is the bar lifted off the table?"

The probe reuses the dataset published with ``examples/hub_dataset_upload.py``
(``naveenkumarbasaanitha/hale-wam-data``). For every frame it asks a small vision-language
model a yes/no question, keeps P("Yes") as the would-be reward, and compares that number
with the simulator's own ``observation.environment_state``: the bar's height above the
table. It prints an area under the ROC curve (AUC, 0.5 = coin flip, 1.0 = perfect ranking)
and a Spearman rank correlation.

Two numbers matter besides the score: seconds per query (a policy needs thousands of
reward checks per second) and how far P("Yes") moves at all (a reward that is nearly
constant gives the policy nothing to climb).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForImageTextToText, AutoProcessor

DATASET = "naveenkumarbasaanitha/hale-wam-data"


def download_episode(repo: str, subset: str, episode: int, camera: str, cache: Path) -> tuple[Path, Path]:
    """Fetch one episode's video and state table from the Hub (cached on the second run)."""
    video = hf_hub_download(
        repo, f"{subset}/videos/chunk-000/{camera}/episode_{episode:06d}.mp4",
        repo_type="dataset", local_dir=cache,
    )
    table = hf_hub_download(
        repo, f"{subset}/data/chunk-000/episode_{episode:06d}.parquet",
        repo_type="dataset", local_dir=cache,
    )
    return Path(video), Path(table)


def decode_frames(video: Path) -> list:
    """All frames of the episode as PIL images, one per recorded step."""
    container = av.open(str(video))
    return [frame.to_image() for frame in container.decode(video=0)]


def score_frames(frames: list, model, processor, question: str) -> tuple[np.ndarray, float]:
    """P("Yes") for every frame, plus the median seconds one query took.

    One forward pass per frame, no text generation: the answer is read off the model's
    next-token distribution over " Yes" and " No", which is cheaper and steadier than
    asking the model to write a sentence.
    """
    tokenizer = processor.tokenizer
    yes = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no = tokenizer.encode(" No", add_special_tokens=False)[0]
    scores, seconds = [], []
    for image in frames:
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Answer yes or no: " + question},
        ]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        begin = time.perf_counter()
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
        seconds.append(time.perf_counter() - begin)
        scores.append(float(torch.softmax(torch.stack([logits[yes], logits[no]]), 0)[0]))
    return np.array(scores), float(np.median(seconds))


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve, computed as the Mann-Whitney rank statistic."""
    positive, negative = scores[labels], scores[~labels]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    wins = (positive[:, None] > negative[None, :]).sum() + 0.5 * (positive[:, None] == negative[None, :]).sum()
    return float(wins / (len(positive) * len(negative)))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation, which cares about order rather than the size of the numbers."""
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=DATASET)
    parser.add_argument("--subset", default="aloha_bimanual")
    parser.add_argument("--episode", type=int, default=74, help="a lifting episode: 74, 95, 32 or 137")
    parser.add_argument("--camera", default="observation.images.exterior_image_1_left")
    parser.add_argument("--question", default="Is the robot holding the bar high in the air?")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--state-index", type=int, default=2, help="which environment_state value is progress (2 = bar height)")
    parser.add_argument("--threshold", type=float, default=0.15, help="metres above which the bar counts as lifted")
    parser.add_argument("--stride", type=int, default=4, help="score every Nth frame")
    parser.add_argument("--cache", type=Path, default=Path("outputs/vlm_reward_probe"))
    args = parser.parse_args()

    video, table = download_episode(args.repo, args.subset, args.episode, args.camera, args.cache)
    frames = decode_frames(video)[:: args.stride]
    state = np.array(pq.read_table(table).column("observation.environment_state").to_pylist(), dtype=np.float32)
    progress = state[:: args.stride, args.state_index]

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).eval()
    scores, seconds = score_frames(frames, model, processor, args.question)

    labels = progress > args.threshold
    print(f"episode {args.episode}, {len(frames)} frames, camera {args.camera}")
    print(f"question: {args.question}")
    print(f"P(Yes): mean {scores.mean():.3f}, min {scores.min():.3f}, max {scores.max():.3f}, "
          f"spread {scores.max() - scores.min():.3f}")
    print(f"lifted frames: {labels.mean():.0%}  AUC {auc(scores, labels):.3f}  "
          f"Spearman {spearman(scores, progress):.3f}")
    print(f"one query: {seconds * 1000:.0f} ms  ->  {1 / seconds:.1f} reward checks per second")
    for index in range(0, len(frames), max(1, len(frames) // 8)):
        print(f"  frame {index * args.stride:4d}  height {progress[index]:.3f} m  P(Yes) {scores[index]:.3f}")


if __name__ == "__main__":
    main()
