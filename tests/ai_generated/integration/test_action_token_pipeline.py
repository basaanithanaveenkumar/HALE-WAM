"""The pipeline on a tiny LeRobot-layout dataset written by the test."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from Navik_VLA.data.action_tokens import ActionTokenizer
from Navik_VLA.cli.action_tokens import main


def write_dataset(root, episodes):
    (root / "meta").mkdir(parents=True)
    names = ["shoulder", "gripper"]
    info = {"total_episodes": len(episodes), "features": {"action": {"shape": [2], "names": names}}}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    for number, actions in enumerate(episodes):
        path = root / "data" / "chunk-000" / f"episode_{number:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"action": [row.tolist() for row in actions]}), path)


def test_pipeline_writes_tokenizer_tokens_and_report(tmp_path):
    rng = np.random.default_rng(0)
    episodes = [rng.uniform([-1, 0], [1, 0.04], (n, 2)).astype(np.float32) for n in (30, 50)]
    write_dataset(tmp_path, episodes)

    main(["--data_root", str(tmp_path), "--bins", "64"])

    tokenizer = ActionTokenizer.load(tmp_path / "meta" / "action_tokens.json")
    assert tokenizer.bins == 64 and tokenizer.num_values == 2
    for number, actions in enumerate(episodes):
        tokens = np.load(tmp_path / "action_tokens" / "chunk-000" / f"episode_{number:06d}.npy")
        assert tokens.dtype == np.uint8 and tokens.shape == actions.shape
        np.testing.assert_array_equal(tokens, tokenizer.encode(actions))
    report = json.loads((tmp_path / "meta" / "action_tokens_report.json").read_text())
    assert report["names"] == ["shoulder", "gripper"] and report["frames"] == 80
    assert report["episodes"] == 2
