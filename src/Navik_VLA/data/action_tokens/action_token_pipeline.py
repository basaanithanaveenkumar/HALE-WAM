"""Ground-truth action tokens for a whole LeRobot dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from loguru import logger

from Navik_VLA.data.action_tokens.action_tokenizer import ActionTokenizer
from Navik_VLA.data.action_tokens.lerobot_episode_reader import LeRobotEpisodeReader
from Navik_VLA.data.action_tokens.round_trip_report import RoundTripReport

#: written under the dataset root
TOKENIZER_FILE = Path("meta/action_tokens.json")
REPORT_FILE = Path("meta/action_tokens_report.json")
TOKENS_DIR = Path("action_tokens")


class ActionTokenPipeline:
    """Fit the tokenizer on every frame, then write the tokens of every episode.

    Output, next to the dataset's own files:

    - ``meta/action_tokens.json``: the tokenizer (bins and per-value bounds);
    - ``action_tokens/chunk-XXX/episode_XXXXXX.npy``: tokens ``[T, D]`` (``uint8`` for up to
      256 bins), one row per frame, aligned with the parquet rows;
    - ``meta/action_tokens_report.json``: the round-trip error per value.

    Args:
        data_root: the LeRobot dataset.
        bins, low_quantile, high_quantile: see :meth:`ActionTokenizer.fit`.
    """

    def __init__(
        self,
        data_root: str | Path,
        bins: int = 256,
        low_quantile: float = 0.01,
        high_quantile: float = 0.99,
    ) -> None:
        self.root = Path(data_root)
        self.bins, self.quantiles = bins, (low_quantile, high_quantile)
        self.reader = LeRobotEpisodeReader(self.root)

    def run(self) -> RoundTripReport:
        # 1. All actions once: the bounds are a property of the whole dataset.
        episodes = list(self.reader.episodes())
        frames = np.concatenate([actions for _, actions in episodes])
        tokenizer = ActionTokenizer.fit(frames, self.bins, *self.quantiles)
        tokenizer.save(self.root / TOKENIZER_FILE)

        # 2. Tokens per episode, mirroring the parquet layout.
        dtype = np.uint8 if self.bins <= 256 else np.uint16
        for relative, actions in episodes:
            target = self.root / TOKENS_DIR / relative.relative_to("data").with_suffix(".npy")
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, tokenizer.encode(actions).astype(dtype))

        # 3. How much the tokens lose.
        report = RoundTripReport.measure(tokenizer, frames, self._names(tokenizer), len(episodes))
        (self.root / REPORT_FILE).write_text(json.dumps(report.to_dict(), indent=1))
        listed = json.loads((self.root / "meta" / "info.json").read_text()).get("total_episodes")
        if listed is not None and listed != len(episodes):
            logger.warning("{} lists {} episodes, {} were found", self.root, listed, len(episodes))
        logger.info(
            "{}: {} episodes, {} frames, {} values x {} bins -> {}",
            self.root,
            len(episodes),
            len(frames),
            tokenizer.num_values,
            self.bins,
            TOKENS_DIR,
        )
        return report

    def _names(self, tokenizer: ActionTokenizer) -> list[str]:
        """Action value names from ``meta/info.json``, or ``action_<i>``."""
        info = json.loads((self.root / "meta" / "info.json").read_text())
        names = info.get("features", {}).get(self.reader.column, {}).get("names")
        if isinstance(names, dict):  # DROID: {"motors": [...]}
            names = next(iter(names.values()), None)
        if not isinstance(names, list) or len(names) != tokenizer.num_values:
            names = [f"action_{i}" for i in range(tokenizer.num_values)]
        return [str(n) for n in names]
