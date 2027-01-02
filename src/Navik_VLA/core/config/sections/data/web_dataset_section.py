"""Convert the dataset to WebDataset tar shards once, then stream them (docs/distributed.md)."""

from __future__ import annotations

from Navik_VLA.core.config.sections.base import VLASection


class WebDatasetSection(VLASection):
    """Convert the dataset to WebDataset tar shards once, then stream them (docs/distributed.md)."""

    ARGS = {"enabled": "webdataset", "root": "webdataset_root", "samples_per_shard": "webdataset_samples_per_shard",
            "convert_workers": "webdataset_convert_workers", "shuffle_buffer": "webdataset_shuffle_buffer",
            "prefetch_factor": "webdataset_prefetch_factor",
            "overwrite": "webdataset_overwrite", "hf_cache": "webdataset_hf_cache",
            "hf_repo_id": "webdataset_hf_repo"}

    enabled: bool = False
    root: str = "data/webdataset"
    samples_per_shard: int = 256
    convert_workers: int = 0
    shuffle_buffer: int = 16
    prefetch_factor: int = 2
    overwrite: bool = False
    hf_cache: bool = True
    hf_repo_id: str | None = "naveenkumarbasaanitha/hale-wam-wds-cache"
