"""Training data."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.config.sections.base import VLASection

from .droid_config import DroidConfig
from .hf_stream_config import HFStreamConfig
from .language_config import LanguageConfig
from .moma_config import MomaConfig
from .web_dataset_section import WebDatasetSection


class VLADataConfig(VLASection):
    """Training data.

    ``dataset``: ``eo`` (EO-Data1.5M from the Hub, ``subset``), ``moma`` (``moma.data_root``)
    or ``droid`` (``droid.data_root``),
    or ``language`` (``language``: a text dataset, no robot data).
    """

    ARGS = {"dataset": "dataset", "subset": "subset", "num_workers": "num_workers", "max_seq_len": "max_seq_len",
            "max_samples": "max_samples"}

    dataset: Literal["eo", "moma", "droid", "language", "hf_stream", "egocentric", "simulation_bc", "libero"] = "eo"
    subset: str = "interleave-temporal"
    num_workers: int = 4
    max_seq_len: int = 256
    max_samples: int | None = 2000         # null = the whole dataset
    droid: DroidConfig = Field(default_factory=DroidConfig)
    hf_stream: HFStreamConfig = Field(default_factory=HFStreamConfig)
    moma: MomaConfig = Field(default_factory=MomaConfig)
    language: LanguageConfig = Field(default_factory=LanguageConfig)
    webdataset: WebDatasetSection = Field(default_factory=WebDatasetSection)
