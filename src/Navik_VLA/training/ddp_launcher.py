"""Start one training process per GPU, so that DistributedDataParallel is the default."""

from __future__ import annotations

import argparse
import os
import socket
from collections.abc import Callable
from typing import Any

import torch
import torch.multiprocessing as mp
from loguru import logger

from Navik_VLA.core.exceptions import NavikVLAConfigError


class DDPLauncher:
    """Decides how many processes a run needs and starts them.

    * Under ``torchrun`` (``WORLD_SIZE`` set) the processes already exist: just run.
    * Otherwise, on CUDA every visible GPU gets one process (``--nproc`` changes the number).
    * With one process (one GPU, CPU or Apple GPU) the function runs directly, without DDP.

    Args:
        args: parsed training arguments (``nproc`` and ``device``).
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    def num_processes(self) -> int:
        """Processes to start; 1 means "run in this process".

        Raises:
            NavikVLAConfigError: when more processes are asked for than the device allows.
        """
        if int(os.environ.get("WORLD_SIZE", 1)) > 1:
            return 1  # torchrun already started the group
        requested = self.args.nproc
        device = str(self.args.device)
        if device == "cuda":
            available = torch.cuda.device_count()
            if requested > available:
                raise NavikVLAConfigError(f"--nproc {requested} but only {available} GPU(s) are visible")
            return requested or max(available, 1)
        if device == "cpu":
            return requested or 1  # several CPU processes only on request (Gloo)
        if requested > 1:
            raise NavikVLAConfigError(f"--nproc {requested} needs --device cuda (or cpu), not {device}")
        return 1

    def run(self, train: Callable[[argparse.Namespace], Any]) -> None:
        """Run ``train(args)`` in one process, or in ``num_processes`` DDP processes.

        ``train`` must be a module-level function, because new processes import it by name.
        A failure in any process stops the others and is raised here.
        """
        count = self.num_processes()
        if count <= 1:
            train(self.args)
            return
        port = self._free_port()
        logger.info("starting {} DDP processes", count)
        mp.spawn(self._worker, args=(count, port, train, self.args), nprocs=count, join=True)

    @staticmethod
    def _worker(rank: int, count: int, port: int, train: Callable, args: argparse.Namespace) -> None:
        """One spawned process: set the variables ``torchrun`` would set, then train."""
        os.environ.update(
            MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(count)
        )
        train(args)

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]
