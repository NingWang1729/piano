"""
PIANO: Probabilistic Inference Autoencoder Networks for multi-Omics
Copyright (C) 2025 Ning Wang

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.

Random state: seeds, forks and restores the random generators (Python's random, numpy's legacy generator, torch's CPU
and CUDA generators). Plain functions and context managers; nothing here prints or warns, so each caller keeps its own
messages. torch's determinism flags are in piano.core.torch_settings.
"""

import random
from contextlib import contextmanager

import numpy as np
import torch


def seed_everything(seed):
    """Seed Python's random, numpy's legacy generator, torch's CPU generator and every CUDA generator with seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def loader_generator(seed):
    """A new torch.Generator for a DataLoader's shuffling, seeded with seed; seed None: torch's default seed."""
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    return generator


def seed_worker(worker_id):
    """
    A DataLoader's worker_init_fn: seed the worker's Python and numpy generators from its torch seed. It stays at module
    level so that loaders can pickle it for worker processes.
    """
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@contextmanager
def keep_global_random_state(cuda_devices):
    """
    Restore the global random generators on exit, also on an exception, as they were on entry: Python's random, numpy's
    legacy generator, torch's CPU generator and those of cuda_devices (see cuda_devices_to_restore).
    """
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(cuda_devices)):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def cuda_devices_to_restore(uses_cuda):
    """
    Every CUDA device, if the call uses CUDA or CUDA is initialized already; else none, so that CUDA is not initialized
    just to read its generators (seeding CUDA is then queued by torch for when CUDA starts).
    """
    return range(torch.cuda.device_count()) if uses_cuda or torch.cuda.is_initialized() else ()


def _cpu_generator_state():
    """torch's CPU generator's state, as a numpy copy (a pickle may hold it; set it back with torch.from_numpy)."""
    return torch.random.default_generator.get_state().numpy()


@contextmanager
def seeded_cpu_generator(seed):
    """
    Inside the with block, torch's CPU generator is a fork seeded with seed, for building a network: its initial
    weights then do not depend on earlier draws, and the caller's generator is unchanged on exit. Only the CPU
    generator: networks are built on the CPU and moved afterwards. Seed None: no fork, draws come from (and advance) the
    caller's generator. Yields a function that, called inside the with block, returns the CPU generator's state (a
    numpy uint8 array); after the block it would read the caller's state.
    """
    if seed is None:
        yield _cpu_generator_state
        return

    # devices=[] leaves the CUDA generators out of the fork (and avoids fork_rng's warning on several GPUs). The
    # generator's own manual_seed is used, as torch.manual_seed would also reseed every CUDA generator
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        yield _cpu_generator_state


@contextmanager
def exact_random_state(rng_state, seed, device):
    """
    Exact scVI mode's training state: inside the with block, torch's CPU generator is in rng_state (a numpy copy of its
    state after building the model) and device's CUDA generator, if device is a CUDA device, is seeded with seed, as
    after scvi.settings.seed and scvi.model.SCVI(...): training draws then follow scvi-tools'. The caller's generators
    are restored on exit, so training is repeatable and leaves the caller's random state unchanged.
    """
    cuda_devices = [torch.device(device)] if torch.device(device).type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.set_state(torch.from_numpy(rng_state))
        if cuda_devices:
            with torch.cuda.device(cuda_devices[0]):
                torch.cuda.manual_seed(seed)
        yield
