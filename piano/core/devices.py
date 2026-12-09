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

Devices and memory modes, that is, where training runs: turns accelerator, device and memory-mode requests into what
this machine can run, with each policy written once, as plain functions of plain values, plus the compiler rule
that depends on the device. Two policies live side by side, as their callers differ:

- the Composer's (available_memory_mode, available_device): a request this machine cannot run falls back to the CPU,
  with a warning;
- the model classes' (train_device, load_device): a request this machine cannot run raises; only accelerator='auto'
  takes the CPU without a GPU, with a warning.

Memory modes come in their canonical spelling (piano.core.config.canonical_memory_mode).

A memory mode says where the counts of the cells live while a dataset reads them:
- 'GPU': dense, in GPU memory;
- 'SparseGPU': sparse (CSR), in GPU memory;
- 'CPU': dense, in CPU memory;
- 'SparseCPU': sparse (CSR), in CPU memory;
- 'backed': on disk, in the .h5ad file of an AnnData read with read_h5ad(path, backed='r'); each minibatch is read
  from the file.
Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' (cpu_fallback), which keep the same
layout of the counts.

piano distinguishes four memory modes, each passed on to the next:
- The requested memory mode: what the user passes as memory_mode= when building a model class (piano.model.PIANO,
  piano.model.SCVI), kept as the model's _requested_memory_mode. None asks for the device's default.
- The device memory mode (memory_mode_for_device): the memory mode train() uses on the device it trains on, from the
  requested one: None gives 'GPU' on a GPU and 'CPU' on the CPU, and on the CPU a GPU memory mode falls back to its CPU
  one with accelerator='auto' and raises with accelerator='cpu'. train() makes it the model's memory_mode setting.
- The training memory mode: the memory_mode setting that training builds its data in. For a model class it is the device
  memory mode. For a Composer it is the Composer's memory_mode setting, after the Composer's own fallback without a CUDA
  GPU (available_memory_mode). TrainingData holds it (set_training_memory_mode) and keeps the training dataset it builds
  in it; once that dataset is kept, the training memory mode cannot change.
- The inference memory mode (piano.core.inference.inference_memory_mode): the memory mode one call of
  get_latent_representation or get_counterfactual reads its cells with: the call's memory_mode, or the training memory
  mode for None. It may differ from the training memory mode; the kept training dataset is reused only when they are
  the same.
"""

import torch

from piano._warnings import warn
from piano.core.config import is_integer

# Memory mode used instead of each GPU memory mode when no CUDA GPU is available: the CPU mode with the same data layout
CPU_FALLBACK_MEMORY_MODES = {'GPU': 'CPU', 'SparseGPU': 'SparseCPU'}
# Warnings for that fallback, filled in with the memory mode asked for and the one used instead: the default one, for a
# memory_mode argument, and the one of Composer.load, which has no memory_mode argument
MEMORY_MODE_FALLBACK_WARNING = (
    "memory_mode='{memory_mode}' needs a CUDA GPU, but none is available: using memory_mode='{fallback_memory_mode}' "
    "on the CPU instead. Pass memory_mode='{fallback_memory_mode}' to use the CPU without this warning."
)
LOAD_MEMORY_MODE_FALLBACK_WARNING = (
    "This Composer was saved with memory_mode='{memory_mode}', which needs a CUDA GPU, but none is available: using "
    "memory_mode='{fallback_memory_mode}' on the CPU instead."
)
# torch.compile mode of the training step, by device type: 'max-autotune' benchmarks GPU kernels to pick the fastest;
# on the CPU it was measured to give no faster epochs than 'default', only a longer compilation. A Composer only uses
# these two device types
TORCH_COMPILE_MODES = {'cuda': 'max-autotune', 'cpu': 'default'}


# ---------------------------------------------------------------------------
# The GPU-to-CPU fallback rule of the memory modes
# ---------------------------------------------------------------------------
def has_cpu_fallback(memory_mode):
    """Return True if memory_mode is a GPU memory mode, which falls back to a CPU one without a CUDA GPU."""
    return memory_mode in CPU_FALLBACK_MEMORY_MODES


def cpu_fallback(memory_mode):
    """Return the CPU memory mode with the GPU memory_mode's data layout (e.g. 'SparseCPU' for 'SparseGPU')."""
    return CPU_FALLBACK_MEMORY_MODES[memory_mode]


def available_memory_mode(memory_mode, warning_text):
    """
    Return memory_mode, or, without a CUDA GPU, the CPU memory mode a GPU memory mode falls back to (cpu_fallback), with
    a warning (the Composer's policy). warning_text is the caller's text of the warning, with {memory_mode} and
    {fallback_memory_mode} filled in (e.g. MEMORY_MODE_FALLBACK_WARNING).
    """
    if torch.cuda.is_available() or not has_cpu_fallback(memory_mode):
        return memory_mode
    fallback_memory_mode = cpu_fallback(memory_mode)
    warn(warning_text.format(memory_mode=memory_mode, fallback_memory_mode=fallback_memory_mode))
    return fallback_memory_mode


# ---------------------------------------------------------------------------
# The Composer's devices: a CUDA device without a GPU falls back to the CPU
# ---------------------------------------------------------------------------
def is_auto(value):
    """
    Return True if value is 'auto', the default of the accelerator and device arguments.

    Only a str is compared, so a list or an array is never compared with 'auto'.
    """
    return isinstance(value, str) and value == 'auto'


def default_device():
    """Return the device used when none is given: 'cuda' when a CUDA GPU is available, else 'cpu'."""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def available_device(device):
    """
    Return device as a torch.device, as given ('cuda' stays without an index, so this does not initialize CUDA;
    canonical_device gives the comparable form), or, for a CUDA device without a CUDA GPU, torch.device('cpu'), with a
    warning (the Composer's policy). Callers without a device pass default_device().
    """
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        warn(f"device='{device}' needs a CUDA GPU, but none is available: using device='cpu' instead.")
        return torch.device('cpu')
    return device


def canonical_device(device):
    """
    Return the device as a torch.device that compares equal to the same device given another way: a CUDA device
    without an index ('cuda') is the current CUDA device, so 'cuda' and 'cuda:0' are the same device on most machines.
    """
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None and torch.cuda.is_available():
        return torch.device('cuda', torch.cuda.current_device())
    return device


def check_cuda_device_exists(device):
    """Raise if device is a CUDA device with an index this machine does not have (e.g. 'cuda:7' with one GPU)."""
    device = torch.device(device)
    n_gpus = torch.cuda.device_count()
    if device.type == 'cuda' and device.index is not None and device.index >= n_gpus:
        raise ValueError(
            f"device='{device}' does not exist: this machine has {n_gpus} CUDA GPU(s), cuda:0 to cuda:{n_gpus - 1}: "
            "pass one of them, or device='cuda' for the current one"
        )


# ---------------------------------------------------------------------------
# The model classes' devices: a request this machine cannot run raises, never falls back
# ---------------------------------------------------------------------------
def train_device(accelerator, devices):
    """
    Return the device ('cpu' or 'cuda:<index>') that train()'s accelerator and devices (as in scvi-tools) name. devices
    is checked first, so several devices raise NotImplementedError whatever the accelerator.
    """
    return _device(accelerator, _train_gpu_index(devices), 'devices', devices, '[{}]', "devices='auto' or 1")


def load_device(accelerator, device):
    """Return the device ('cpu' or 'cuda:<index>') that load()'s accelerator and device (as in scvi-tools) name."""
    return _device(accelerator, _load_gpu_index(device), 'device', device, '{}', "device='auto'")


def _train_gpu_index(devices):
    """
    Return the GPU index that devices names ([i]), or None for one device of the accelerator's choosing ('auto' or 1, a
    number of devices as in scvi-tools). Several devices (an integer above 1, -1 for all, or a longer list) raise
    NotImplementedError; other values, 0 among them, a ValueError.
    """
    if is_auto(devices) or (is_integer(devices) and devices == 1):
        return None
    asks_for_several = is_integer(devices) and (devices > 1 or devices == -1)
    lists_several = isinstance(devices, (list, tuple)) and len(devices) > 1
    if asks_for_several or lists_several:
        raise NotImplementedError(f"devices={devices!r} asks for several devices: training on one device only is "
                                  "supported yet: use devices='auto', 1 or a list of one GPU index such as [0]")
    if isinstance(devices, (list, tuple)) and len(devices) == 1 and is_integer(devices[0]) and devices[0] >= 0:
        return int(devices[0])
    raise ValueError(f"devices must be 'auto', 1 (a number of devices, as in scvi-tools) or a list of one GPU index "
                     f"such as [0], not {devices!r}")


def _load_gpu_index(device):
    """
    Return the GPU index that load()'s device names (a non-negative int, or a str of digits, as in scvi-tools), or None
    for 'auto'; other values raise a ValueError.
    """
    if is_auto(device):
        return None
    if isinstance(device, str) and device.isdigit():
        return int(device)
    if is_integer(device) and device >= 0:
        return int(device)
    raise ValueError(f"device must be 'auto' or a GPU index such as 0, not {device!r}")


def _device(accelerator, gpu_index, argument, value, index_format, cpu_values):
    """
    Return the device ('cpu' or 'cuda:<index>') for accelerator and gpu_index (None: the current GPU), which the
    argument (train()'s devices or load()'s device) named with value; index_format writes a GPU index as that argument
    takes it (e.g. '[{}]' for devices), and cpu_values are its values for the CPU (e.g. "devices='auto' or 1").
    """
    if _device_type(accelerator) == 'cpu':
        if gpu_index is not None:
            raise ValueError(f"{argument}={value!r} names a GPU, but the accelerator is the CPU: use {cpu_values}")
        return 'cpu'
    if gpu_index is None:
        return f'cuda:{torch.cuda.current_device()}'
    gpu_count = torch.cuda.device_count()
    if gpu_index >= gpu_count:
        # Name the valid indices: just the first on a one-GPU machine, else the range
        first, last = index_format.format(0), index_format.format(gpu_count - 1)
        valid = first if gpu_count == 1 else f'{first} to {last}'
        raise ValueError(f"{argument}={value!r} names GPU {gpu_index}, but this machine has {gpu_count} CUDA "
                         f"GPU{'s' if gpu_count > 1 else ''}: use {argument}={valid}, or {argument}='auto'")
    return f'cuda:{gpu_index}'


def _device_type(accelerator):
    """
    Return the device type ('cuda' or 'cpu') for accelerator: 'auto' takes a CUDA GPU if there is one, else the CPU with
    a warning; 'gpu' or 'cuda' without a CUDA GPU raise a ValueError; scvi-tools' other accelerators
    NotImplementedError.
    """
    if accelerator in ('gpu', 'cuda'):
        if not torch.cuda.is_available():
            raise ValueError(f"accelerator={accelerator!r} needs a CUDA GPU, but none is available: use "
                             "accelerator='cpu' (or 'auto')")
        return 'cuda'
    if accelerator == 'cpu':
        return 'cpu'
    if accelerator == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        warn("No CUDA GPU is available: using the CPU, which is much slower to train on. Pass accelerator='cpu' to use "
             "the CPU without this warning")
        return 'cpu'
    if isinstance(accelerator, str):
        raise NotImplementedError(f"accelerator={accelerator!r} is not supported yet: use 'auto', 'gpu' or 'cpu'")
    raise ValueError(f"accelerator must be 'auto', 'gpu', 'cuda' or 'cpu', not {accelerator!r}")


def memory_mode_for_device(requested, accelerator, device):
    """
    Return the device memory mode (see the module docstring): the model classes' memory mode to train in on device,
    from the requested memory mode requested (the one given at construction), or None's default ('GPU' on a GPU, 'CPU'
    on the CPU). On the CPU a GPU memory mode raises with accelerator='cpu'; with 'auto'
    it fell back to the CPU one (with the Composer's warning) when the model was built, so it falls back here without
    one.
    """
    if torch.device(device).type == 'cuda':
        return requested or 'GPU'
    if requested is None:
        return 'CPU'
    if has_cpu_fallback(requested):
        fallback = cpu_fallback(requested)
        if accelerator == 'cpu':
            raise ValueError(f"memory_mode={requested!r} holds the data on a GPU, but accelerator='cpu': "
                             f"pass memory_mode={fallback!r} (or None) to the constructor, or train on a GPU")
        return fallback
    return requested


# ---------------------------------------------------------------------------
# Compilation and data loading
# ---------------------------------------------------------------------------
def check_cpp_compiler():
    """
    Raise if torch finds no C++ compiler, which torch.compile needs to build the training step's CPU kernels. Uses
    torch's own search (torch._inductor.config.cpp.cxx: $CXX, else g++, or clang++ on macOS; $CXX or cl on Windows),
    which caches its result.
    """
    # Imported here: torch._inductor is slow to import and only needed when compiling on the CPU. The same search
    # moved from codecache.cpp_compiler (torch 2.2 to 2.4) to cpp_builder.get_cpp_compiler (torch 2.5 and later)
    try:
        from torch._inductor.cpp_builder import get_cpp_compiler
    except ImportError:
        from torch._inductor.codecache import cpp_compiler as get_cpp_compiler
    try:
        get_cpp_compiler()
    except RuntimeError as error:  # InvalidCxxCompiler, or a plain RuntimeError on Windows
        raise RuntimeError(
            f"compile_model=True compiles the training step on the CPU, which needs a C++ compiler, but torch found "
            f"none ({error}). Install one (e.g. g++) or point the CXX environment variable to it, or pass "
            f"compile_model=False (--compile_model False on the command line) to train without compiling."
        ) from error
