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
"""

# In the in-memory CPU memory modes, for a model on a GPU, the loaders send integer counts as two-byte values, and they
# are widened to float32 on the GPU; for a model on the CPU, they send float32 batches as before. Either way the
# batches are the same as before

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.core.trainer
import piano.model
import piano.model._base
import piano.utils.data as data
from piano.utils.data import AnnDataset, SparseCPUAnnDataset

N_CELLS = 120
N_GENES = 30
CPU_MODES = ['CPU', 'SparseCPU']
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
DEVICES = ['cpu', pytest.param('cuda', marks=GPU)]
ACCELERATORS = ['cpu', pytest.param('gpu', marks=GPU)]


# ---------------------------------------------------------------------------
# Helpers: small count matrices whose values cover the whole uint16 range
# ---------------------------------------------------------------------------
def make_counts(seed=0, non_integer=False):
    """
    Counts with values up to 65535, the largest uint16; values above 32767 would turn negative if their two bytes were
    read as signed. With non_integer, some values are not integers, so the counts are stored as float32.
    """
    rng = np.random.default_rng(seed)
    X = rng.poisson(2.0, size=(N_CELLS, N_GENES)).astype(np.float32)
    X[::7, 3] = rng.integers(32768, 65536, len(X[::7]))
    X[0, 0] = 65535
    if non_integer:
        X[:, 1] += 0.5
    return X


def make_adata(seed=0, non_integer=False):
    """A CSR AnnData of make_counts with batch, age, drug, and dose columns."""
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
        'age': rng.normal(size=N_CELLS).astype(np.float32),
        'drug': pd.Categorical(rng.choice(['x', 'y'], N_CELLS)),
        'dose': rng.random(N_CELLS).astype(np.float32),
    }, index=[f'{seed}_{i}' for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(make_counts(seed, non_integer)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_dataset(memory_mode, adata):
    """The memory mode's dataset over adata, with the batch, age, and (SparseCPU) drug and dose covariates."""
    covariates = dict(categorical_covariate_keys=['batch'], continuous_covariate_keys=['age'], notes=False)
    if memory_mode == 'SparseCPU':
        return SparseCPUAnnDataset(adata, sparse_continuous_covariate_keys=[('drug', 'dose')], **covariates)
    return AnnDataset(adata, memory_mode='CPU', **covariates)


def make_parts(memory_mode, non_integer_second=False):
    """Two prepared sources and their reference counts, optionally with a float32 second source."""
    adatas = [make_adata(0), make_adata(1, non_integer=non_integer_second)]
    parts = [make_dataset(memory_mode, adata) for adata in adatas]
    return parts, np.vstack([make_counts(0), make_counts(1, non_integer_second)])


def make_model(cls, memory_mode, num_workers=0, adata=None, **kwargs):
    """A small model of cls over adata (make_adata() if None) in memory_mode, with the batch column as its batch."""
    return cls(make_adata() if adata is None else adata, batch_key='batch', memory_mode=memory_mode,
               num_workers=num_workers, n_hidden=16, n_layers=1, n_latent=4, compile_model=False, **kwargs)


def sent_counts(batch):
    """
    The counts a loader batch carries, as the loader sends them: the first N_GENES columns of a float32 batch, or the
    counts of a batch that keeps them apart from the covariates.
    """
    if isinstance(batch, torch.Tensor):
        return batch[:, :N_GENES]
    return batch.counts


def is_sent_as_stored(batch):
    """Return True if a loader batch holds its integer counts as stored (two bytes per value), apart from covariates."""
    return isinstance(batch, data.StoredBatch) and batch.counts.dtype == torch.int16


def is_float32_batch(batch):
    """Return True if a loader batch is a float32 training batch (counts and covariates together), as datasets give."""
    return isinstance(batch, torch.Tensor) and batch.dtype == torch.float32


def record_training_batches(monkeypatch):
    """Record the batches the trainer reads from its training loader; returns the list they are appended to."""
    batches = []
    minibatches = piano.core.trainer.minibatches

    def recording_minibatches(loader, label, output):
        for batch in minibatches(loader, label, output):
            batches.append(batch)
            yield batch

    monkeypatch.setattr(piano.core.trainer, 'minibatches', recording_minibatches)
    return batches


def record_inference_batches(monkeypatch):
    """Record the batches inference calls read from their loader; returns the list they are appended to."""
    batches = []
    inference_loader = piano.core.inference.inference_loader

    def recording_loader(*args, **kwargs):
        for batch in inference_loader(*args, **kwargs):
            batches.append(batch)
            yield batch

    monkeypatch.setattr(piano.core.inference, 'inference_loader', recording_loader)
    return batches


# ---------------------------------------------------------------------------
# Fail-first: for a model on a GPU, the loaders send integer counts as two bytes per value; on the CPU, float32 batches
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('accelerator', ACCELERATORS)
@pytest.mark.parametrize('memory_mode', CPU_MODES)
@pytest.mark.parametrize('cls, model_kwargs, train_kwargs', [
    (piano.model.PIANO, {}, {}),
    (piano.model.SCVI, {}, dict(train_size=0.8)),
    (piano.model.SCVI, dict(exact=True), {}),
], ids=['piano', 'scvi_fast', 'scvi_exact'])
def test_training_loader_sends_counts_for_the_training_device(memory_mode, cls, model_kwargs, train_kwargs,
                                                              accelerator, monkeypatch):
    # On a GPU: before, the CPU modes widened counts to float32 (4 bytes per value) before the loader sent them. On the
    # CPU, the dataset widens them as it assembles the batch, with no separate pass after the loader
    batches = record_training_batches(monkeypatch)
    model = make_model(cls, memory_mode, **model_kwargs)
    model.train(max_epochs=1, batch_size=32, accelerator=accelerator, **train_kwargs)

    assert batches
    is_sent_right = is_sent_as_stored if accelerator == 'gpu' else is_float32_batch
    assert all(is_sent_right(batch) for batch in batches)


@pytest.mark.parametrize('accelerator', ACCELERATORS)
@pytest.mark.parametrize('memory_mode', CPU_MODES)
def test_inference_loader_sends_counts_for_the_model_device(memory_mode, accelerator, monkeypatch):
    # As in training: latents of a model on a GPU read two-byte counts; on the CPU, float32 batches
    model = make_model(piano.model.PIANO, memory_mode)
    model.train(max_epochs=1, batch_size=32, accelerator=accelerator)
    batches = record_inference_batches(monkeypatch)
    model.get_latent_representation(batch_size=50)

    assert batches
    is_sent_right = is_sent_as_stored if accelerator == 'gpu' else is_float32_batch
    assert all(is_sent_right(batch) for batch in batches)


@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_only_cpu_mode_loaders_for_a_gpu_read_stored_batches(memory_mode, device):
    # No GPU needed: the loader's choice depends on the device's type only
    dataset = make_dataset('CPU', make_adata())
    reads_stored = memory_mode in CPU_MODES and device == 'cuda'
    assert data.sends_stored_counts(memory_mode, torch.device(device)) == reads_stored
    assert isinstance(data.loader_dataset(dataset, memory_mode, device), data.StoredBatches) == reads_stored


# Coverage: non-integer counts are stored as float32, so they are sent as they are
@pytest.mark.parametrize('accelerator', ACCELERATORS)
@pytest.mark.parametrize('memory_mode', CPU_MODES)
def test_training_loader_sends_non_integer_counts_as_float32(memory_mode, accelerator, monkeypatch):
    batches = record_training_batches(monkeypatch)
    model = make_model(piano.model.PIANO, memory_mode, adata=make_adata(non_integer=True))
    model.train(max_epochs=1, batch_size=32, accelerator=accelerator)

    assert batches
    assert all(sent_counts(batch).dtype == torch.float32 for batch in batches)


# ---------------------------------------------------------------------------
# Coverage: stored batches widened on the device are the dataset's float32 batches, bit for bit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('memory_mode', CPU_MODES)
def test_batches_on_device_match_the_dataset(memory_mode, device):
    dataset = make_dataset(memory_mode, make_adata())
    index = torch.tensor([5, 0, 119, 7, 14])
    batch = data.batch_on_device(data.StoredBatches(dataset)[index], device)

    assert batch.dtype == torch.float32 and batch.device.type == device
    assert torch.equal(batch.cpu(), dataset[index])
    assert np.array_equal(batch[:, :N_GENES].cpu().numpy(), make_counts()[index.numpy()])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('memory_mode', CPU_MODES)
@pytest.mark.parametrize('non_integer_second', [False, True], ids=['integer', 'mixed'])
def test_concatenated_batches_on_device_match_the_counts(memory_mode, non_integer_second, device):
    # Several AnnDatas, one of them maybe stored as float32: counts above 32767 must not be read as signed values
    from piano.core.loaders import make_loader

    parts, counts = make_parts(memory_mode, non_integer_second)
    indices = [7, N_CELLS + 1, 0, 2 * N_CELLS - 1, N_CELLS]
    loader, _ = make_loader(parts, indices=indices, batch_size=8, memory_mode=memory_mode, device="cuda", num_workers=0)
    stored = next(iter(loader))
    batch = data.batch_on_device(stored, device)
    np.testing.assert_array_equal(batch[:, :N_GENES].cpu().numpy(), counts[indices])
    assert sent_counts(stored).element_size() == (4 if non_integer_second else 2)


@pytest.mark.parametrize('memory_mode', CPU_MODES)
def test_subset_batches_on_device_match_the_counts(memory_mode):
    from piano.core.loaders import make_loader

    parts, counts = make_parts(memory_mode)
    loader, _ = make_loader(parts, indices=[9, 3], batch_size=2, memory_mode=memory_mode, device="cpu", num_workers=0)
    batch = next(iter(loader))

    assert np.array_equal(batch[:, :N_GENES].numpy(), counts[[9, 3]])


# ---------------------------------------------------------------------------
# Coverage: end to end, the worker count does not change the results
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('accelerator', ACCELERATORS)
@pytest.mark.parametrize('memory_mode', CPU_MODES)
@pytest.mark.parametrize('cls, train_kwargs', [(piano.model.PIANO, {}), (piano.model.SCVI, dict(train_size=0.8))],
                         ids=['piano', 'scvi_fast'])
def test_latents_are_the_same_with_and_without_workers(memory_mode, cls, train_kwargs, accelerator,
                                                       restore_determinism_flags):
    # deterministic=True: the test compares two trainings bit for bit; scVI mode reads a subset of the cells
    latents = []
    for num_workers in (0, 2):
        model = make_model(cls, memory_mode, num_workers=num_workers, deterministic=True, random_seed=0)
        model.train(max_epochs=2, batch_size=32, accelerator=accelerator, **train_kwargs)
        latents.append(model.get_latent_representation())

    assert np.array_equal(latents[0], latents[1])


@GPU
def test_cpu_query_of_a_gpu_model_matches_its_gpu_latents():
    # An inference call may read its cells in a CPU mode while the model was trained in a GPU mode
    model = make_model(piano.model.PIANO, 'GPU')
    model.train(max_epochs=1, batch_size=32)

    assert np.array_equal(model.get_latent_representation(memory_mode='CPU'),
                          model.get_latent_representation(memory_mode='GPU'))
