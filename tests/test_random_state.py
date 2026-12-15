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

import os
import pickle
import random

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

from piano import Composer
from settings_helpers import config_arguments

# piano.core.random_state is imported inside each test, so a missing module fails each test that needs it; the Composer
# tests at the end do not need it and check that the Composer keeps today's behavior on top of it

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA device')


@pytest.fixture(autouse=True)
def restore_global_random_state():
    """
    Restore Python's, numpy's and torch's CPU random state after each test, since the tests seed and draw from
    them.
    """
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(torch_state)


@pytest.fixture
def restore_cuda_random_state():
    """Restore every CUDA generator after a test that reseeds them (the autouse fixture restores only the CPU's)."""
    cuda_states = torch.cuda.get_rng_state_all()
    yield
    torch.cuda.set_rng_state_all(cuda_states)


@pytest.fixture
def restore_determinism_flags(monkeypatch):
    """
    Restore torch's process-wide determinism flags and CUBLAS_WORKSPACE_CONFIG after the test. The variable is set
    through monkeypatch first, so that monkeypatch's undo restores it (or removes it) even if the test deletes it and
    the code under test sets it again.
    """
    cudnn_deterministic, cudnn_benchmark = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    algorithms = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8'))
    yield monkeypatch
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_deterministic, cudnn_benchmark
    torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)


def draw_python_numpy_torch():
    """One draw from each global generator: Python's random, numpy's legacy generator and torch's CPU generator."""
    return random.random(), np.random.rand(), torch.rand(3)


def assert_same_draws(first, second):
    """Assert that two results of draw_python_numpy_torch are equal."""
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])


# seed_everything


def test_seed_everything_makes_draws_reproducible():
    """The same seed gives the same Python, numpy and torch draws, as Composer.set_determinism's seeding."""
    from piano.core.random_state import seed_everything

    seed_everything(7)
    first = draw_python_numpy_torch()
    seed_everything(7)
    assert_same_draws(first, draw_python_numpy_torch())

    # The same draws as seeding each generator directly
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    assert_same_draws(first, draw_python_numpy_torch())


def test_seed_everything_different_seeds_differ():
    from piano.core.random_state import seed_everything

    seed_everything(7)
    first = draw_python_numpy_torch()
    seed_everything(8)
    second = draw_python_numpy_torch()
    assert first[0] != second[0]
    assert not torch.equal(first[2], second[2])


# loader_generator and seed_worker


def test_loader_generator_is_seeded_with_seed():
    """The same permutation as a torch.Generator seeded with the seed; the global generator is not touched."""
    from piano.core.random_state import loader_generator

    state = torch.random.get_rng_state()
    permutation = torch.randperm(50, generator=loader_generator(3))
    assert torch.equal(permutation, torch.randperm(50, generator=torch.Generator().manual_seed(3)))
    assert torch.equal(torch.random.get_rng_state(), state)


def test_loader_generator_without_seed_has_torchs_default_seed():
    """Seed None: a fresh torch.Generator (torch's fixed default seed), whatever the global seed."""
    from piano.core.random_state import loader_generator

    expected = torch.randperm(50, generator=torch.Generator())
    for global_seed in (1, 2):
        torch.manual_seed(global_seed)
        assert torch.equal(torch.randperm(50, generator=loader_generator(None)), expected)


def test_seed_worker_seeds_python_and_numpy_from_torch():
    """Each worker seeds Python's and numpy's generators from torch's initial seed, as DataLoader workers need."""
    from piano.core.random_state import seed_worker

    torch.manual_seed(123)
    seed_worker(0)
    draws = random.random(), np.random.rand()

    random.seed(123)
    np.random.seed(123)
    assert draws == (random.random(), np.random.rand())


# keep_global_random_state and cuda_devices_to_restore


def seed_python_numpy_torch(seed):
    """Seed Python's, numpy's and torch's CPU generators directly (the oracle for the functions under test)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def test_keep_global_random_state_restores_cpu_state():
    """Seeding and drawing inside the block does not change the draws after it."""
    from piano.core.random_state import keep_global_random_state

    seed_python_numpy_torch(1)
    expected = draw_python_numpy_torch()

    seed_python_numpy_torch(1)
    with keep_global_random_state(()):
        seed_python_numpy_torch(99)
        draw_python_numpy_torch()
    assert_same_draws(expected, draw_python_numpy_torch())


def test_keep_global_random_state_restores_on_error():
    from piano.core.random_state import keep_global_random_state

    seed_python_numpy_torch(1)
    expected = draw_python_numpy_torch()

    seed_python_numpy_torch(1)
    with pytest.raises(RuntimeError, match='inside'):
        with keep_global_random_state(()):
            draw_python_numpy_torch()
            raise RuntimeError('inside')
    assert_same_draws(expected, draw_python_numpy_torch())


@needs_cuda
def test_keep_global_random_state_restores_cuda_state(restore_cuda_random_state):
    from piano.core.random_state import cuda_devices_to_restore, keep_global_random_state

    torch.cuda.manual_seed_all(1)
    expected = torch.rand(3, device='cuda')
    torch.cuda.manual_seed_all(1)
    with keep_global_random_state(cuda_devices_to_restore(uses_cuda=True)):
        torch.cuda.manual_seed_all(99)
        torch.rand(3, device='cuda')
    assert torch.equal(expected, torch.rand(3, device='cuda'))


def test_cuda_devices_to_restore(monkeypatch):
    """Every CUDA device if the call uses CUDA or CUDA is initialized already; else none."""
    from piano.core.random_state import cuda_devices_to_restore

    # Two devices, so that "every device" and "none" differ on a machine without a GPU
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    assert list(cuda_devices_to_restore(uses_cuda=False)) == []
    assert list(cuda_devices_to_restore(uses_cuda=True)) == [0, 1]
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    assert list(cuda_devices_to_restore(uses_cuda=False)) == [0, 1]


# seeded_cpu_generator


def test_seeded_cpu_generator_with_seed_is_reproducible_and_leaves_global_generator():
    """With a seed, draws inside come from a fork seeded with it; the global generator is as before afterwards."""
    from piano.core.random_state import seeded_cpu_generator

    torch.manual_seed(5)
    state = torch.random.get_rng_state()
    with seeded_cpu_generator(11):
        first = torch.rand(4)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.equal(first, torch.rand(4, generator=torch.Generator().manual_seed(11)))


def test_seeded_cpu_generator_with_seed_does_not_touch_python_or_numpy():
    from piano.core.random_state import seeded_cpu_generator

    random.seed(1)
    np.random.seed(1)
    expected = random.random(), np.random.rand()

    random.seed(1)
    np.random.seed(1)
    with seeded_cpu_generator(11):
        torch.rand(4)
    assert (random.random(), np.random.rand()) == expected


@needs_cuda
def test_seeded_cpu_generator_with_seed_leaves_cuda_generators(restore_cuda_random_state):
    """Only the CPU generator is seeded (torch.manual_seed would also reseed every CUDA generator)."""
    from piano.core.random_state import seeded_cpu_generator

    torch.cuda.manual_seed_all(5)
    cuda_states = torch.cuda.get_rng_state_all()
    with seeded_cpu_generator(11):
        torch.rand(4)
    assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_states))


def test_seeded_cpu_generator_without_seed_uses_global_generator():
    """Seed None: no fork; draws come from and advance the caller's global generator, as prepare_model today."""
    from piano.core.random_state import seeded_cpu_generator

    torch.manual_seed(5)
    expected_first, expected_second = torch.rand(4), torch.rand(4)

    torch.manual_seed(5)
    with seeded_cpu_generator(None):
        inside = torch.rand(4)
    assert torch.equal(inside, expected_first)
    assert torch.equal(torch.rand(4), expected_second)


@pytest.mark.parametrize('seed', [11, None])
def test_seeded_cpu_generator_reader_returns_state_after_building(seed):
    """
    The yielded function, called inside the block, returns the CPU generator's state then as a numpy uint8 array (as the
    Composer keeps it): setting it reproduces the next draws.
    """
    from piano.core.random_state import seeded_cpu_generator

    torch.manual_seed(5)
    with seeded_cpu_generator(seed) as read_state:
        torch.nn.Linear(6, 3)  # draws initial weights, as building a network does
        state = read_state()
        assert isinstance(state, np.ndarray) and state.dtype == np.uint8
        assert np.array_equal(state, torch.random.get_rng_state().numpy())
        next_draws = torch.rand(4)

    generator = torch.Generator()
    generator.set_state(torch.from_numpy(state))
    assert torch.equal(torch.rand(4, generator=generator), next_draws)


# exact_random_state


def exact_build_state():
    """A CPU generator state as prepare_model keeps it in exact mode: a numpy copy, after some draws from seed 3."""
    generator = torch.Generator().manual_seed(3)
    torch.rand(10, generator=generator)
    return generator.get_state().numpy()


def test_exact_random_state_starts_from_given_cpu_state():
    """Inside, the CPU generator is in the given state; on exit the caller's state is back."""
    from piano.core.random_state import exact_random_state

    rng_state = exact_build_state()
    generator = torch.Generator()
    generator.set_state(torch.from_numpy(rng_state.copy()))
    expected = torch.rand(4, generator=generator)

    torch.manual_seed(5)
    caller_state = torch.random.get_rng_state()
    with exact_random_state(rng_state, 0, 'cpu'):
        assert torch.equal(torch.rand(4), expected)
    assert torch.equal(torch.random.get_rng_state(), caller_state)


def test_exact_random_state_is_repeatable():
    from piano.core.random_state import exact_random_state

    rng_state = exact_build_state()
    with exact_random_state(rng_state, 0, 'cpu'):
        first = torch.rand(4)
    with exact_random_state(rng_state, 0, 'cpu'):
        second = torch.rand(4)
    assert torch.equal(first, second)


@needs_cuda
def test_exact_random_state_seeds_cuda_device(restore_cuda_random_state):
    """On a CUDA device, its generator is seeded with the seed inside and restored on exit."""
    from piano.core.random_state import exact_random_state

    expected = torch.rand(4, device='cuda', generator=torch.Generator(device='cuda').manual_seed(17))
    torch.cuda.manual_seed(5)
    caller_state = torch.cuda.get_rng_state()
    with exact_random_state(exact_build_state(), 17, 'cuda:0'):
        assert torch.equal(torch.rand(4, device='cuda'), expected)
    assert torch.equal(torch.cuda.get_rng_state(), caller_state)


# The Composer on top of these functions: set_determinism's return value and the seeded build


def make_adata():
    """200 cells, 30 genes of Poisson counts and a two-value batch column."""
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], 200))}, index=[str(i) for i in range(200)])
    adata = ad.AnnData(X=rng.poisson(1.0, size=(200, 30)).astype(np.float32), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(30)]
    return adata


def make_composer(tmp_path, deterministic, random_seed, model='ksi-psi'):
    """A small CPU Composer; model is 'ksi-psi' (PIANO mode) or 'scvi' (scVI mode, batch_key 'batch')."""
    model_kwargs = (dict(mode='scvi', batch_key='batch') if model == 'scvi'
                    else dict(categorical_covariate_keys=['batch']))
    return Composer(
        make_adata(), memory_mode='CPU', compile_model=False, max_epochs=1, batch_size=64, early_stopping=False,
        deterministic=deterministic, random_seed=random_seed, outdir=str(tmp_path), **model_kwargs,
    )


def training_settings(deterministic, random_seed):
    """Return the training settings of a model with deterministic and random_seed, from build_config."""
    from piano.core.config import build_config
    config, _ = build_config(200, **config_arguments(deterministic=deterministic, random_seed=random_seed))
    return config.training


@pytest.mark.parametrize('random_seed', [3, None])
@pytest.mark.parametrize('deterministic', [True, False])
def test_loader_seeding_of_the_training_settings(deterministic, random_seed):
    """
    (None, None) without determinism; else seed_worker and a loader generator seeded with random_seed (or torch's
    default).
    """
    from piano.core.trainer import loader_seeding
    worker_init, generator = loader_seeding(training_settings(deterministic, random_seed))

    if not deterministic:
        assert (worker_init, generator) == (None, None)
        return
    assert callable(worker_init)
    oracle = torch.Generator() if random_seed is None else torch.Generator().manual_seed(random_seed)
    assert torch.equal(torch.randperm(50, generator=generator), torch.randperm(50, generator=oracle))


@pytest.mark.parametrize('deterministic', [True, False])
def test_composer_set_determinism_stores_and_seeds(restore_determinism_flags, tmp_path, deterministic):
    """Given arguments are stored, and the seed reseeds Python, numpy and torch with or without determinism."""
    pianist = make_composer(tmp_path, deterministic=True, random_seed=None)
    pianist.set_determinism(deterministic=deterministic, random_seed=4)
    assert pianist.random_seed == 4
    assert pianist.deterministic is deterministic
    draws = draw_python_numpy_torch()

    seed_python_numpy_torch(4)
    assert_same_draws(draws, draw_python_numpy_torch())


def test_worker_init_fn_pickles():
    """
    The DataLoader's worker_init_fn survives a pickle round trip, as DataLoader workers need under the spawn and
    forkserver start methods.
    """
    from piano.core.trainer import loader_seeding
    worker_init, _ = loader_seeding(training_settings(True, 3))
    assert pickle.loads(pickle.dumps(worker_init)) is worker_init


def prepare_data(pianist):
    pianist.initialize_features()
    pianist.prepare_data()


def built_weights(pianist):
    """A copy of the weights of the model prepare_model builds."""
    return {name: value.clone() for (name, value) in pianist.prepare_model().state_dict().items()}


@pytest.mark.parametrize('model', ['ksi-psi', 'scvi'])
def test_composer_seeded_initial_weights_match_seeding_the_cpu_generator(restore_determinism_flags, tmp_path, model):
    """random_seed=3 builds the same initial weights as no random_seed right after torch.manual_seed(3)."""
    pianist = make_composer(tmp_path, deterministic=False, random_seed=3, model=model)
    prepare_data(pianist)
    seeded = built_weights(pianist)

    pianist = make_composer(tmp_path, deterministic=False, random_seed=None, model=model)
    prepare_data(pianist)
    torch.manual_seed(3)
    unseeded = built_weights(pianist)

    assert seeded.keys() == unseeded.keys()
    for name in seeded:
        assert torch.equal(seeded[name], unseeded[name]), f'{name} differs'
