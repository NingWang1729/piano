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
import random
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix, issparse

import piano

N_CELLS = 200
N_GENES = 40
SEED = 3
# A small network shared by scvi-tools and PIANO (the keyword names are the same in both)
NETWORK = {'n_hidden': 16, 'n_latent': 4, 'n_layers': 2, 'dropout_rate': 0.1}
# scvi-tools' own default network, which PIANO's SCVI takes only when given
SCVI_TOOLS_NETWORK = {'n_layers': 1, 'n_hidden': 128, 'n_latent': 10}
# A few epochs on the CPU; 200 cells give scvi-tools' split 180 training cells (batches of 64, 64 and 52) and 20
# validation cells
TRAIN = {'max_epochs': 3, 'batch_size': 64, 'accelerator': 'cpu'}

# The migration guide's worked example (4 x 512 network, 32 latent dimensions, up to 2048 epochs), shrunk: a small
# network and a few epochs, with early stopping and the example's batch size
SWAP_EXAMPLE_MODEL = {'n_layers': 2, 'n_hidden': 16, 'n_latent': 4, 'gene_likelihood': 'zinb'}
SWAP_EXAMPLE_TRAIN = {'max_epochs': 4, 'batch_size': 128, 'early_stopping': True}

# Per-epoch metrics in scvi-tools' history: training metrics always, validation metrics with early stopping
TRAINING_METRICS = {'train_loss', 'elbo_train', 'reconstruction_loss_train', 'kl_local_train', 'kl_global_train'}
VALIDATION_METRICS = {'validation_loss', 'elbo_validation', 'reconstruction_loss_validation', 'kl_local_validation',
                      'kl_global_validation'}

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
NO_GPU = pytest.mark.skipif(torch.cuda.is_available(), reason='checks the behavior without a GPU')
TF32_GPU = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
                              reason='needs a GPU with TF32 matrix products (compute capability 8 or more)')

# Environment variables scvi.settings.seed sets (Lightning's seed records, JAX's flags)
SCVI_TOOLS_ENVIRONMENT = ('PL_GLOBAL_SEED', 'PL_SEED_WORKERS', 'XLA_FLAGS')


@pytest.fixture(autouse=True)
def restore_process_settings():
    """
    Undo the process-wide settings scvi.settings.seed, scvi-tools' training and PIANO's deterministic or exact training
    change, so later tests do not see them.
    """
    cudnn_flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    algorithms, precision = torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision()
    environment = {key: os.environ.get(key) for key in SCVI_TOOLS_ENVIRONMENT}
    yield
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_flags
    torch.use_deterministic_algorithms(algorithms)
    torch.set_float32_matmul_precision(precision)
    for key, value in environment.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(autouse=True)
def restore_piano_seed():
    """Put piano.settings.seed back after each test, since the tests set it."""
    # Read without failing, so that without piano.settings the tests themselves fail on it, not this fixture
    settings = getattr(piano, 'settings', None)
    seed = getattr(settings, 'seed', None)
    yield
    if settings is not None:
        settings.seed = seed


# ---------------------------------------------------------------------------
# Helpers: small counts, scvi-tools' SCVI trained on them (only the reference), and PIANO's SCVI
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS, seed=0, n_genes=N_GENES):
    """
    Poisson counts in X with a batch column (a pandas Categorical whose category order is not sorted and which has an
    unused category), a donor column of strings, a cell type column, a continuous covariate and size factors.
    """
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.0, size=(n_cells, n_genes)).astype(np.float32)
    obs = pd.DataFrame(
        {
            'batch': pd.Categorical(rng.choice(['b', 'a'], n_cells), categories=['b', 'a', 'unused']),
            'donor': rng.choice(['d2', 'd1', 'd3'], n_cells),
            'cell_type': rng.choice(['neuron', 'glia'], n_cells),
            'depth': rng.normal(size=n_cells),
            'size_factor': counts.sum(axis=1) / counts.sum(axis=1).mean(),
        },
        index=[f'cell_{seed}_{i}' for i in range(n_cells)],
    )
    adata = ad.AnnData(X=csr_matrix(counts), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(n_genes)]
    return adata


def make_adata_with_counts_layer(n_cells=N_CELLS, seed=0):
    """make_adata()'s counts in layers['counts'] and non-integer values (log counts) in X, as after normalization."""
    adata = make_adata(n_cells, seed)
    adata.layers['counts'] = adata.X.copy()
    adata.X = csr_matrix(np.log1p(adata.X.toarray()))
    return adata


def scvi_model_class():
    """
    piano.model.SCVI, imported here rather than at the top of the module, so that the scvi-tools reference helpers and
    the other tests still run (and fail one by one) where piano.model does not exist.
    """
    import piano.model
    return piano.model.SCVI


def make_model(adata=None, seed=SEED, **kwargs):
    """piano.model.SCVI with the small network on make_adata(), seeded through piano.settings.seed."""
    piano.settings.seed = seed
    # No compilation, which takes longer than these tiny trainings (exact mode accepts compile_model=False)
    kwargs = {'batch_key': 'batch', 'compile_model': False, **NETWORK, **kwargs}
    return scvi_model_class()(make_adata() if adata is None else adata, **kwargs)


def train_scvi_tools(adata, setup_kwargs, model_kwargs, train_kwargs):
    """scvi-tools' SCVI seeded with SEED and trained (scvi-tools is only the reference here; skipped without it)."""
    scvi = pytest.importorskip('scvi')
    scvi.settings.seed = SEED
    adata = adata.copy()  # setup_anndata adds its fields to the AnnData
    scvi.model.SCVI.setup_anndata(adata, **setup_kwargs)
    model = scvi.model.SCVI(adata, **model_kwargs)
    model.train(enable_progress_bar=False, **train_kwargs)
    return model


def train_piano(adata, model_kwargs, train_kwargs):
    """piano.model.SCVI seeded with SEED through piano.settings.seed and trained, as a user script would."""
    piano.settings.seed = SEED
    model = scvi_model_class()(adata, **model_kwargs)
    model.train(**train_kwargs)
    return model


def assert_same_history(history, expected):
    """
    The same type as scvi-tools' history (a dict of one-column DataFrames indexed by epoch, named as the metric) with
    the same values, its kl_weight entry (the KL weight logged every 10 training steps) included. scvi-tools keeps the
    values as Python floats in object columns, so they are compared as float64.
    """
    assert isinstance(history, dict)
    assert set(history) == set(expected)
    for key, frame in expected.items():
        assert isinstance(history[key], pd.DataFrame), key
        pd.testing.assert_frame_equal(history[key].astype(np.float64), frame.astype(np.float64), check_exact=True)


def cuda_random_states():
    """Every CUDA device's generator state."""
    return [torch.cuda.get_rng_state(i) for i in range(torch.cuda.device_count())]


def assert_same_as_scvi_tools(model, reference):
    """Latent, per-epoch history and training/validation split bit-identical to scvi-tools'."""
    assert np.array_equal(model.get_latent_representation(), reference.get_latent_representation())
    assert_same_history(model.history, reference.history)
    assert np.array_equal(model.train_indices, reference.train_indices)
    assert np.array_equal(model.validation_indices, reference.validation_indices)


# ---------------------------------------------------------------------------
# The migration guide's worked example: scvi-tools' script with piano.model.SCVI, setup_anndata's arguments in the
# constructor
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('accelerator', ['cpu', pytest.param('gpu', marks=GPU)])
def test_swap_example_in_exact_mode_equals_scvi_tools(tmp_path, monkeypatch, accelerator):
    # scvi-tools may write logs to the working directory, so it runs in tmp_path
    monkeypatch.chdir(tmp_path)
    adata = make_adata_with_counts_layer()
    reference = train_scvi_tools(adata, {'layer': 'counts', 'batch_key': 'batch'}, SWAP_EXAMPLE_MODEL,
                                 {**SWAP_EXAMPLE_TRAIN, 'accelerator': accelerator, 'devices': 1})
    model = train_piano(adata, {'layer': 'counts', 'batch_key': 'batch', 'exact': True, **SWAP_EXAMPLE_MODEL},
                        {**SWAP_EXAMPLE_TRAIN, 'accelerator': accelerator})
    assert_same_as_scvi_tools(model, reference)
    assert 'elbo_validation' in model.history  # Early stopping scores the validation cells every epoch


def test_swap_example_in_fast_mode_runs_end_to_end(tmp_path, monkeypatch):
    # The example as a user would run it, with every other setting at its default (accelerator='auto' may warn here)
    monkeypatch.chdir(tmp_path)
    piano.settings.seed = 0
    model = scvi_model_class()(make_adata_with_counts_layer(), layer='counts', batch_key='batch', **SWAP_EXAMPLE_MODEL)
    model.train(**SWAP_EXAMPLE_TRAIN)
    latent = model.get_latent_representation()
    assert latent.shape == (N_CELLS, SWAP_EXAMPLE_MODEL['n_latent']) and np.isfinite(latent).all()
    assert model.is_trained
    assert set(model.history) - {'kl_weight'} == TRAINING_METRICS | VALIDATION_METRICS


# ---------------------------------------------------------------------------
# Defaults: scvi-tools' (ZINB, dispersion 'gene', batches of 128, lr 1e-3, KL warm-up over 400 epochs, no early
# stopping, its epochs heuristic, FP32 matrix products) except the network, 3 layers of 256 units and 32 latent
# dimensions
# ---------------------------------------------------------------------------
def test_defaults_with_scvi_tools_network_equal_scvi_tools_defaults(tmp_path, monkeypatch):
    # Only the network and the number of epochs are given: every other setting is each package's default, and the KL
    # weight of these first epochs comes from the 400-epoch warm-up
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, {}, {'max_epochs': 3, 'accelerator': 'cpu'})
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **SCVI_TOOLS_NETWORK},
                        {'max_epochs': 3, 'accelerator': 'cpu'})
    assert_same_as_scvi_tools(model, reference)
    assert 'elbo_validation' not in model.history  # No early stopping, so no validation


@pytest.mark.parametrize('gene_likelihood, dispersion', [('nb', 'gene'), ('zinb', 'gene-batch'), ('nb', 'gene-batch')])
def test_other_likelihoods_and_dispersions_train_as_in_scvi_tools(tmp_path, monkeypatch, gene_likelihood, dispersion):
    # The supported combinations other than the defaults (ZINB, 'gene'), so neither keyword can be ignored
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    model_kwargs = {'gene_likelihood': gene_likelihood, 'dispersion': dispersion, **NETWORK}
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, model_kwargs, TRAIN)
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **model_kwargs}, TRAIN)
    assert_same_as_scvi_tools(model, reference)


def test_covariates_train_as_in_scvi_tools(tmp_path, monkeypatch):
    # A categorical and a continuous covariate on both sides; without them PIANO trains another model, so they are used
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    covariates = {'categorical_covariate_keys': ['donor'], 'continuous_covariate_keys': ['depth']}
    reference = train_scvi_tools(adata, {'batch_key': 'batch', **covariates}, NETWORK, TRAIN)
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **covariates, **NETWORK}, TRAIN)
    assert_same_as_scvi_tools(model, reference)
    without_covariates = train_piano(adata, {'batch_key': 'batch', 'exact': True, **NETWORK}, TRAIN)
    assert not np.array_equal(without_covariates.get_latent_representation(), model.get_latent_representation())


def test_default_network_is_three_layers_of_256_units_with_32_latent_dimensions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, {'n_layers': 3, 'n_hidden': 256, 'n_latent': 32},
                                 {'max_epochs': 1, 'accelerator': 'cpu'})
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True}, {'max_epochs': 1, 'accelerator': 'cpu'})
    assert model.get_latent_representation().shape == (N_CELLS, 32)
    assert_same_as_scvi_tools(model, reference)


def test_default_max_epochs_follow_scvi_tools_heuristic(tmp_path, monkeypatch):
    # scvi-tools picks the number of epochs from the number of cells, fewer above 20,000 cells: 30,000 cells tell a
    # fixed 400 apart, and counting all cells (267 epochs) apart from counting the 27,000 training cells (296). Counted
    # in each history; cheap with 5 genes, a tiny network and one batch of all training cells per epoch, and in fast
    # mode for PIANO, since the count does not depend on the mode
    monkeypatch.chdir(tmp_path)
    adata = make_adata(n_cells=30_000, n_genes=5)
    tiny_network = {'n_layers': 1, 'n_hidden': 4, 'n_latent': 2}
    one_batch = {'batch_size': 27_000, 'accelerator': 'cpu'}
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, tiny_network, one_batch)
    model = train_piano(adata, {'batch_key': 'batch', 'compile_model': False, **tiny_network}, one_batch)
    assert len(model.history['train_loss']) == len(reference.history['train_loss'])


@TF32_GPU
def test_default_matmul_precision_is_fp32(tmp_path, monkeypatch):
    # Matrix products in full FP32 ('highest'), as scvi-tools trains, not TF32 ('high'): on a GPU with TF32 the default
    # trains exactly as 'highest' and differently from 'high' (on the CPU both are FP32, so nothing to see there; exact
    # mode always uses FP32, so this checks fast mode)
    monkeypatch.chdir(tmp_path)
    latents = {}
    for precision in ('default', 'highest', 'high'):
        precision_kwargs = {} if precision == 'default' else {'matmul_precision': precision}
        model = make_model(deterministic=True, **precision_kwargs)
        model.train(max_epochs=1, batch_size=64, accelerator='gpu')
        latents[precision] = model.get_latent_representation()
    assert np.array_equal(latents['default'], latents['highest'])
    assert not np.array_equal(latents['default'], latents['high'])


# ---------------------------------------------------------------------------
# scvi-tools options PIANO does not have: labels_key has no effect (warning); the others raise, naming the option
# ---------------------------------------------------------------------------
def test_labels_key_warns_and_has_no_effect(tmp_path, monkeypatch):
    # The same seed with and without labels_key trains the same model (exact mode, so bit for bit)
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match='labels_key'):
        with_labels = make_model(labels_key='cell_type', exact=True)
    without_labels = make_model(exact=True)
    for model in (with_labels, without_labels):
        model.train(**TRAIN)
    assert np.array_equal(with_labels.get_latent_representation(), without_labels.get_latent_representation())


@pytest.mark.parametrize('kwargs, name', [
    ({'size_factor_key': 'size_factor'}, 'size_factor_key'),
    ({'use_observed_lib_size': False}, 'use_observed_lib_size'),
    ({'latent_distribution': 'ln'}, 'latent_distribution'),
    ({'dispersion': 'gene-label'}, 'dispersion'),
    ({'dispersion': 'gene-cell'}, 'dispersion'),
    ({'gene_likelihood': 'poisson'}, 'gene_likelihood'),
    ({'gene_likelihood': 'normal'}, 'gene_likelihood'),
])
def test_unsupported_model_options_raise_at_construction(kwargs, name):
    with pytest.raises(NotImplementedError, match=name):
        make_model(**kwargs)


@pytest.mark.parametrize('dispersion', ['bogus', 5])
def test_unknown_dispersion_raises_naming_the_dispersions(dispersion):
    # Coverage: guards the move of the dispersion values into the settings
    with pytest.raises(ValueError, match=r"dispersion must be one of \('gene-batch', 'gene'\)"):
        make_model(dispersion=dispersion)


@pytest.mark.parametrize('kwargs, name', [
    ({'validation_size': 0.1}, 'validation_size'),
    ({'shuffle_set_split': False}, 'shuffle_set_split'),
    ({'load_sparse_tensor': True}, 'load_sparse_tensor'),
    ({'datasplitter_kwargs': {'drop_last': True}}, 'datasplitter_kwargs'),
    ({'datamodule': object()}, 'datamodule'),
    ({'plan_kwargs': {'n_steps_kl_warmup': 10}}, 'n_steps_kl_warmup'),
    ({'plan_kwargs': {'optimizer': 'AdamW'}}, 'optimizer'),
    ({'plan_kwargs': {'n_epochs_kl_warmup': None}}, 'n_epochs_kl_warmup'),  # Valid in scvi-tools, no setting here
    ({'gradient_clip_val': 1.0}, 'gradient_clip_val'),  # A trainer keyword PIANO does not have
    ({'early_stopping': True, 'early_stopping_monitor': 'elbo_train'}, 'early_stopping_monitor'),
])
def test_unsupported_train_options_raise_before_training(kwargs, name):
    model = make_model()
    with pytest.raises(NotImplementedError, match=name):
        model.train(**TRAIN, **kwargs)
    assert not model.is_trained


def test_supported_train_options_train_as_in_scvi_tools(tmp_path, monkeypatch):
    # Every training-plan and early-stopping keyword PIANO maps, each away from its default
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    train_kwargs = {
        **TRAIN, 'max_epochs': 10, 'early_stopping': True, 'early_stopping_patience': 2,
        'early_stopping_min_delta': 5.0, 'early_stopping_monitor': 'elbo_validation',
        'plan_kwargs': {'lr': 2e-3, 'weight_decay': 1e-4, 'n_epochs_kl_warmup': 2, 'max_kl_weight': 0.5,
                        'min_kl_weight': 0.1},
    }
    # A dropout rate away from its default too
    model_kwargs = {**NETWORK, 'dropout_rate': 0.2}
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, model_kwargs, train_kwargs)
    # A large min_delta makes scvi-tools stop early, so the stopping epoch is compared too
    assert len(reference.history['elbo_validation']) < train_kwargs['max_epochs']
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **model_kwargs}, train_kwargs)
    assert_same_as_scvi_tools(model, reference)


def test_default_early_stopping_trains_as_in_scvi_tools(tmp_path, monkeypatch):
    # early_stopping=True at its defaults (patience 45, min_delta 0 on the validation ELBO); a wider network than
    # NETWORK, with which scvi-tools stops well before 200 epochs on these cells
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    model_kwargs = {**NETWORK, 'n_hidden': 128}
    train_kwargs = {**TRAIN, 'max_epochs': 200, 'early_stopping': True}
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, model_kwargs, train_kwargs)
    assert len(reference.history['elbo_validation']) < train_kwargs['max_epochs']
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **model_kwargs}, train_kwargs)
    assert_same_as_scvi_tools(model, reference)


def test_has_no_setup_anndata():
    # setup_anndata's arguments go to the constructor; the class has no such method, so calling it fails as any
    # missing attribute does
    assert not hasattr(scvi_model_class(), 'setup_anndata')


# ---------------------------------------------------------------------------
# Devices: one CPU or one GPU
# ---------------------------------------------------------------------------
@NO_GPU
@pytest.mark.parametrize('accelerator', ['gpu', 'cuda'])
def test_gpu_accelerator_without_a_gpu_raises(accelerator):
    model = make_model()
    with pytest.raises(ValueError, match='accelerator'):
        model.train(**{**TRAIN, 'accelerator': accelerator})
    assert not model.is_trained


def test_device_before_training_is_the_cpu():
    # As scvi-tools reports: the model is built on the CPU, and nothing moves to a GPU before training
    assert torch.device(make_model().device) == torch.device('cpu')


@GPU
def test_cpu_accelerator_on_a_gpu_machine_trains_on_the_cpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = make_model()
    model.train(**TRAIN)
    assert model.is_trained and torch.device(model.device) == torch.device('cpu')


@GPU
def test_auto_accelerator_with_a_gpu_trains_on_the_first_gpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = make_model()
    model.train(max_epochs=1, batch_size=64)
    assert model.is_trained and torch.device(model.device) == torch.device('cuda:0')


@NO_GPU
def test_auto_accelerator_without_a_gpu_trains_on_the_cpu_with_a_warning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = make_model()
    with pytest.warns(UserWarning, match='(?i)cpu'):
        model.train(max_epochs=1, batch_size=64)
    assert model.is_trained and torch.device(model.device) == torch.device('cpu')


@GPU
@pytest.mark.parametrize('devices', [2, [0, 1], -1])
def test_several_gpus_raise(devices):
    model = make_model()
    with pytest.raises(NotImplementedError, match='devices'):
        model.train(**{**TRAIN, 'accelerator': 'gpu'}, devices=devices)


@pytest.mark.parametrize('devices', [2, [0, 1], -1])
def test_several_devices_on_the_cpu_raise(tmp_path, monkeypatch, devices):
    # Several devices or all of them (-1) raise whatever the accelerator
    monkeypatch.chdir(tmp_path)
    model = make_model()
    with pytest.raises(NotImplementedError, match='devices'):
        model.train(**TRAIN, devices=devices)
    assert not model.is_trained


@GPU
@pytest.mark.parametrize('devices', ['auto', 1, [0]])
def test_one_gpu_trains(tmp_path, monkeypatch, devices):
    # devices=1 asks for one device, as in scvi-tools; [0] names the first GPU
    monkeypatch.chdir(tmp_path)
    model = make_model()
    model.train(**{**TRAIN, 'accelerator': 'gpu'}, devices=devices)
    assert model.is_trained and torch.device(model.device) == torch.device('cuda:0')


def test_devices_zero_raises():
    # An integer is a number of devices, as in scvi-tools, so 0 asks for none; a GPU index is given as a list, [0]
    model = make_model()
    with pytest.raises(ValueError, match='devices'):
        model.train(**TRAIN, devices=0)
    assert not model.is_trained


@NO_GPU
def test_gpu_memory_mode_with_cpu_accelerator_raises():
    # An explicit GPU memory mode falls back to the CPU at construction without a GPU (with a warning), but
    # accelerator='cpu' never trains in a GPU memory mode
    with pytest.warns(UserWarning, match='needs a CUDA GPU'):
        model = make_model(memory_mode='GPU')
    with pytest.raises(ValueError, match='memory_mode'):
        model.train(**TRAIN)
    assert not model.is_trained


# ---------------------------------------------------------------------------
# Seeding: piano.settings.seed at construction, unless random_seed is given (piano.settings itself: test_settings.py)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('exact', [False, True])
def test_same_seed_gives_the_same_initial_model(exact):
    # The weights are drawn at construction, so the latents before training show them
    first = make_model(exact=exact).get_latent_representation()
    second = make_model(exact=exact).get_latent_representation()
    assert np.array_equal(first, second)


def test_random_seed_wins_over_the_seed_setting():
    from_setting = make_model(seed=7).get_latent_representation()
    explicit = make_model(seed=5, random_seed=7).get_latent_representation()
    other_seed = make_model(seed=5).get_latent_representation()
    assert np.array_equal(explicit, from_setting)
    assert not np.array_equal(explicit, other_seed)


@pytest.mark.parametrize('exact', [False, True])
def test_seed_setting_changed_after_construction_does_not_change_training(tmp_path, monkeypatch, exact):
    # Two models built with the same seed; before the second trains, another model is built with seed 7, then
    # piano.settings.seed changes to 9 and torch's global generator is reseeded (unlike scvi-tools, whose seed setting
    # reseeds the global generators that training then draws from)
    monkeypatch.chdir(tmp_path)
    unchanged, changed = make_model(exact=exact), make_model(exact=exact)
    unchanged.train(**TRAIN)
    make_model(seed=7, exact=exact)
    piano.settings.seed = 9
    torch.manual_seed(123)
    changed.train(**TRAIN)
    assert np.array_equal(unchanged.get_latent_representation(), changed.get_latent_representation())


def global_random_states():
    """
    The states of Python's random, numpy's legacy generator, torch's CPU generator and its CUDA generators (if any),
    comparable with ==.
    """
    cuda_states = [state.tolist() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    return random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist(), cuda_states


def make_piano_model():
    """piano.model.PIANO with the small network on make_adata(), the batch as its categorical covariate."""
    import piano.model  # Here, as in scvi_model_class
    return piano.model.PIANO(make_adata(), categorical_covariate_keys=['batch'], compile_model=False, **NETWORK)


# The models whose construction and training are checked: SCVI fast and exact, and PIANO
GENERATOR_MODELS = {
    'fast': lambda: make_model(exact=False),
    'exact': lambda: make_model(exact=True),
    'piano': make_piano_model,
}


@pytest.mark.parametrize('accelerator', ['cpu', pytest.param('gpu', marks=GPU)])
@pytest.mark.parametrize('model_name', list(GENERATOR_MODELS))
def test_construction_and_training_leave_the_global_generators_unchanged(tmp_path, monkeypatch, model_name,
                                                                         accelerator):
    # Training reseeds them from the model's seed, which must not reach the caller, on the CPU or a GPU
    monkeypatch.chdir(tmp_path)
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    before = global_random_states()
    model = GENERATOR_MODELS[model_name]()
    model.train(**{**TRAIN, 'accelerator': accelerator})
    assert global_random_states() == before


# ---------------------------------------------------------------------------
# Side effects: no files unless asked for, and the AnnData left as it was
# ---------------------------------------------------------------------------
def paths_under(directory):
    """Every file and folder under directory, relative to it."""
    return {os.path.relpath(os.path.join(root, name), directory)
            for root, folders, files in os.walk(directory) for name in folders + files}


@pytest.mark.parametrize('exact', [False, True])
def test_writes_no_files(tmp_path, monkeypatch, exact):
    # The working directory, where checkpoints, logs or results would land by default, is tmp_path; scvi-tools does not
    # run in this test, so any file there is PIANO's
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    model = make_model(adata, exact=exact)
    model.train(**TRAIN, early_stopping=True)
    model.get_latent_representation()
    assert paths_under(tmp_path) == set()


def test_checkpoint_dir_holds_the_checkpoint_files(tmp_path, monkeypatch):
    # Everything written goes under checkpoint_dir: the last epoch's weights, the model checkpoint, the genes, and the
    # weights after each epoch in checkpoint_epochs
    monkeypatch.chdir(tmp_path)
    model = make_model()
    model.train(**TRAIN, checkpoint_dir=str(tmp_path / 'run'), checkpoint_epochs=[1])
    written = paths_under(tmp_path)
    outside = [path for path in written if path != 'run' and not path.startswith('run' + os.sep)]
    assert not outside
    # In checkpoint_dir itself; model_best.pt may be there too, next to the weights of checkpoint_epochs
    names = {os.path.join('run', name)
             for name in ('model_last.pt', 'model_checkpoint.pt', 'var_names.csv', 'model_epochs=1.pt')}
    assert names <= written


@pytest.mark.parametrize('genes', ['reordered', 'extra'])
def test_query_with_other_genes_warns_through_the_model(genes):
    # The model prints no notes, but its warnings still reach the caller: a query whose genes are in
    # another order, or include extra genes, warns that only the model's genes are used
    model = make_model()
    if genes == 'reordered':
        query = make_adata(n_cells=50, seed=1)
        query = query[:, query.var_names[::-1]].copy()
    else:
        query = make_adata(n_cells=50, seed=1, n_genes=N_GENES + 5)
    with pytest.warns(UserWarning, match="only the model's genes"):
        latent = model.get_latent_representation(adata=query)
    assert latent.shape == (50, NETWORK['n_latent'])


def test_default_fast_model_leaves_deterministic_algorithms_off(tmp_path, monkeypatch):
    # deterministic=False unless exact: torch's process-wide setting stays as the caller had it
    monkeypatch.chdir(tmp_path)
    torch.use_deterministic_algorithms(False)
    model = make_model()
    model.train(**TRAIN)
    model.get_latent_representation()
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize('deterministic', [False, True])
def test_exact_training_sets_the_determinism_flags(tmp_path, monkeypatch, deterministic):
    # train() sets torch's process-wide determinism flags from deterministic in every mode, also in exact mode, whose
    # training never reseeds and runs under scvi-tools' own flags (the caller's are put back when it ends); creation
    # leaves them as they were. The cuBLAS variable deterministic=True may set is restored by monkeypatch
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    model = make_model(exact=True, deterministic=deterministic)
    torch.use_deterministic_algorithms(not deterministic)
    torch.backends.cudnn.deterministic = not deterministic
    model.train(**TRAIN)
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert torch.backends.cudnn.deterministic == deterministic


def test_checkpoint_epochs_without_checkpoint_dir_raise(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = make_model()
    with pytest.raises(ValueError, match='checkpoint_dir'):
        model.train(**TRAIN, checkpoint_epochs=[1])


def make_anndata_with_every_field():
    """make_adata_with_counts_layer() with entries in var, uns, obsm, varm and obsp as well."""
    adata = make_adata_with_counts_layer()
    rng = np.random.default_rng(1)
    adata.var['symbol'] = pd.Categorical([f'symbol_{i % 7}' for i in range(N_GENES)])
    adata.uns['source'] = {'name': 'simulated', 'version': 1}
    adata.obsm['X_pca'] = rng.normal(size=(N_CELLS, 3)).astype(np.float32)
    adata.varm['loadings'] = rng.normal(size=(N_GENES, 3))
    adata.obsp['connectivities'] = csr_matrix(np.eye(N_CELLS, dtype=np.float32))
    return adata


def assert_same_matrix(matrix, expected):
    """Same type, dtype, shape and values (sparse or dense)."""
    assert type(matrix) is type(expected) and matrix.dtype == expected.dtype and matrix.shape == expected.shape
    if issparse(expected):
        matrix, expected = matrix.toarray(), expected.toarray()
    assert np.array_equal(matrix, expected)


def assert_same_anndata(adata, expected):
    """Every field as in expected, with no keys added: column dtypes and categories (in their order) included."""
    assert_same_matrix(adata.X, expected.X)
    pd.testing.assert_frame_equal(adata.obs, expected.obs, check_exact=True)
    pd.testing.assert_frame_equal(adata.var, expected.var, check_exact=True)
    assert adata.uns == expected.uns
    for field in ('layers', 'obsm', 'varm', 'obsp', 'varp'):
        mapping, expected_mapping = getattr(adata, field), getattr(expected, field)
        assert set(mapping) == set(expected_mapping), field
        for key in expected_mapping:
            assert_same_matrix(mapping[key], expected_mapping[key])


@pytest.mark.parametrize('exact', [False, True])
def test_anndata_is_unchanged_by_construction_and_training(tmp_path, monkeypatch, exact):
    # Every setup key in use: the counts layer, the batch, a categorical and a continuous covariate
    monkeypatch.chdir(tmp_path)
    adata = make_anndata_with_every_field()
    expected = adata.copy()
    model = make_model(adata, exact=exact, layer='counts', categorical_covariate_keys=['donor'],
                       continuous_covariate_keys=['depth'])
    assert_same_anndata(adata, expected)
    model.train(**TRAIN)
    model.get_latent_representation()
    assert_same_anndata(adata, expected)


# ---------------------------------------------------------------------------
# get_latent_representation
# ---------------------------------------------------------------------------
def test_latent_representation_before_training():
    # Unlike scvi-tools, which refuses an untrained model: the weights exist from construction, and no warning says
    # they are untrained
    model = make_model()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always')
        latent = model.get_latent_representation()
    assert [str(record.message) for record in records] == []
    assert latent.shape == (N_CELLS, NETWORK['n_latent']) and latent.dtype == np.float32
    assert np.isfinite(latent).all()


def test_indices_select_rows_in_the_order_given():
    # Not sorted, as scvi-tools keeps the order given; close rather than equal, as the rows go through the network in
    # other minibatches
    model = make_model()
    latent = model.get_latent_representation()
    indices = np.array([17, 0, 5, 199])
    np.testing.assert_allclose(model.get_latent_representation(indices=indices), latent[indices], rtol=1e-6, atol=1e-6)


def test_batch_size_does_not_change_the_latent():
    model = make_model()
    np.testing.assert_allclose(model.get_latent_representation(batch_size=16), model.get_latent_representation(),
                               rtol=1e-6, atol=1e-6)


def test_several_anndatas_give_latents_in_the_order_given():
    # Training cells of several AnnDatas with the same genes, concatenated in the order of the list
    adatas = [make_adata(n_cells=120, seed=1), make_adata(n_cells=80, seed=2)]
    model = make_model(adatas)
    expected = np.vstack([model.get_latent_representation(adata=adata) for adata in adatas])
    np.testing.assert_allclose(model.get_latent_representation(), expected, rtol=1e-6, atol=1e-6)


def test_several_anndatas_with_different_genes_raise():
    other_genes = make_adata(n_cells=80, seed=2)
    other_genes.var_names = [f'other_gene_{i}' for i in range(N_GENES)]
    with pytest.raises(ValueError, match='gene'):
        make_model([make_adata(n_cells=120, seed=1), other_genes])


def test_exact_mode_with_several_anndatas_raises():
    # scvi-tools trains on one AnnData; exact mode raises a ValueError for several
    with pytest.raises(ValueError, match='one AnnData'):
        make_model([make_adata(n_cells=120, seed=1), make_adata(n_cells=80, seed=2)], exact=True)


def test_latent_representation_of_another_anndata():
    # A copy of the training cells in a new AnnData gives their latents; new cells give one row each
    model = make_model()
    np.testing.assert_allclose(model.get_latent_representation(adata=make_adata()), model.get_latent_representation(),
                               rtol=1e-6, atol=1e-6)
    latent = model.get_latent_representation(adata=make_adata(n_cells=50, seed=1))
    assert latent.shape == (50, NETWORK['n_latent']) and np.isfinite(latent).all()


N_DRAWS = 100


def assert_draws_from_the_posterior(model, **options):
    """
    give_mean=False as observed in scvi-tools: each call draws the latent from the posterior, so a draw differs from the
    posterior mean and from the next draw, and the average of many draws approaches the mean.
    """
    torch.manual_seed(0)  # Reproducible draws where they come from torch's global generator
    mean = model.get_latent_representation()
    draws = np.stack([model.get_latent_representation(**options) for _ in range(N_DRAWS)])
    assert draws.shape == (N_DRAWS, *mean.shape) and draws.dtype == mean.dtype
    assert not np.array_equal(draws[0], mean) and not np.array_equal(draws[0], draws[1])
    # Every cell's and dimension's average draw lies within 6 standard errors of its mean
    standard_error = draws.std(axis=0) / np.sqrt(N_DRAWS)
    assert (np.abs(draws.mean(axis=0) - mean) < 6 * standard_error).all()


def test_one_sample_draws_from_the_posterior_as_in_scvi_tools(tmp_path, monkeypatch):
    # scvi-tools first, to show the behavior PIANO copies (it only embeds trained models, so both train one epoch)
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    one_epoch = {**TRAIN, 'max_epochs': 1}
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, NETWORK, one_epoch)
    assert_draws_from_the_posterior(reference, give_mean=False)
    candidate = train_piano(adata, {'batch_key': 'batch', 'compile_model': False, **NETWORK},
                            one_epoch)
    assert_draws_from_the_posterior(candidate, mc_samples=1)


def test_return_dist_raises():
    with pytest.raises(NotImplementedError, match='return_dist'):
        make_model().get_latent_representation(return_dist=True)


# ---------------------------------------------------------------------------
# Properties: adata, is_trained, history and the training/validation split, as in scvi-tools
# ---------------------------------------------------------------------------
def test_properties_before_and_after_training(tmp_path, monkeypatch):
    # Before training, scvi-tools has no history and no split (None for each)
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    model = make_model(adata)
    assert model.adata is adata and not model.is_trained
    assert model.history is None and model.train_indices is None and model.validation_indices is None

    # scvi-tools' split: 90% of the 200 cells train (batches of 128 and 52), the other 20 are validation cells
    model.train(max_epochs=2, batch_size=128, accelerator='cpu')
    assert model.adata is adata and model.is_trained
    training_cells, validation_cells = np.asarray(model.train_indices), np.asarray(model.validation_indices)
    assert (len(training_cells), len(validation_cells)) == (180, 20)
    assert set(training_cells).isdisjoint(validation_cells)
    assert set(training_cells) | set(validation_cells) == set(range(N_CELLS))

    # Without early stopping, the history holds the training metrics, one row per epoch
    assert isinstance(model.history, dict) and set(model.history) - {'kl_weight'} == TRAINING_METRICS
    assert all(isinstance(frame, pd.DataFrame) and len(frame) == 2 for frame in model.history.values())


@pytest.mark.parametrize('max_epochs, batch_size', [(3, 64), (4, 64), (2, 8)])
def test_history_has_kl_weight_as_scvi_tools(tmp_path, monkeypatch, max_epochs, batch_size):
    # scvi-tools logs the KL weight every 10 training steps: 3 epochs of 3 batches have none, 4 epochs have one, and
    # epochs of 23 batches have one row each
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    train_kwargs = {**TRAIN, 'max_epochs': max_epochs, 'batch_size': batch_size}
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, NETWORK, train_kwargs)
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **NETWORK}, train_kwargs)
    assert set(model.history) == set(reference.history)
    if 'kl_weight' in reference.history:
        pd.testing.assert_frame_equal(model.history['kl_weight'].astype(np.float64),
                                      reference.history['kl_weight'].astype(np.float64), check_exact=True)


# ---------------------------------------------------------------------------
# Setup keys in exact mode: counts from a layer, and no batch key
# ---------------------------------------------------------------------------
def test_counts_layer_trains_as_scvi_tools_on_counts_in_x(tmp_path, monkeypatch):
    # X holds log counts in PIANO's AnnData, so the same model means the counts were read from the layer
    monkeypatch.chdir(tmp_path)
    reference = train_scvi_tools(make_adata(), {'batch_key': 'batch'}, NETWORK, TRAIN)
    model = train_piano(make_adata_with_counts_layer(), {'layer': 'counts', 'batch_key': 'batch', 'exact': True,
                                                         **NETWORK}, TRAIN)
    assert_same_as_scvi_tools(model, reference)


def test_no_batch_key_trains_as_scvi_tools_without_one(tmp_path, monkeypatch):
    # One batch for all cells, batch_key's default in both
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    reference = train_scvi_tools(adata, {}, NETWORK, TRAIN)
    model = train_piano(adata, {'exact': True, **NETWORK}, TRAIN)
    assert_same_as_scvi_tools(model, reference)


# ---------------------------------------------------------------------------
# PIANO's answers where scvi-tools has no counterpart or the plan chose a behavior
# ---------------------------------------------------------------------------
def test_list_of_anndatas_is_kept_as_given_and_indices_count_concatenated_rows():
    # adata is the list itself; indices count the rows of the AnnDatas one after the other
    adatas = [make_adata(n_cells=120, seed=1), make_adata(n_cells=80, seed=2)]
    model = make_model(adatas)
    assert model.adata is adatas
    second_anndata_latent = model.get_latent_representation(adata=adatas[1])
    np.testing.assert_allclose(model.get_latent_representation(indices=[120, 199]), second_anndata_latent[[0, 79]],
                               rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('exact', [False, True])
def test_second_train_call_trains_on_and_extends_the_history(tmp_path, monkeypatch, exact):
    # As in scvi-tools: a second call goes on from the trained weights, so two calls end elsewhere than one call, and
    # its epochs are appended to the history after the first call's (2 + 1 rows, epochs 0 to 2). A second call that
    # rebuilt the model would replay the seed and end where a fresh model trained one epoch does, so it is compared too
    monkeypatch.chdir(tmp_path)
    once, twice, fresh = make_model(exact=exact), make_model(exact=exact), make_model(exact=exact)
    fresh.train(**{**TRAIN, 'max_epochs': 1})
    once.train(**{**TRAIN, 'max_epochs': 2})
    twice.train(**{**TRAIN, 'max_epochs': 2})
    np.testing.assert_array_equal(twice.get_latent_representation(), once.get_latent_representation())
    first_history = twice.history
    twice.train(**{**TRAIN, 'max_epochs': 1})
    assert twice.is_trained
    assert not np.array_equal(twice.get_latent_representation(), once.get_latent_representation())
    assert not np.array_equal(twice.get_latent_representation(), fresh.get_latent_representation())
    history = twice.history
    assert set(history) == set(first_history) == TRAINING_METRICS
    for name, frame in history.items():
        assert list(frame.index) == [0, 1, 2]
        pd.testing.assert_frame_equal(frame.iloc[:2], first_history[name], check_exact=True)


def test_second_train_call_history_has_the_rows_of_scvi_tools(tmp_path, monkeypatch):
    # The same metrics and epoch index as scvi-tools after a call of 2 epochs and one of 1 with early stopping (whose
    # validation metrics scvi-tools does not add); the values differ, as the second call's random draws do
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, NETWORK, {**TRAIN, 'max_epochs': 2})
    second_call = {**TRAIN, 'max_epochs': 1, 'early_stopping': True}
    reference.train(enable_progress_bar=False, **second_call)
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **NETWORK}, {**TRAIN, 'max_epochs': 2})
    model.train(**second_call)
    expected = {name: list(frame.index) for name, frame in reference.history.items() if name != 'kl_weight'}
    assert {name: list(frame.index) for name, frame in model.history.items() if name != 'kl_weight'} == expected


def test_train_size_of_scvi_tools_split_is_accepted(tmp_path, monkeypatch):
    # Coverage: at 200 cells, scvi-tools' split trains on 180 cells whether train_size is None or 0.9 (at other cell
    # counts they can differ: see the edge cases below)
    monkeypatch.chdir(tmp_path)
    model = make_model()
    model.train(**TRAIN, train_size=0.9)
    assert len(model.train_indices) == 180


# ---------------------------------------------------------------------------
# train_size: scvi-tools' training fraction, None (its default split) or a number in (0, 1]. The expected numbers of
# training and validation cells were observed with scvi-tools 1.4.2: None trains on 90% of the cells and moves a last
# training minibatch of 1 or 2 cells to the validation cells; a number trains on ceil(train_size * n_cells) cells
# (float64 arithmetic) and moves none, 0.9 given explicitly included
# ---------------------------------------------------------------------------
def assert_split(model, n_training_cells, n_validation_cells, n_cells=N_CELLS):
    """The model's training and validation cells: these many, disjoint, and together every cell."""
    training_cells, validation_cells = np.asarray(model.train_indices), np.asarray(model.validation_indices)
    assert (len(training_cells), len(validation_cells)) == (n_training_cells, n_validation_cells)
    assert set(training_cells).isdisjoint(validation_cells)
    assert set(training_cells) | set(validation_cells) == set(range(n_cells))


@pytest.mark.parametrize('accelerator', ['cpu', pytest.param('gpu', marks=GPU)])
@pytest.mark.parametrize('early_stopping', [False, True])
def test_train_size_in_exact_mode_equals_scvi_tools(tmp_path, monkeypatch, accelerator, early_stopping):
    # 160 training and 40 validation cells of 200; early stopping scores the validation cells every epoch
    monkeypatch.chdir(tmp_path)
    adata = make_adata()
    train_kwargs = {**TRAIN, 'accelerator': accelerator, 'train_size': 0.8, 'early_stopping': early_stopping}
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, NETWORK, {**train_kwargs, 'devices': 1})
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **NETWORK}, train_kwargs)
    assert_same_as_scvi_tools(model, reference)
    assert_split(model, 160, 40)
    assert ('elbo_validation' in model.history) == early_stopping


@pytest.mark.parametrize('n_cells, train_size, batch_size, expected', [
    # Explicit 0.9 of 144 cells: 130 training cells (a last minibatch of 2), where None moves those 2 (128 / 16)
    (144, 0.9, 128, (130, 14)),
    (144, None, 128, (128, 16)),  # Coverage: None's split, as before
    # np.float32(0.8) is 0.800000011920929 as a float64: 161 training cells of 200, not 160
    (N_CELLS, np.float32(0.8), 64, (161, 39)),
    (N_CELLS, 1.0, 64, (200, 0)),  # All cells train
])
def test_train_size_edge_cases_in_exact_mode_equal_scvi_tools(tmp_path, monkeypatch, n_cells, train_size, batch_size,
                                                              expected):
    monkeypatch.chdir(tmp_path)
    adata = make_adata(n_cells=n_cells)
    train_kwargs = {**TRAIN, 'batch_size': batch_size, 'train_size': train_size}
    reference = train_scvi_tools(adata, {'batch_key': 'batch'}, NETWORK, train_kwargs)
    model = train_piano(adata, {'batch_key': 'batch', 'exact': True, **NETWORK}, train_kwargs)
    assert_same_as_scvi_tools(model, reference)
    assert_split(model, *expected, n_cells=n_cells)
    assert set(model.history) - {'kl_weight'} == TRAINING_METRICS  # No early stopping, so no validation metrics


@pytest.mark.parametrize('train_size, expected', [(0.5, (100, 100)), (0.7, (140, 60)), (0.8, (160, 40)),
                                                  (1, (200, 0)), (None, (180, 20)),
                                                  # np.float32(0.8) is 0.800000011920929 as a float64: 161 cells
                                                  (np.float32(0.8), (161, 39))])
def test_train_size_sets_the_split_in_fast_mode(tmp_path, monkeypatch, train_size, expected):
    # Also the cheap end-to-end check: the model trains and embeds every cell. The split depends only on the seed: a
    # second model with the same seed splits the same cells
    monkeypatch.chdir(tmp_path)
    models = [make_model() for _ in range(2)]
    for model in models:
        model.train(**{**TRAIN, 'max_epochs': 1}, train_size=train_size)
    assert_split(models[0], *expected)
    assert np.array_equal(models[0].train_indices, models[1].train_indices)
    assert np.array_equal(models[0].validation_indices, models[1].validation_indices)
    latent = models[0].get_latent_representation()
    assert latent.shape == (N_CELLS, NETWORK['n_latent']) and np.isfinite(latent).all()


def test_each_train_call_splits_by_its_own_train_size(tmp_path, monkeypatch):
    # train_size is per call, as in scvi-tools: the default split, then 0.8, then the default split again
    monkeypatch.chdir(tmp_path)
    model = make_model()
    one_epoch = {**TRAIN, 'max_epochs': 1}
    model.train(**one_epoch)
    assert_split(model, 180, 20)
    model.train(**one_epoch, train_size=0.8)
    assert_split(model, 160, 40)
    model.train(**one_epoch, train_size=None)
    assert_split(model, 180, 20)


@pytest.mark.parametrize('train_size', [True, 1.5, '0.8', np.array([0.8])])
def test_invalid_train_size_raises_before_training(train_size):
    # Unlike scvi-tools, which reads True as 1.0 and '0.8' as 0.8
    model = make_model()
    with pytest.raises(ValueError, match='train_size'):
        model.train(**TRAIN, train_size=train_size)
    assert not model.is_trained


@pytest.mark.parametrize('argument', ['batch_size', 'early_stopping'])
def test_none_for_a_train_argument_raises_naming_it(argument):
    # None is no value for these (they have defaults): the error names the argument
    model = make_model()
    with pytest.raises(ValueError, match=f'{argument}=None is not a value'):
        model.train(**{**TRAIN, argument: None})
    assert not model.is_trained


@pytest.mark.parametrize('n_cells, train_size', [(129, 0.5), (100, 0.01)])
def test_train_size_leaving_a_one_cell_minibatch_raises_before_training(n_cells, train_size):
    # 65 training cells (minibatches of 64 and 1) and 1 training cell: scvi-tools 1.4.2 fails in its first training
    # step on such a split (batch normalization on one cell), so piano raises before training, naming both settings
    # that could change
    model = make_model(make_adata(n_cells=n_cells))
    with pytest.raises(ValueError) as error:
        model.train(**TRAIN, train_size=train_size)
    assert 'train_size' in str(error.value) and 'batch_size' in str(error.value)
    assert not model.is_trained


@pytest.mark.parametrize('checkpointing', [False, True])
def test_train_size_without_validation_cells_raises_before_training(tmp_path, checkpointing):
    # train_size=1.0 leaves no validation cells, which early stopping and checkpoint_epochs score
    kwargs = {'checkpoint_epochs': [1], 'checkpoint_dir': str(tmp_path)} if checkpointing else {'early_stopping': True}
    model = make_model()
    with pytest.raises(ValueError, match='train_size'):
        model.train(**TRAIN, train_size=1.0, **kwargs)
    assert not model.is_trained


@GPU
def test_second_train_call_on_another_accelerator_raises(tmp_path, monkeypatch):
    # The first call built the training data on the GPU, which later calls reuse
    monkeypatch.chdir(tmp_path)
    model = make_model()
    model.train(**{**TRAIN, 'accelerator': 'gpu', 'max_epochs': 1})
    with pytest.raises(ValueError, match='same accelerator'):
        model.train(**{**TRAIN, 'max_epochs': 1})


@GPU
def test_second_train_call_in_cpu_memory_mode_may_change_accelerator(tmp_path, monkeypatch):
    # With memory_mode='CPU' the training data stay on the CPU, so a later call may train on the CPU after the GPU;
    # the weights move there and history holds the epochs of both calls
    monkeypatch.chdir(tmp_path)
    model = make_model(memory_mode='CPU')
    model.train(**{**TRAIN, 'accelerator': 'gpu', 'max_epochs': 2})
    model.train(**{**TRAIN, 'max_epochs': 1})
    assert model.is_trained and torch.device(model.device) == torch.device('cpu')
    assert list(model.history['train_loss'].index) == [0, 1, 2]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two CUDA GPUs')
def test_second_train_call_may_change_gpu(tmp_path, monkeypatch):
    # The training data are built in GPU memory once and reused; a later call on another GPU moves the weights there
    monkeypatch.chdir(tmp_path)
    model = make_model(memory_mode='GPU')
    model.train(**{**TRAIN, 'accelerator': 'gpu', 'max_epochs': 1}, devices=[0])
    model.train(**{**TRAIN, 'accelerator': 'gpu', 'max_epochs': 1}, devices=[1])
    assert model.is_trained and torch.device(model.device) == torch.device('cuda:1')


@GPU
@pytest.mark.parametrize('accelerator', ['gpu', 'cpu'])
def test_training_leaves_every_cuda_generator_unchanged(tmp_path, monkeypatch, accelerator):
    # Training reseeds every CUDA device when it starts; once CUDA is in use, none of that
    # reaches the caller, whether the model trains on the GPU or on the CPU
    monkeypatch.chdir(tmp_path)
    torch.cuda.init()
    before = cuda_random_states()
    model = make_model()
    model.train(**{**TRAIN, 'accelerator': accelerator})
    assert all(torch.equal(state, expected) for state, expected in zip(cuda_random_states(), before))


@GPU
def test_missing_gpu_index_raises_before_training():
    # devices=[i] for a GPU the machine lacks raises a ValueError naming the valid devices, and nothing trains
    model = make_model()
    with pytest.raises(ValueError, match=r"use devices=\[0\].*or devices='auto'"):
        model.train(**{**TRAIN, 'accelerator': 'gpu'}, devices=[torch.cuda.device_count()])
    assert not model.is_trained
