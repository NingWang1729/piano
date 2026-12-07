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

import inspect
import pickle
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from piano import Composer
from piano.utils.composer import CONFIGURABLE_TRAINING_SETTINGS
from piano.utils.data import SparseCPUAnnDataset

N_CELLS = 200
N_GENES = 30
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
NO_GPU = pytest.mark.skipif(torch.cuda.is_available(), reason='tests the fallback without a CUDA GPU')

# Small explicit settings at creation, so the tests do not depend on the default network
SMALL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 4, 'batch_size': 64, 'max_epochs': 2}
# Each mode with its batch column; exact scVI mode needs a seed and trains uncompiled
MODES = {
    'piano': {'mode': 'piano', 'categorical_covariate_keys': ['batch'], 'compile_model': False},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch', 'compile_model': False},
    'exact': {'mode': 'scvi', 'batch_key': 'batch', 'exact': True, 'random_seed': 3},
}
# Training settings set later, all different from SMALL and the mode defaults
LATER = {
    'max_epochs': 3, 'batch_size': 32, 'lr': 1e-3, 'weight_decay': 1e-5, 'min_kld_weight': 0.1, 'max_kld_weight': 0.8,
    'n_annealing_epochs': 2, 'early_stopping': True, 'patience': 1, 'min_delta': 0.0,
}
# Every setting configure_training takes, compared before and after a call that raises
SETTINGS = (*LATER, 'memory_mode', 'device', 'outdir', 'checkpoint_epochs', 'train_size')


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column (also in a 'counts' layer), and a small Composer on them that writes no files
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells))}, index=[str(i) for i in range(n_cells)])
    counts = csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32))
    adata = ad.AnnData(X=counts, obs=obs, layers={'counts': counts.copy()})
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(mode='piano', adata=None, **kwargs):
    adata = make_adata() if adata is None else adata
    settings = {'memory_mode': 'CPU', 'deterministic': False, 'outdir': None, **MODES[mode], **SMALL, **kwargs}
    return Composer(adata, **settings)


def make_backed_adata(tmp_path):
    make_adata().write_h5ad(tmp_path / 'adata.h5ad')
    return ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')


def get_settings(pianist):
    return {name: getattr(pianist, name) for name in SETTINGS}


def assert_same_weights(model, other):
    other_weights = other.state_dict()
    for name, weights in model.state_dict().items():
        assert torch.equal(weights, other_weights[name]), name


def get_warning_files(record, text):
    """The files the warnings in record whose message holds text point at."""
    return [warning.filename for warning in record if text in str(warning.message)]


def get_creation_error(**kwargs):
    """The message of the ValueError that creating a Composer with these settings raises."""
    with pytest.raises(ValueError) as error:
        make_composer(**kwargs)
    return str(error.value)


def assert_raises_as_at_creation(pianist, creation_kwargs, **settings):
    """configure_training(**settings) raises the creation error of creation_kwargs and leaves the Composer unchanged."""
    message = get_creation_error(**creation_kwargs)
    before = get_settings(pianist)
    with pytest.raises(ValueError, match=re.escape(message)):
        pianist.configure_training(**settings)
    assert get_settings(pianist) == before


# ---------------------------------------------------------------------------
# Settings set later train as if given at creation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', ['piano', 'scvi'])
def test_settings_set_later_train_as_given_at_creation(mode):
    created = make_composer(mode, **LATER)
    created.run_pipeline()

    pianist = make_composer(mode)
    pianist.configure_training(**LATER)
    assert {name: getattr(pianist, name) for name in LATER} == LATER
    pianist.run_pipeline()
    assert_same_weights(pianist.model, created.model)
    assert pianist.history == created.history


def test_exact_settings_set_after_prepare_model_train_bit_identically():
    # Exact scVI mode on the CPU: the settings set after the model was built change no random state, so training is
    # bit-identical to the Composer given them at creation, also in its history (early stopping included)
    created = make_composer('exact', **LATER)
    created.initialize_features()
    created.prepare_model()
    created.train()

    pianist = make_composer('exact')
    pianist.initialize_features()
    pianist.prepare_model()
    rng_state = pianist.exact_training_rng_state.copy()
    pianist.configure_training(**LATER)
    np.testing.assert_array_equal(pianist.exact_training_rng_state, rng_state)
    pianist.train()
    assert_same_weights(pianist.model, created.model)
    assert pianist.history == created.history


def test_settings_not_given_are_unchanged():
    # scVI mode's epochs heuristic is not recomputed for the new batch_size, and nothing returns to a default
    pianist = make_composer('scvi', max_epochs=None, lr=5e-3)
    before = get_settings(pianist)
    pianist.configure_training(batch_size=32)
    assert get_settings(pianist) == {**before, 'batch_size': 32}


def test_settings_not_given_do_not_warn_again():
    # A GPU memory mode warned about its fallback at creation without a GPU; a call that does not set it warns nothing
    pianist = make_composer(memory_mode='GPU')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        pianist.configure_training(lr=1e-3)


# ---------------------------------------------------------------------------
# Invalid values and cross-setting violations raise as at creation and change nothing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('settings', [
    {'max_epochs': 0},
    {'n_annealing_epochs': -1},
    {'memory_mode': 'nonsense'},
    {'batch_size': 500},  # More than the 200 cells, with drop_last=True: no batches
    {'memory_mode': 'backed'},  # The training AnnData is in memory
])
def test_invalid_settings_raise_as_at_creation(settings):
    assert_raises_as_at_creation(make_composer(), settings, **settings)


def test_cross_setting_violation_after_a_valid_setting_changes_nothing(tmp_path):
    # max_epochs=1 is valid alone, but not with the Composer's checkpoint_epochs=[2]; lr, given before it, is not set
    pianist = make_composer(outdir=str(tmp_path), checkpoint_epochs=[2])
    assert_raises_as_at_creation(
        pianist, {'outdir': str(tmp_path), 'checkpoint_epochs': [2], 'max_epochs': 1}, lr=0.5, max_epochs=1)


def test_checkpoint_epochs_beyond_max_epochs_raise_as_at_creation(tmp_path):
    pianist = make_composer(outdir=str(tmp_path))
    assert_raises_as_at_creation(pianist, {'outdir': str(tmp_path), 'checkpoint_epochs': [5]}, checkpoint_epochs=[5])


def test_checkpoint_epochs_without_outdir_raise_as_at_creation(tmp_path):
    assert_raises_as_at_creation(make_composer(), {'checkpoint_epochs': [1]}, checkpoint_epochs=[1])
    # And outdir=None with the Composer's checkpoint_epochs
    pianist = make_composer(outdir=str(tmp_path), checkpoint_epochs=[1])
    assert_raises_as_at_creation(pianist, {'checkpoint_epochs': [1]}, outdir=None)


def test_backed_memory_mode_with_a_layer_raises_as_at_creation():
    pianist = make_composer(layer='counts')
    assert_raises_as_at_creation(pianist, {'layer': 'counts', 'memory_mode': 'backed'}, memory_mode='backed')


def test_other_memory_mode_with_sparse_continuous_covariates_raises_as_at_creation():
    adata = make_adata()
    adata.obs['drug'] = np.where(np.arange(N_CELLS) % 2 == 0, 'x', 'y')
    adata.obs['dose'] = np.linspace(0.0, 1.0, N_CELLS)
    keys = {'adata': adata, 'sparse_continuous_covariate_keys': [('drug', 'dose')]}
    pianist = make_composer(memory_mode='SparseCPU', **keys)
    assert_raises_as_at_creation(pianist, {**keys, 'memory_mode': 'CPU'}, memory_mode='CPU')


def test_batch_size_without_batches_in_a_stratified_epoch_raises_as_at_creation():
    # 10 cells per class from 2 classes give 20 cells per epoch: no batch of 32 with drop_last=True
    adata = make_adata()
    adata.obs['cell_type'] = np.where(np.arange(N_CELLS) % 2 == 0, 'x', 'y')
    stratified = {'adata': adata, 'stratify_column': 'cell_type', 'samples_per_class': 10}
    pianist = make_composer(**stratified, batch_size=16)
    assert_raises_as_at_creation(pianist, {**stratified, 'batch_size': 32}, batch_size=32)


@pytest.mark.parametrize('setting', ['early_stopping', 'checkpoint_epochs'])
def test_scvi_validation_cells_raise_as_at_creation(tmp_path, setting):
    # scVI's split of 9 cells leaves no validation cells, which early stopping and checkpoint_epochs score
    value = {'early_stopping': True, 'checkpoint_epochs': [1]}[setting]
    small = {'mode': 'scvi', 'adata': make_adata(9), 'batch_size': 4, 'outdir': str(tmp_path)}
    pianist = make_composer(**small)
    assert_raises_as_at_creation(pianist, {**small, setting: value}, **{setting: value})


# None is a value of outdir (no files), checkpoint_epochs (none) and train_size (scVI's default split)
@pytest.mark.parametrize('setting', [name for name in SETTINGS
                                     if name not in ('outdir', 'checkpoint_epochs', 'train_size')])
def test_none_raises_for_a_setting_that_needs_a_value(setting):
    pianist = make_composer()
    before = get_settings(pianist)
    with pytest.raises(ValueError, match=rf"{setting}=None is not a value"):
        pianist.configure_training(**{setting: None})
    assert get_settings(pianist) == before


# ---------------------------------------------------------------------------
# train_size: scVI's training fraction, set later as at creation
# ---------------------------------------------------------------------------
def split_sizes(pianist):
    """The numbers of training and validation cells of the Composer's last training."""
    return len(pianist.train_indices), len(pianist.validation_indices)


@pytest.mark.parametrize('mode', ['scvi', 'exact'])
def test_train_size_set_later_trains_as_given_at_creation(mode):
    # 160 training and 40 validation cells of 200, the same cells, weights and history
    created = make_composer(mode, train_size=0.8)
    created.run_pipeline()

    pianist = make_composer(mode)
    pianist.configure_training(train_size=0.8)
    assert pianist.train_size == 0.8
    pianist.run_pipeline()
    assert split_sizes(pianist) == split_sizes(created) == (160, 40)
    np.testing.assert_array_equal(pianist.train_indices, created.train_indices)
    np.testing.assert_array_equal(pianist.validation_indices, created.validation_indices)
    assert_same_weights(pianist.model, created.model)
    assert pianist.history == created.history


def test_train_size_none_returns_to_the_default_split():
    pianist = make_composer('scvi', train_size=0.8)
    pianist.configure_training(train_size=None)
    assert pianist.train_size is None
    pianist.run_pipeline()
    assert split_sizes(pianist) == (180, 20)


@pytest.mark.parametrize('train_size', [True, 1.5, '0.8'])
def test_invalid_train_size_raises_as_at_creation(train_size):
    assert_raises_as_at_creation(make_composer('scvi'), {'mode': 'scvi', 'train_size': train_size},
                                 train_size=train_size)


def test_train_size_leaving_a_one_cell_minibatch_raises_as_at_creation():
    # 0.5 of 129 cells gives 65 training cells: minibatches of 64 (SMALL's batch size) and 1
    small = {'mode': 'scvi', 'adata': make_adata(129)}
    assert_raises_as_at_creation(make_composer(**small), {**small, 'train_size': 0.5}, train_size=0.5)


def test_train_size_in_piano_mode_raises_as_at_creation():
    assert_raises_as_at_creation(make_composer('piano'), {'train_size': 0.8}, train_size=0.8)


def test_train_size_without_validation_cells_raises_as_at_creation():
    # train_size=1.0 leaves no validation cells, which the Composer's early stopping scores
    pianist = make_composer('scvi', early_stopping=True)
    assert_raises_as_at_creation(pianist, {'mode': 'scvi', 'early_stopping': True, 'train_size': 1.0},
                                 train_size=1.0)


def test_signature_lists_every_configurable_setting():
    parameters = inspect.signature(Composer.configure_training).parameters.values()
    keyword_only = tuple(parameter.name for parameter in parameters if parameter.kind is parameter.KEYWORD_ONLY)
    assert keyword_only == CONFIGURABLE_TRAINING_SETTINGS


def test_unknown_setting_raises_a_type_error():
    with pytest.raises(TypeError, match='drop_last'):
        make_composer().configure_training(drop_last=False)


# ---------------------------------------------------------------------------
# Memory mode and device
# ---------------------------------------------------------------------------
def test_memory_mode_changes_before_prepare_data():
    pianist = make_composer()
    pianist.initialize_features()
    pianist.configure_training(memory_mode='sparsecpu')
    assert pianist.memory_mode == 'SparseCPU'
    pianist.prepare_data()
    assert isinstance(pianist.train_adataset, SparseCPUAnnDataset)
    pianist.train()
    assert pianist.trained_model


def test_memory_mode_change_after_prepare_data_raises():
    pianist = make_composer()
    pianist.prepare_data()
    pianist.configure_training(memory_mode='cpu')  # The same memory mode, in another case, changes nothing
    with pytest.raises(ValueError, match=r"memory_mode cannot change after prepare_data\(\)"):
        pianist.configure_training(memory_mode='SparseCPU')
    assert pianist.memory_mode == 'CPU'


def test_memory_mode_change_to_or_from_backed_after_initialize_features_raises(tmp_path):
    in_memory = make_composer()
    in_memory.initialize_features()
    with pytest.raises(ValueError, match=r"memory_mode cannot change to or from 'backed' after initialize_features\(\)"):
        in_memory.configure_training(memory_mode='backed')

    backed = make_composer(adata=make_backed_adata(tmp_path), memory_mode='backed')
    backed.initialize_features()
    with pytest.raises(ValueError, match=r"memory_mode cannot change to or from 'backed' after initialize_features\(\)"):
        backed.configure_training(memory_mode='CPU')
    assert backed.memory_mode == 'backed'


@NO_GPU
def test_gpu_memory_mode_falls_back_with_a_warning_at_the_call():
    pianist = make_composer()
    with pytest.warns(UserWarning, match="memory_mode='SparseGPU' needs a CUDA GPU") as record:
        pianist.configure_training(memory_mode='SparseGPU')
    assert get_warning_files(record, 'needs a CUDA GPU') == [__file__]
    assert pianist.memory_mode == 'SparseCPU'


@NO_GPU
def test_cuda_device_falls_back_with_a_warning_at_the_call():
    pianist = make_composer()
    with pytest.warns(UserWarning, match="device='cuda' needs a CUDA GPU") as record:
        pianist.configure_training(device='cuda')
    assert get_warning_files(record, 'needs a CUDA GPU') == [__file__]
    assert pianist.device == 'cpu'


def test_cpu_device_puts_a_built_model_on_the_cpu():
    pianist = make_composer()
    pianist.prepare_model()
    pianist.configure_training(device='cpu')
    assert pianist.device == 'cpu'
    assert pianist.model.device == 'cpu'
    assert all(weights.device.type == 'cpu' for weights in pianist.model.parameters())


@GPU
def test_device_change_moves_a_built_model():
    pianist = make_composer()
    pianist.prepare_model()
    pianist.configure_training(device='cpu')
    assert pianist.model.device == 'cpu'
    assert all(weights.device.type == 'cpu' for weights in pianist.model.parameters())
    pianist.configure_training(device='cuda')
    assert pianist.model.device == 'cuda'
    assert all(weights.device.type == 'cuda' for weights in pianist.model.parameters())
    pianist.train()
    assert pianist.trained_model


@GPU
def test_device_change_after_prepare_data_in_a_gpu_memory_mode_moves_the_model():
    # The data stay on the GPU; training moves each batch to the model's device
    pianist = make_composer(memory_mode='GPU')
    pianist.prepare_data()
    pianist.prepare_model()
    pianist.configure_training(device='cpu')
    assert pianist.model.device == 'cpu'
    assert all(weights.device.type == 'cpu' for weights in pianist.model.parameters())
    pianist.train()
    assert pianist.trained_model


@GPU
def test_cuda_index_this_machine_lacks_raises_and_changes_nothing():
    pianist = make_composer()
    pianist.prepare_model()
    before = get_settings(pianist)
    with pytest.raises(ValueError, match=rf"device='cuda:{torch.cuda.device_count()}' does not exist: this machine has"):
        pianist.configure_training(lr=1e-2, device=f'cuda:{torch.cuda.device_count()}')
    assert get_settings(pianist) == before
    assert all(weights.device.type == 'cuda' for weights in pianist.model.parameters())


@GPU
def test_move_to_the_cpu_checks_the_cpp_compiler_with_compile_model(monkeypatch):
    # Coverage of the creation check without a GPU (compiling on the CPU needs a C++ compiler), here made to fail
    pianist = make_composer(compile_model=True)
    pianist.prepare_model()
    def check_cpp_compiler():
        raise RuntimeError('no C++ compiler')
    monkeypatch.setattr(Composer, '_check_cpp_compiler', staticmethod(check_cpp_compiler))
    before = get_settings(pianist)
    with pytest.raises(RuntimeError, match='no C\\+\\+ compiler'):
        pianist.configure_training(device='cpu')
    assert get_settings(pianist) == before
    assert all(weights.device.type == 'cuda' for weights in pianist.model.parameters())


@GPU
def test_num_workers_with_a_gpu_memory_mode_raises_as_at_creation():
    pianist = make_composer(num_workers=1)
    assert_raises_as_at_creation(pianist, {'num_workers': 1, 'memory_mode': 'GPU'}, memory_mode='GPU')


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def test_outdir_set_later_gets_the_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pianist = make_composer()
    pianist.configure_training(outdir=str(tmp_path / 'later'), checkpoint_epochs=[1])
    pianist.run_pipeline()
    files = sorted(file.name for file in (tmp_path / 'later' / 'checkpoints').iterdir())
    assert files == ['model_best.pt', 'model_checkpoint.pt', 'model_epochs=1.pt', 'model_last.pt', 'var_names.csv']
    assert sorted(file.name for file in tmp_path.iterdir()) == ['later']


# ---------------------------------------------------------------------------
# Composers without training AnnDatas
# ---------------------------------------------------------------------------
def test_loaded_composer_sets_settings_that_need_no_data(tmp_path):
    pianist = make_composer()
    pianist.prepare_model()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', device='cpu')

    loaded.configure_training(lr=1e-3, max_epochs=4, device='cpu')
    assert (loaded.lr, loaded.max_epochs, loaded.device) == (1e-3, 4, 'cpu')
    before = get_settings(loaded)
    with pytest.raises(ValueError, match=r"holds no training AnnData.*batch_size"):
        loaded.configure_training(lr=1e-2, batch_size=32)
    assert get_settings(loaded) == before


def test_loaded_composer_cannot_set_train_size(tmp_path):
    # train_size is checked against the training cells, which a loaded Composer does not hold
    pianist = make_composer('scvi')
    pianist.prepare_model()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', device='cpu')

    before = get_settings(loaded)
    with pytest.raises(ValueError, match=r"holds no training AnnData.*train_size"):
        loaded.configure_training(train_size=0.8)
    assert get_settings(loaded) == before


def test_composer_pickled_before_newer_attributes_sets_settings(tmp_path):
    # A Composer pickled by an older version lacks the attributes added since: layer, which the checks read, and
    # checkpoint_epochs (piano 0.2.0) and train_size, which configure_training merges; they load as None
    pianist = make_composer()
    pianist.prepare_model()
    state = pianist.__getstate__()
    for name in ('layer', '_holds_own_training_adatas', 'dispersion', 'checkpoint_epochs', 'train_size'):
        del state[name]
    old = Composer.__new__(Composer)
    old.__setstate__(pickle.loads(pickle.dumps(state)))
    assert (old.checkpoint_epochs, old.train_size) == (None, None)
    old.configure_training(max_epochs=5, outdir=str(tmp_path), device='cpu')
    assert (old.max_epochs, old.outdir, old.checkpoint_epochs, old.train_size) == (5, str(tmp_path), None, None)
