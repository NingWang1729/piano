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

# Tests of save() and load() of the model classes piano.model.SCVI and piano.model.PIANO.
#
# The API, as in scvi-tools: model.save(dir_path, prefix=None, overwrite=False, save_anndata=False) writes a folder
# whose layout is not part of the API (only the tests that user files named as the save's survive name them) and
# returns it; Class.load(dir_path, adata=None, accelerator='auto', device='auto', prefix=None) is a classmethod that
# returns a model of that class. The tests that open the state file pin the few points of its format that are chosen
# on purpose: torch.save's format, read back weights-only, with the split as one bit per cell.

import json
import math
import os
import random
import resource
import subprocess
import sys
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix, hstack

import piano
import piano.model
from piano.core import model_state, trainer

# Above 512, PIANO's default batch size, in case construction checks the epoch against train()'s default batch size
N_CELLS = 640
N_GENES = 30
SEED = 3
# Small explicit settings, shared by both classes, so each training takes about a second on the CPU
NETWORK = {'n_hidden': 16, 'n_latent': 4, 'n_layers': 1}
TRAIN = {'max_epochs': 2, 'batch_size': 64, 'accelerator': 'cpu'}

# Every kind of model: both classes, and SCVI in its fast and exact mode
MODELS = [
    pytest.param('SCVI', {}, id='SCVI-fast'),
    pytest.param('SCVI', {'exact': True}, id='SCVI-exact'),
    pytest.param('PIANO', {}, id='PIANO'),
]
CLASSES = ['SCVI', 'PIANO']
# Every kind of model, and the settings whose saved state differs in kind: a counts layer with every covariate type,
# PIANO's sparse continuous covariates (encoded by obs values), PIANO without its adversary, and a compiled training
# step (whose weights must load into an uncompiled network)
SAVED_STATE_MODELS = [
    *MODELS,
    pytest.param('SCVI', {'layer': 'counts', 'categorical_covariate_keys': ['donor'],
                          'continuous_covariate_keys': ['depth']}, id='SCVI-covariates'),
    pytest.param('PIANO', {'layer': 'counts', 'categorical_covariate_keys': ['donor'],
                           'continuous_covariate_keys': ['depth']}, id='PIANO-covariates'),
    pytest.param('PIANO', {'memory_mode': 'SparseCPU', 'sparse_continuous_covariate_keys': [('drug', 'dose')]},
                 id='PIANO-sparse-continuous'),
    pytest.param('PIANO', {'adversarial': False}, id='PIANO-no-adversary'),
    pytest.param('SCVI', {'compile_model': True}, id='SCVI-compiled'),
]
# The name of the file that holds a save's state
STATE_FILE = 'model_state.pt'

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
# The CPU, and a GPU where there is one
ACCELERATORS = ['cpu', pytest.param('gpu', marks=GPU)]
NO_GPU = pytest.mark.skipif(torch.cuda.is_available(), reason='checks the behavior without a GPU')

# Environment variables scvi.settings.seed sets (Lightning's seed records, JAX's flags)
SCVI_TOOLS_ENVIRONMENT = ('PL_GLOBAL_SEED', 'PL_SEED_WORKERS', 'XLA_FLAGS')


@pytest.fixture(autouse=True)
def restore_process_settings():
    """
    Undo the process-wide settings scvi.settings.seed, scvi-tools' training and PIANO's exact training change, so later
    tests do not see them.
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
# Helpers: small counts, a small model of either class, and comparisons of a loaded model with the saved one
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS, seed=0, n_genes=N_GENES):
    """
    Poisson counts in X and in layers['counts'], with a batch column, a donor column, a continuous covariate and a
    sparse continuous covariate (drug, dose).
    """
    rng = np.random.default_rng(seed)
    counts = csr_matrix(rng.poisson(1.0, size=(n_cells, n_genes)).astype(np.float32))
    obs = pd.DataFrame(
        {
            'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells)),
            'donor': pd.Categorical(rng.choice(['d1', 'd2', 'd3'], n_cells)),
            'depth': rng.normal(size=n_cells),
        },
        index=[f'cell_{seed}_{i}' for i in range(n_cells)],
    )
    # Drawn last, so the columns above are those of earlier versions of this helper
    obs['drug'] = rng.choice(['A', 'B'], n_cells)
    obs['dose'] = rng.uniform(size=n_cells)
    adata = ad.AnnData(X=counts, obs=obs, layers={'counts': counts.copy()})
    adata.var_names = [f'gene_{i}' for i in range(n_genes)]
    return adata


def model_class(class_name):
    """piano.model.SCVI or piano.model.PIANO."""
    return getattr(piano.model, class_name)


def make_model(class_name, adata=None, **kwargs):
    """A small model of the class on make_adata() (or adata), seeded through piano.settings.seed."""
    piano.settings.seed = SEED
    # No compilation, which takes longer than these tiny trainings (exact mode accepts compile_model=False)
    kwargs = {'batch_key': 'batch', 'compile_model': False, **NETWORK, **kwargs}
    return model_class(class_name)(make_adata() if adata is None else adata, **kwargs)


def make_trained_model(class_name, adata=None, **kwargs):
    model = make_model(class_name, adata, **kwargs)
    model.train(**TRAIN)
    return model


def load(class_name, dir_path, **kwargs):
    """
    Class.load on the CPU unless kwargs give another accelerator (on a GPU node 'auto' would pick the GPU, and the
    exact-equality checks compare with models used on the CPU). Another seed than the saved model's, so a load that drew
    new weights instead of reading the saved ones shows as different latents.
    """
    piano.settings.seed = SEED + 1
    return model_class(class_name).load(str(dir_path), **{'accelerator': 'cpu', **kwargs})


def assert_same_history(history, expected):
    """None for both (no training, or PIANO, which keeps no per-epoch history), or the same per-epoch DataFrames."""
    if expected is None:
        assert history is None
        return
    assert isinstance(history, dict) and set(history) == set(expected)
    for key, frame in expected.items():
        pd.testing.assert_frame_equal(history[key], frame, check_exact=True)


def assert_same_trained_state(loaded, model):
    """
    Assert that the loaded model has the saved model's training state.

    is_trained, the best epoch, the per-epoch history and the training/validation split are compared. The split must be
    numpy int64 arrays of the same cells: a loaded model lists them in data order, the saved one in the order training
    drew them.
    """
    assert loaded.is_trained == model.is_trained
    assert loaded.best_epoch == model.best_epoch
    assert_same_history(loaded.history, model.history)
    for name in ('train_indices', 'validation_indices'):
        expected = getattr(model, name)
        if expected is None:
            assert getattr(loaded, name) is None, name
        else:
            indices = getattr(loaded, name)
            assert isinstance(indices, np.ndarray) and indices.dtype == np.int64, name
            assert set(indices.tolist()) == set(np.asarray(expected).tolist()), name


def in_data_order(indices, n_cells):
    """Return the cells indices (of n_cells cells) in the order of the cells in the data."""
    return np.flatnonzero(np.isin(np.arange(n_cells), indices))


def assert_load_error_names(error, path, fix, saved_version=piano.__version__):
    """
    Assert that a load error names the file path, the piano version that saved it and the fix.

    No other fix may be given: no piano version but this one loads the saves this version writes.
    """
    message = str(error.value)
    assert str(path) in message and f'piano {saved_version}' in message and fix in message, message
    assert 'load it with' not in message, message


def paths_under(directory):
    """Every file and folder under directory, relative to it."""
    return {os.path.relpath(os.path.join(root, name), directory)
            for root, folders, files in os.walk(directory) for name in folders + files}


# ---------------------------------------------------------------------------
# Round trip: a loaded model is the saved model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_round_trip_before_training_gives_identical_latents(tmp_path, class_name, kwargs):
    # PIANO's latents exist from construction, so an untrained model round trips too (scvi-tools saves and loads
    # untrained models as well)
    adata = make_adata()
    model = make_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'))

    loaded = load(class_name, tmp_path / 'model', adata=adata)

    assert type(loaded) is model_class(class_name)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())
    assert not loaded.is_trained
    assert_same_trained_state(loaded, model)


@pytest.mark.parametrize('class_name, kwargs', SAVED_STATE_MODELS)
def test_round_trip_after_training_gives_identical_latents_and_state(tmp_path, class_name, kwargs):
    adata = make_adata()
    model = make_trained_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'))

    assert isinstance(torch.load(tmp_path / 'model' / STATE_FILE, weights_only=True), dict)
    loaded = load(class_name, tmp_path / 'model', adata=adata)

    assert type(loaded) is model_class(class_name)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())
    assert loaded.is_trained
    assert_same_trained_state(loaded, model)
    # The AnnData given at load is the model's AnnData, as in scvi-tools
    assert loaded.adata is adata


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_round_trip_keeps_layer_and_covariates(tmp_path, class_name, kwargs):
    # The encoder reads the counts layer even when X contains log values.
    # Check decoder settings separately because latent queries ignore covariates.
    settings = {'layer': 'counts', 'categorical_covariate_keys': ['donor'], 'continuous_covariate_keys': ['depth'],
                **kwargs}
    adata = make_adata()
    adata.X = csr_matrix(np.log1p(adata.X.toarray()))
    model = make_trained_model(class_name, adata, **settings)
    model.save(str(tmp_path / 'model'))
    query = make_adata(n_cells=100, seed=1)
    query.X = csr_matrix(np.log1p(query.X.toarray()))

    loaded = load(class_name, tmp_path / 'model', adata=adata)

    for key in ('layer', 'categorical_covariate_keys', 'continuous_covariate_keys'):
        assert loaded.settings[key] == model.settings[key]
    expected = model.get_latent_representation(adata=query)
    np.testing.assert_allclose(loaded.get_latent_representation(adata=query), expected, rtol=1e-6, atol=1e-6)
    del query.obs['donor']
    np.testing.assert_allclose(loaded.get_latent_representation(adata=query), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_save_leaves_the_model_usable(tmp_path, class_name, kwargs):
    # Saving changes nothing in the live model: the same AnnData and latents, and it still trains
    adata = make_adata()
    model = make_model(class_name, adata, **kwargs)
    latent = model.get_latent_representation()
    model.save(str(tmp_path / 'model'))

    assert model.adata is adata and not model.is_trained
    assert np.array_equal(model.get_latent_representation(), latent)
    model.train(**TRAIN)
    assert model.is_trained


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_training_continues_after_load(tmp_path, class_name, kwargs):
    # As in scvi-tools: train() on a loaded model trains it for more epochs, starting from the saved weights, and the
    # history gets the new epochs after the saved ones (2 saved + 1 new = 3 rows per metric; PIANO keeps no history)
    adata = make_adata()
    model = make_model(class_name, adata, **kwargs)
    model.train(**TRAIN, plan_kwargs={'lr': 0.01})
    model.save(str(tmp_path / 'model'))
    loaded = load(class_name, tmp_path / 'model', adata=adata)

    # A save records the last learning rate, but the next call starts from the model's default.
    assert loaded.settings['lr'] == 0.01
    loaded.train(**{**TRAIN, 'max_epochs': 1})

    assert loaded.settings['lr'] == (2e-4 if class_name == 'PIANO' else 1e-3)
    assert loaded.is_trained
    assert not np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())
    if model.history is None:
        assert loaded.history is None
    else:
        assert set(loaded.history) == set(model.history)
        for key, frame in loaded.history.items():
            n_saved_rows = len(model.history[key])
            # SCVI's kl_weight has a row per 10 training steps (as scvi-tools logs it), not per epoch
            if key != 'kl_weight':
                assert len(frame) == TRAIN['max_epochs'] + 1, key
            # The saved rows come first, unchanged
            pd.testing.assert_frame_equal(frame.iloc[:n_saved_rows], model.history[key], check_exact=True)


def test_loaded_model_writes_training_files_into_checkpoint_dir(tmp_path):
    # The model classes' output settings hold after the round trip: train(checkpoint_dir=...) writes its documented
    # files into checkpoint_dir itself, not into a subfolder, as the saved model does
    adata = make_adata()
    make_trained_model('SCVI', adata).save(str(tmp_path / 'model'))
    loaded = load('SCVI', tmp_path / 'model', adata=adata)

    loaded.train(**{**TRAIN, 'max_epochs': 1}, checkpoint_dir=str(tmp_path / 'checkpoints'))

    files = os.listdir(tmp_path / 'checkpoints')
    assert 'model_last.pt' in files and 'model_checkpoint.pt' in files
    assert all(os.path.isfile(tmp_path / 'checkpoints' / name) for name in files)


@pytest.mark.parametrize('save_anndata', [False, True], ids=['without-anndata', 'with-anndata'])
def test_save_folder_holds_the_info_file_and_the_model_state(tmp_path, save_anndata):
    # The folder holds the info file and the model's state, model_state.pt (no pickle), and with save_anndata the
    # AnnData; the info file names the files the save wrote
    model = make_trained_model('SCVI')
    model.save(str(tmp_path / 'model'), save_anndata=save_anndata)

    written = {STATE_FILE} | ({'adata.h5ad'} if save_anndata else set())
    assert set(os.listdir(tmp_path / 'model')) == {'piano_model.json'} | written
    assert written <= set(json.loads((tmp_path / 'model' / 'piano_model.json').read_text())['files'])


def test_save_records_extended_precision_dropout_as_a_number(tmp_path):
    # A NumPy longdouble can remain a NumPy scalar after item(), causing recursive JSON conversion.
    model = make_model('PIANO', dropout_rate=np.longdouble('0.125'))
    folder = tmp_path / 'model'
    model.save(str(folder))
    info = json.loads((folder / 'piano_model.json').read_text())
    assert info['init_args']['dropout_rate'] == 0.125


def test_save_records_constructor_arguments_before_caller_mutation(tmp_path):
    keys = ['donor']
    model = make_model('PIANO', categorical_covariate_keys=keys)
    keys.append('another_column')
    folder = tmp_path / 'model'
    model.save(str(folder))
    info = json.loads((folder / 'piano_model.json').read_text())
    assert info['init_args']['categorical_covariate_keys'] == ['donor']


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_untrained_model_on_fewer_cells_than_the_default_batch_size_saves_and_loads(tmp_path, class_name, kwargs):
    # 100 cells are fewer than both default batch sizes: construction, save and load work (no batch check before
    # train()), and the loaded model trains with an explicit batch size
    adata = make_adata(n_cells=100)
    model = make_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'))

    loaded = load(class_name, tmp_path / 'model', adata=adata)

    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())
    loaded.train(**TRAIN)
    assert loaded.is_trained


def test_loaded_untrained_piano_model_trains_with_the_default_batch_size(tmp_path):
    # train() without batch_size takes PIANO's default, 512, after a round trip too: on 100 cells that leaves an epoch
    # without minibatches (PIANO drops the last incomplete one), so it raises, naming batch_size
    adata = make_adata(n_cells=100)
    make_model('PIANO', adata).save(str(tmp_path / 'model'))
    loaded = load('PIANO', tmp_path / 'model', adata=adata)

    with pytest.raises(ValueError, match='batch_size'):
        loaded.train(**{key: value for key, value in TRAIN.items() if key != 'batch_size'})


@pytest.mark.parametrize('class_name, kwargs, expected', [
    ('PIANO', {}, 512), ('SCVI', {}, 512), ('SCVI', {'exact': True}, 128),
])
@pytest.mark.parametrize('trained', [False, True])
def test_loaded_model_uses_implementation_batch_size(tmp_path, class_name, kwargs, expected, trained):
    adata = make_adata()
    model = make_model(class_name, adata, **kwargs)
    assert model.settings['batch_size'] == expected
    if trained:
        model.train(**TRAIN)
    model.save(str(tmp_path / 'model'))

    loaded = load(class_name, tmp_path / 'model', adata=adata)
    saved_size = TRAIN['batch_size'] if trained else expected
    assert loaded.settings['batch_size'] == saved_size
    with pytest.raises(ValueError, match='batch_size'):
        loaded.train(batch_size=None)
    assert loaded.settings['batch_size'] == saved_size

    # A saved override must not become the default for the next call.
    one_epoch = {'max_epochs': 1, 'accelerator': 'cpu'}
    if trained:
        loaded.train(**one_epoch, batch_size='auto')
    else:
        loaded.train(**one_epoch)
    model.train(**one_epoch, batch_size=expected)
    assert loaded.settings['batch_size'] == expected
    np.testing.assert_array_equal(loaded.get_latent_representation(), model.get_latent_representation())

def test_loaded_model_keeps_its_seed_and_matmul_precision(tmp_path, monkeypatch):
    # The settings fixed at creation that train() does not take (random_seed, matmul_precision) survive the round trip:
    # the loaded model trains on bit-identically to the saved one (same seed), in the precision given at creation.
    # 'high' differs from SCVI's default 'highest', which is what makes the precision check tell them apart
    adata = make_adata()
    model = make_model('SCVI', adata, random_seed=7, matmul_precision='high')
    model.train(**TRAIN)
    model.save(str(tmp_path / 'model'))
    loaded = load('SCVI', tmp_path / 'model', adata=adata)
    # The precision in effect at each training step, read where torch's optimizer starts the step
    precisions = set()
    zero_grad = torch.optim.Optimizer.zero_grad

    def zero_grad_recording_precision(self, *args, **kwargs):
        precisions.add(torch.get_float32_matmul_precision())
        return zero_grad(self, *args, **kwargs)

    torch.set_float32_matmul_precision('medium')
    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.Optimizer, 'zero_grad', zero_grad_recording_precision)
        loaded.train(**{**TRAIN, 'max_epochs': 1})

    assert precisions == {'high'}
    # The caller's precision is back after the call
    assert torch.get_float32_matmul_precision() == 'medium'
    model.train(**{**TRAIN, 'max_epochs': 1})
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


# ---------------------------------------------------------------------------
# The state file: torch.save's format, read back weights-only; files that do not fit raise one ValueError naming them
# ---------------------------------------------------------------------------
class Reduce:
    """An object that pickles as a call of func with args, as a crafted file would hold."""
    def __init__(self, func, *args):
        self.func = func
        self.args = args

    def __reduce__(self):
        return self.func, self.args


def saved_model_folder(tmp_path, class_name='SCVI', **kwargs):
    """Save a trained model of the class to tmp_path/model; return the folder, the model and its AnnData."""
    adata = make_adata()
    model = make_trained_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'))
    return tmp_path / 'model', model, adata


def edit_state_file(folder, edit):
    """Read the folder's state file, apply edit to its values (a dict, changed in place) and write it back."""
    path = folder / STATE_FILE
    values = torch.load(path, weights_only=True)
    edit(values)
    torch.save(values, path)


@pytest.mark.parametrize('class_name, kwargs', SAVED_STATE_MODELS)
def test_untrained_state_file_loads_weights_only(tmp_path, class_name, kwargs):
    model = make_model(class_name, **kwargs)
    model.save(str(tmp_path / 'model'))

    assert isinstance(torch.load(tmp_path / 'model' / STATE_FILE, weights_only=True), dict)


def test_load_refuses_a_state_file_holding_other_objects(tmp_path):
    # A state file whose pickle would run a command (create the file marker) raises before the command runs, naming the
    # file, and does not suggest the unsafe weights_only=False
    folder, _, adata = saved_model_folder(tmp_path)
    marker = tmp_path / 'marker'
    torch.save(Reduce(os.system, f'touch {marker}'), folder / STATE_FILE)

    with pytest.raises(ValueError) as error:
        load('SCVI', folder, adata=adata)
    assert not marker.exists()
    assert_load_error_names(error, folder / STATE_FILE, 'Only load files you trust')
    assert 'weights_only=False' not in str(error.value)


def test_load_of_a_state_file_holding_weights_only_raises_naming_the_file(tmp_path):
    # A file torch reads, but not a save's state (here the network's weights alone): a ValueError naming the file, not a
    # KeyError
    folder, model, adata = saved_model_folder(tmp_path)
    torch.save(model._model_state.network.state_dict(), folder / STATE_FILE)

    with pytest.raises(ValueError) as error:
        load('SCVI', folder, adata=adata)
    assert_load_error_names(error, folder / STATE_FILE, 'Train the model again')


def test_load_of_a_truncated_state_file_raises_naming_the_file(tmp_path):
    folder, _, adata = saved_model_folder(tmp_path)
    data = (folder / STATE_FILE).read_bytes()
    (folder / STATE_FILE).write_bytes(data[:len(data) // 2])

    with pytest.raises(ValueError) as error:
        load('SCVI', folder, adata=adata)
    assert_load_error_names(error, folder / STATE_FILE, 'save it again')


def add_a_setting(values):
    """Add a setting this version does not know, as a later version's save would hold."""
    values['config']['model']['n_widgets'] = 3


def drop_a_setting(values):
    """Drop a setting this version needs, as a save of a version without it would lack it."""
    del values['config']['data']['copy_adata']


@pytest.mark.parametrize('edit', [add_a_setting, drop_a_setting])
def test_load_of_a_state_file_with_other_settings_raises_naming_its_version(tmp_path, edit):
    # A save whose settings do not fit this version's: a ValueError naming the file and the version that saved it
    folder, _, adata = saved_model_folder(tmp_path)
    edit_state_file(folder, edit)

    with pytest.raises(ValueError) as error:
        load('SCVI', folder, adata=adata)
    assert_load_error_names(error, folder / STATE_FILE, 'Train the model again')


def replace_random_state_with_a_list(values):
    """Put a list where the file holds a tensor, as a save in another form would."""
    values['random_state'] = values['random_state'].tolist()


def test_load_of_a_state_file_with_a_list_for_a_tensor_raises_naming_the_file(tmp_path):
    # A value of another type than this version reads (here a list where a tensor belongs): the same ValueError naming
    # the file, not an AttributeError
    folder, _, adata = saved_model_folder(tmp_path)
    edit_state_file(folder, replace_random_state_with_a_list)

    with pytest.raises(ValueError) as error:
        load('SCVI', folder, adata=adata)
    assert_load_error_names(error, folder / STATE_FILE, 'Train the model again with this version and save it')


def set_saved_version(folder, version):
    """Write version into the folder's info file as the piano version that saved it."""
    path = folder / 'piano_model.json'
    info = json.loads(path.read_text())
    info['piano_version'] = version
    path.write_text(json.dumps(info))


def rename_the_state_file_as_in_an_earlier_format(folder):
    """Rename the state file to the earlier format's name, as in a folder saved before this format."""
    os.rename(folder / STATE_FILE, folder / 'model_state.pkl')


def add_a_setting_to_the_state_file(folder):
    """Add a setting this version does not know to the folder's state file, as a later version's save would hold."""
    edit_state_file(folder, add_a_setting)


@pytest.mark.parametrize('damage, path_in_message', [
    (rename_the_state_file_as_in_an_earlier_format, ''), (add_a_setting_to_the_state_file, STATE_FILE),
], ids=['earlier-format', 'other-settings'])
def test_load_error_names_the_saving_version_and_only_the_retrain_fix(tmp_path, damage, path_in_message):
    # A save of another piano version that this version cannot load: the error names that version, not this one, and
    # gives only the fix that works (training again), since no released piano version loads these saves
    folder, _, adata = saved_model_folder(tmp_path)
    damage(folder)
    set_saved_version(folder, '0.2.99')

    with pytest.raises(ValueError) as error:
        load('SCVI', folder, adata=adata)
    assert_load_error_names(error, folder / path_in_message, 'Train the model again with this version and save it',
                            saved_version='0.2.99')


def test_read_weights_only_of_a_missing_file_raises_naming_it(tmp_path):
    path = tmp_path / STATE_FILE

    with pytest.raises(ValueError, match='There is no file') as error:
        model_state.read_weights_only(path)
    assert str(path) in str(error.value)


def test_save_of_a_value_load_cannot_read_raises_before_writing(tmp_path):
    # Sparse continuous covariate categories, which the encodings keep as the obs values, of a type a weights-only load
    # refuses (pandas Timestamps): save() raises a ValueError naming the value and the fix, and writes nothing, instead
    # of writing a file that load() refuses
    adata = make_adata()
    adata.obs['day'] = pd.to_datetime(np.where(adata.obs['drug'] == 'A', '2026-01-01', '2026-01-02'))
    model = make_model('PIANO', adata, memory_mode='SparseCPU', sparse_continuous_covariate_keys=[('day', 'dose')])

    with pytest.raises(ValueError, match=r"encodings.*Timestamp.*astype\(str\)"):
        model.save(str(tmp_path / 'model'))
    assert not (tmp_path / 'model').exists()


def file_contents(folder):
    """Return {name: bytes} of the files in folder."""
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def test_refused_save_with_overwrite_leaves_the_earlier_save_unchanged(tmp_path):
    # save(overwrite=True) of a model that load() could not read raises before touching the folder, so the earlier
    # save there keeps the same files with the same contents
    folder, _, _ = saved_model_folder(tmp_path)
    before = file_contents(folder)
    adata = make_adata()
    adata.obs['day'] = pd.to_datetime(np.where(adata.obs['drug'] == 'A', '2026-01-01', '2026-01-02'))
    model = make_model('PIANO', adata, memory_mode='SparseCPU', sparse_continuous_covariate_keys=[('day', 'dose')])

    with pytest.raises(ValueError, match='Timestamp'):
        model.save(str(folder), overwrite=True)
    assert file_contents(folder) == before


@pytest.mark.parametrize('values, where', [
    ({'a': np.float64(1.0)}, 'a'),
    ({'a': {np.str_('x'): 1}}, r'a \(as a key\)'),
], ids=['numpy-float-value', 'numpy-str-key'])
def test_validate_saved_state_refuses_numpy_subclasses_of_builtins(values, where):
    # np.float64 and np.str_ subclass float and str, but a weights-only load refuses them, so types are compared exactly
    with pytest.raises(ValueError, match=f'value at {where} is a'):
        model_state.validate_saved_state(values)


def test_validate_saved_state_accepts_nested_builtins_and_tensors():
    model_state.validate_saved_state({
        'a': {'b': [1, 2.0, 'c', None, True], 'd': (torch.zeros(3), {'e': torch.ones(2, dtype=torch.uint8)})},
        'f': None,
    })


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_round_trip_keeps_the_history_of_every_train_call(tmp_path, class_name, kwargs):
    # history, as users read it, over two train() calls (SCVI: each metric and scvi-tools' kl_weight entry; PIANO: None)
    adata = make_adata()
    model = make_trained_model(class_name, adata, **kwargs)
    model.train(**{**TRAIN, 'max_epochs': 1})
    model.save(str(tmp_path / 'model'))

    loaded = load(class_name, tmp_path / 'model', adata=adata)

    assert_same_history(loaded.history, model.history)
    if class_name == 'SCVI':
        assert len(loaded.history['train_loss']) == TRAIN['max_epochs'] + 1 and 'kl_weight' in loaded.history


def test_state_file_holds_history_best_epoch_and_random_state_under_their_own_keys(tmp_path):
    # Each is its own entry of the file: the per-epoch history over all train() calls, the best epoch and torch's
    # random state after building the network (bytes)
    folder, model, _ = saved_model_folder(tmp_path)

    values = torch.load(folder / STATE_FILE, weights_only=True)

    assert {'history', 'best_epoch', 'random_state'} <= set(values)
    per_epoch = {name: list(frame[name]) for name, frame in model.history.items() if name != 'kl_weight'}
    assert values['history'] == per_epoch
    assert values['best_epoch'] == model._model_state.best_epoch
    assert values['random_state'].dtype == torch.uint8 and values['random_state'].numel() > 0


def saved_and_loaded_model(tmp_path, class_name, accelerator, **kwargs):
    """
    Train a small model of the class on accelerator, save it and load it on the same accelerator.

    :returns: The saved model, the loaded one and their AnnData.
    """
    adata = make_adata()
    model = make_model(class_name, adata, **kwargs)
    model.train(**{**TRAIN, 'accelerator': accelerator})
    model.save(str(tmp_path / 'model'))
    return model, load(class_name, tmp_path / 'model', adata=adata, accelerator=accelerator), adata


@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_loaded_exact_model_gives_bit_identical_latents(tmp_path, accelerator):
    model, loaded, adata = saved_and_loaded_model(tmp_path, 'SCVI', accelerator, exact=True)

    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())
    query = make_adata(n_cells=100, seed=1)
    assert np.array_equal(loaded.get_latent_representation(adata=query), model.get_latent_representation(adata=query))


@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_loaded_model_gives_bit_identical_counterfactuals(tmp_path, accelerator):
    # PIANO's counterfactuals (SCVI has none): marginal, the cells' own covariates and a chosen batch
    model, loaded, _ = saved_and_loaded_model(tmp_path, 'PIANO', accelerator)

    for covariates in ('marginal', None, {'batch': 'a'}):
        assert np.array_equal(loaded.get_counterfactuals(covariates=covariates),
                              model.get_counterfactuals(covariates=covariates)), covariates


@pytest.mark.parametrize('exact, accelerator', [
    pytest.param(False, 'cpu', id='fast-cpu'),
    pytest.param(True, 'cpu', id='exact-cpu'),
    # Fast training on a GPU is not deterministic by default, so only exact training is compared there
    pytest.param(True, 'gpu', marks=GPU, id='exact-gpu'),
])
def test_training_after_load_is_bit_identical_to_training_the_saved_model(tmp_path, exact, accelerator):
    # The saved random state and settings come back usable: one more epoch on the loaded model and on the saved one
    # gives bit-identical latents and history (exact training starts from the random state saved at construction)
    model, loaded, _ = saved_and_loaded_model(tmp_path, 'SCVI', accelerator, exact=exact)

    for one in (model, loaded):
        one.train(**{**TRAIN, 'max_epochs': 1, 'accelerator': accelerator})

    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())
    assert_same_history(loaded.history, model.history)


def random_generator_states():
    """Return Python's, numpy's and torch's CPU random generator states, in comparable form."""
    numpy_state = np.random.get_state()
    return random.getstate(), (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]), torch.get_rng_state()


# Guard (passes on master too, where load() builds nothing): load() now builds the network again, which must not draw
# from the caller's generators
@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_load_leaves_the_random_generators_unchanged(tmp_path, class_name, kwargs):
    folder, _, adata = saved_model_folder(tmp_path, class_name, **kwargs)
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    before = random_generator_states()

    load(class_name, folder, adata=adata)

    after = random_generator_states()
    assert after[:2] == before[:2]
    assert torch.equal(after[2], before[2])


# ---------------------------------------------------------------------------
# scVI's split after load: one bit per cell for each set in the file, and the indices in the cells' order in the data
# (the saved model lists them in the order training drew them)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('train_size', [None, 0.8])
@pytest.mark.parametrize('exact', [False, True], ids=['fast', 'exact'])
def test_loaded_split_holds_the_same_cells_in_data_order(tmp_path, exact, train_size):
    # 203 cells, so the masks are not a whole number of bytes
    adata = make_adata(n_cells=203)
    model = make_model('SCVI', adata, exact=exact)
    model.train(**TRAIN, train_size=train_size)
    model.save(str(tmp_path / 'model'))

    loaded = load('SCVI', tmp_path / 'model', adata=adata)

    assert_same_trained_state(loaded, model)
    assert np.array_equal(loaded.train_indices, in_data_order(model.train_indices, 203))
    assert np.array_equal(loaded.validation_indices, in_data_order(model.validation_indices, 203))


def test_round_trip_keeps_cells_in_neither_set(tmp_path):
    # With scvi-tools' default split, 9 cells and minibatches of 8, the last training minibatch (1 cell) is left out and
    # there are no validation cells: that cell is in neither set, after load too
    adata = make_adata(n_cells=9)
    model = make_model('SCVI', adata)
    model.train(**{**TRAIN, 'batch_size': 8})
    assert len(model.train_indices) + len(model.validation_indices) == 8
    model.save(str(tmp_path / 'model'))

    loaded = load('SCVI', tmp_path / 'model', adata=adata)

    assert_same_trained_state(loaded, model)


@pytest.mark.parametrize('name', ['train', 'validation'])
def test_state_file_holds_the_split_as_one_bit_per_cell(tmp_path, name):
    # The format chosen for the split: for each set, a uint8 tensor of packed bits, one per cell, set for its cells
    adata = make_adata(n_cells=203)
    model = make_trained_model('SCVI', adata)
    model.save(str(tmp_path / 'model'))

    mask = torch.load(tmp_path / 'model' / STATE_FILE, weights_only=True)[f'{name}_mask']

    assert mask.dtype == torch.uint8 and mask.numel() == math.ceil(203 / 8)
    expected = in_data_order(getattr(model, f'{name}_indices'), 203)
    assert np.array_equal(np.flatnonzero(np.unpackbits(mask.numpy())[:203]), expected)


def training_result_with_split(train_indices, validation_indices, n_obs):
    """Return a TrainingResult of one epoch with the given split, as a training call would leave it."""
    return trainer.TrainingResult(
        best_epoch=1, history=None, train_indices=np.asarray(train_indices),
        validation_indices=np.asarray(validation_indices), n_obs=n_obs,
    )


def test_saved_split_masks_hold_one_bit_per_cell_the_result_split(tmp_path):
    # The masks' length comes from the training result's n_obs, the number of cells in the training data
    # (here 20, set by hand, though the model has 640 cells), not from the model's data
    model = make_trained_model('SCVI')
    result = training_result_with_split(range(15), [15, 19], 20)
    model._model_state.keep_training_result(model._model_state.config, result)
    model.save(str(tmp_path / 'model'))

    values = torch.load(tmp_path / 'model' / STATE_FILE, weights_only=True)

    assert values['train_mask'].numel() == values['validation_mask'].numel() == math.ceil(20 / 8)
    assert np.flatnonzero(np.unpackbits(values['validation_mask'].numpy(), count=20)).tolist() == [15, 19]


@pytest.mark.parametrize('train_indices, validation_indices', [(range(15), [15, 20]), ([-1, *range(1, 15)], [15])],
                         ids=['past-the-end', 'negative'])
def test_keeping_a_split_outside_its_cells_raises(train_indices, validation_indices):
    # A split whose indices are not cells 0 to n_obs - 1 of the training data cannot be saved as masks: keeping
    # it raises at once, naming the set and the number of cells
    model = make_trained_model('SCVI')

    with pytest.raises(RuntimeError, match=r"indices hold cells from .* outside the 20 cells the split divided"):
        model._model_state.keep_training_result(
            model._model_state.config, training_result_with_split(train_indices, validation_indices, 20))


@pytest.mark.parametrize('train_indices, validation_indices', [(range(15), [15]), ([], [])],
                         ids=['with-cells', 'empty'])
def test_keeping_a_split_without_its_number_of_cells_raises(train_indices, validation_indices):
    # A split, even of no cells, whose result holds no number of cells cannot be saved as masks: keeping it raises at
    # once with its own message, not one about cells outside "None" cells
    model = make_trained_model('SCVI')

    with pytest.raises(RuntimeError, match=r"holds no number of cells \(n_obs\)") as error:
        model._model_state.keep_training_result(
            model._model_state.config, training_result_with_split(train_indices, validation_indices, None))
    assert 'None cells' not in str(error.value)


# ---------------------------------------------------------------------------
# SCVI's train_size: train() is per call, as in scvi-tools, so a loaded model splits by its own argument, not by the
# saved model's last one (200 cells: 180 training cells by default, 160 with train_size=0.8)
# ---------------------------------------------------------------------------
def split_sizes(model):
    """The numbers of training and validation cells of the model's last train() call."""
    return len(model.train_indices), len(model.validation_indices)


def test_loaded_model_splits_by_its_own_train_size(tmp_path):
    adata = make_adata(n_cells=200)
    model = make_model('SCVI', adata)
    model.train(**TRAIN, train_size=0.8)
    assert split_sizes(model) == (160, 40)
    model.save(str(tmp_path / 'model'))

    loaded = load('SCVI', tmp_path / 'model', adata=adata)
    loaded.train(**{**TRAIN, 'max_epochs': 1})
    assert split_sizes(loaded) == (180, 20)


# ---------------------------------------------------------------------------
# Saving where a save exists: without overwrite, a new save beside it; with overwrite=True, in place
# ---------------------------------------------------------------------------
def test_overwrite_hint_accounts_for_user_files_even_if_they_disappear(tmp_path, monkeypatch):
    model = make_model('SCVI', make_adata())
    folder = tmp_path / 'model'
    model.save(str(folder))
    user_file = folder / 'adata.h5ad'
    user_file.write_text('user data')
    find_files = piano.model._files.get_blocking_file_names

    def remove_user_file_after_detection(*args):
        names = find_files(*args)
        if user_file.name in names:
            user_file.unlink()
        return names

    monkeypatch.setattr(piano.model._files, 'get_blocking_file_names', remove_user_file_after_detection)
    with pytest.warns(UserWarning, match='adata.h5ad') as record:
        model.save(str(folder), save_anndata=True)

    assert not any('Pass overwrite=True' in str(warning.message) for warning in record)

@pytest.mark.parametrize('class_name', CLASSES)
def test_save_where_a_save_exists_writes_a_new_save_beside_it(tmp_path, monkeypatch, class_name):
    # Unlike scvi-tools, which raises: the first save stays as it was, and the new save goes to a new folder next to
    # it (in the same parent folder), named in a warning. The new folder's name format is not part of the API
    (tmp_path / 'cwd').mkdir()
    monkeypatch.chdir(tmp_path / 'cwd')
    adata = make_adata()
    model = make_model(class_name, adata)
    model.save(str(tmp_path / 'runs' / 'model'))
    untrained_latent = model.get_latent_representation()
    model.train(**TRAIN)

    with pytest.warns(UserWarning) as record:
        returned = model.save(str(tmp_path / 'runs' / 'model'))

    # Exactly one new entry in the parent folder, and nothing written anywhere else
    new_entries = set(os.listdir(tmp_path / 'runs')) - {'model'}
    assert len(new_entries) == 1
    new_save = tmp_path / 'runs' / new_entries.pop()
    assert set(os.listdir(tmp_path)) == {'cwd', 'runs'} and os.listdir(tmp_path / 'cwd') == []
    assert any(new_save.name in str(warning.message) for warning in record)
    assert any('Pass overwrite=True' in str(warning.message) for warning in record)
    # save() returns the folder it saved to
    assert os.path.samefile(returned, new_save)

    # The first save still loads to the untrained model, the new one to the trained model
    first = load(class_name, tmp_path / 'runs' / 'model', adata=adata)
    assert not first.is_trained
    assert np.array_equal(first.get_latent_representation(), untrained_latent)
    second = load(class_name, new_save, adata=adata)
    assert second.is_trained
    assert np.array_equal(second.get_latent_representation(), model.get_latent_representation())


@pytest.mark.parametrize('class_name', CLASSES)
def test_save_into_an_existing_empty_folder(tmp_path, class_name):
    # An empty folder holds no save, so the model is saved into it
    (tmp_path / 'model').mkdir()
    adata = make_adata()
    model = make_model(class_name, adata)
    model.save(str(tmp_path / 'model'))

    assert os.listdir(tmp_path) == ['model']
    loaded = load(class_name, tmp_path / 'model', adata=adata)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


@pytest.mark.parametrize('class_name', CLASSES)
def test_save_into_a_folder_of_user_files_keeps_them(tmp_path, class_name):
    # A folder that holds only the user's files holds no save, so the model is saved into it, beside those files, with
    # no warning
    (tmp_path / 'model').mkdir()
    (tmp_path / 'model' / 'notes.txt').write_text('my notes')
    adata = make_adata()
    model = make_model(class_name, adata)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        returned = model.save(str(tmp_path / 'model'))

    assert os.path.samefile(returned, tmp_path / 'model') and os.listdir(tmp_path) == ['model']
    assert (tmp_path / 'model' / 'notes.txt').read_text() == 'my notes'
    loaded = load(class_name, tmp_path / 'model', adata=adata)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


@pytest.mark.parametrize('class_name', CLASSES)
def test_overwrite_replaces_the_saved_model(tmp_path, class_name):
    adata = make_adata()
    model = make_model(class_name, adata)
    model.save(str(tmp_path / 'model'))
    model.train(**TRAIN)

    model.save(str(tmp_path / 'model'), overwrite=True)

    loaded = load(class_name, tmp_path / 'model', adata=adata)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())
    assert_same_trained_state(loaded, model)


@pytest.mark.parametrize('class_name', CLASSES)
def test_overwrite_keeps_unrelated_files(tmp_path, class_name):
    # overwrite=True replaces the earlier save, but never deletes a file of the user's in the folder
    model = make_model(class_name)
    model.save(str(tmp_path / 'model'))
    (tmp_path / 'model' / 'notes.txt').write_text('my notes')

    model.save(str(tmp_path / 'model'), overwrite=True)

    assert (tmp_path / 'model' / 'notes.txt').read_text() == 'my notes'


@pytest.mark.parametrize('class_name', CLASSES)
def test_overwrite_without_save_anndata_drops_the_saved_anndata(tmp_path, class_name):
    # A folder saved with the AnnData, then overwritten without it, gives no cells back at load (scvi-tools' overwrite
    # leaves files it does not write)
    model = make_model(class_name)
    model.save(str(tmp_path / 'model'), save_anndata=True)
    model.save(str(tmp_path / 'model'), overwrite=True)

    loaded = load(class_name, tmp_path / 'model')

    with pytest.raises(ValueError, match='adata'):
        loaded.get_latent_representation()


@pytest.mark.parametrize('class_name', CLASSES)
def test_save_creates_missing_parent_folders(tmp_path, class_name):
    # As in scvi-tools
    adata = make_adata()
    model = make_model(class_name, adata)
    model.save(str(tmp_path / 'runs' / 'first' / 'model'))

    loaded = load(class_name, tmp_path / 'runs' / 'first' / 'model', adata=adata)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


@pytest.mark.parametrize('class_name', CLASSES)
def test_save_with_prefix_loads_with_the_same_prefix(tmp_path, class_name):
    adata = make_adata()
    model = make_trained_model(class_name, adata)
    model.save(str(tmp_path / 'model'), prefix='run1_')

    loaded = load(class_name, tmp_path / 'model', adata=adata, prefix='run1_')
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


def test_save_with_a_path_separator_in_the_prefix_raises(tmp_path):
    model = make_model('SCVI')
    with pytest.raises(ValueError, match='prefix'):
        model.save(str(tmp_path / 'model'), prefix=f'run1{os.sep}')
    with pytest.raises(ValueError, match='prefix'):
        load('SCVI', tmp_path / 'model', prefix=f'run1{os.sep}')


# The names of the files a save writes, which the tests below give to files of the user's: the file layout is not part
# of the API, but files of the user's that happen to have these names must survive any save
SAVE_FILE_NAMES = ('piano_model.json', STATE_FILE, 'adata.h5ad')


@pytest.mark.parametrize('overwrite', [False, True])
def test_save_beside_user_files_with_the_save_file_names(tmp_path, overwrite):
    # A folder holding no save, but the user's own files named as the save's: they stay as they are, and the model goes
    # to a new folder beside it, named in a warning, also with overwrite=True (no earlier save owns them)
    (tmp_path / 'model').mkdir()
    for name in SAVE_FILE_NAMES[1:]:
        (tmp_path / 'model' / name).write_text('user data')
    adata = make_adata()
    model = make_model('SCVI', adata)

    with pytest.warns(UserWarning) as record:
        returned = model.save(str(tmp_path / 'model'), save_anndata=True, overwrite=overwrite)

    assert os.path.isabs(returned) and os.path.dirname(returned) == str(tmp_path)
    assert any(os.path.basename(returned) in str(warning.message) for warning in record)
    # As after a save that crashed before its info file: overwrite=True would not replace these files, so no warning
    # suggests it
    assert not any('Pass overwrite=True' in str(warning.message) for warning in record)
    assert sorted(os.listdir(tmp_path / 'model')) == sorted(SAVE_FILE_NAMES[1:])
    assert all((tmp_path / 'model' / name).read_text() == 'user data' for name in SAVE_FILE_NAMES[1:])
    loaded = load('SCVI', returned)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


def test_overwrite_keeps_a_user_file_with_the_anndata_file_name(tmp_path):
    # A save without its AnnData; the user then puts their own AnnData file into the folder under the name a saved
    # AnnData would have. overwrite=True without save_anndata replaces the save in place and keeps the user's file;
    # with save_anndata=True it would replace the user's file, so the model goes beside the folder instead
    adata = make_adata()
    model = make_model('SCVI', adata)
    model.save(str(tmp_path / 'model'))
    (tmp_path / 'model' / 'adata.h5ad').write_text('user data')
    model.train(**TRAIN)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        returned = model.save(str(tmp_path / 'model'), overwrite=True)
    assert returned == str(tmp_path / 'model')
    assert (tmp_path / 'model' / 'adata.h5ad').read_text() == 'user data'
    assert load('SCVI', tmp_path / 'model', adata=adata).is_trained

    with pytest.warns(UserWarning, match='adata.h5ad'):
        returned = model.save(str(tmp_path / 'model'), overwrite=True, save_anndata=True)
    assert returned != str(tmp_path / 'model')
    assert (tmp_path / 'model' / 'adata.h5ad').read_text() == 'user data'


def test_overwrite_after_the_user_removed_the_saved_anndata(tmp_path):
    # A save with its AnnData, whose AnnData file the user then deleted: overwrite=True still replaces the save
    adata = make_adata()
    model = make_model('SCVI', adata)
    model.save(str(tmp_path / 'model'), save_anndata=True)
    os.remove(tmp_path / 'model' / 'adata.h5ad')
    model.train(**TRAIN)

    model.save(str(tmp_path / 'model'), overwrite=True)

    assert load('SCVI', tmp_path / 'model', adata=adata).is_trained


def test_overwrite_removes_only_the_save_files_named_in_the_info_file(tmp_path):
    # An info file edited to list another file (here outside the folder) does not make overwrite=True remove it
    (tmp_path / 'victim.txt').write_text('user data')
    adata = make_adata()
    model = make_model('SCVI', adata)
    model.save(str(tmp_path / 'model'))
    info_path = tmp_path / 'model' / 'piano_model.json'
    info = json.loads(info_path.read_text())
    info['files'].append(os.path.join('..', 'victim.txt'))
    info_path.write_text(json.dumps(info))

    model.save(str(tmp_path / 'model'), overwrite=True)

    assert (tmp_path / 'victim.txt').read_text() == 'user data'
    assert not load('SCVI', tmp_path / 'model', adata=adata).is_trained


def test_save_onto_a_file_raises(tmp_path):
    (tmp_path / 'model').write_text('user data')
    with pytest.raises(ValueError, match='is a file'):
        make_model('SCVI').save(str(tmp_path / 'model'))
    assert (tmp_path / 'model').read_text() == 'user data'


def test_load_of_a_backed_model_with_an_in_memory_anndata_raises(tmp_path):
    # The message gives the fix for loading (read the AnnData backed), not the constructor's memory_mode
    make_adata().write_h5ad(tmp_path / 'adata.h5ad')
    model = make_model('SCVI', ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r'), memory_mode='backed')
    model.save(str(tmp_path / 'model'))

    with pytest.raises(ValueError, match=r"backed='r'"):
        load('SCVI', tmp_path / 'model', adata=make_adata())


@pytest.mark.parametrize('class_name', CLASSES)
@pytest.mark.parametrize('empty', [[], ()], ids=['list', 'tuple'])
def test_load_with_no_anndata_raises_value_error(tmp_path, class_name, empty):
    # load() checks its adata as creation does
    make_model(class_name).save(str(tmp_path / 'model'))

    with pytest.raises(ValueError, match='adata is empty: pass an AnnData or a non-empty list'):
        load(class_name, tmp_path / 'model', adata=empty)


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_with_a_file_path_raises_type_error(tmp_path, class_name):
    # An entry that is not an AnnData is a TypeError naming how to read the file, as at creation
    make_model(class_name).save(str(tmp_path / 'model'))

    with pytest.raises(TypeError, match='piano takes AnnData objects: read the file first'):
        load(class_name, tmp_path / 'model', adata=[str(tmp_path / 'adata.h5ad')])


def test_load_ignores_a_user_file_with_the_anndata_file_name(tmp_path):
    # A save without its AnnData, then a file of the user's under the saved AnnData's name: load does not take it
    adata = make_adata()
    make_model('SCVI', adata).save(str(tmp_path / 'model'))
    (tmp_path / 'model' / 'adata.h5ad').write_text('user data')

    assert load('SCVI', tmp_path / 'model').adata is None


def test_unreadable_info_file(tmp_path):
    # A truncated info file: load gives a clear ValueError, and a new save goes beside the folder, leaving it alone
    adata = make_adata()
    model = make_model('SCVI', adata)
    model.save(str(tmp_path / 'model'))
    info_path = tmp_path / 'model' / 'piano_model.json'
    info_path.write_text(info_path.read_text()[:20])

    with pytest.raises(ValueError, match='piano_model.json'):
        load('SCVI', tmp_path / 'model', adata=adata)
    with pytest.warns(UserWarning, match='piano_model.json'):
        returned = model.save(str(tmp_path / 'model'), overwrite=True)
    assert returned != str(tmp_path / 'model')
    assert not load('SCVI', returned, adata=adata).is_trained


def test_overwrite_that_fails_halfway_leaves_no_loadable_save(tmp_path, monkeypatch):
    # The earlier save is removed before the new one is written, so a failure in between leaves a folder that load()
    # refuses, never a mix of two saves
    adata = make_adata()
    model = make_model('SCVI', adata)
    model.save(str(tmp_path / 'model'))

    def fail(*args, **kwargs):
        raise OSError('disk full')

    # The state file cannot be written (as with a full disk)
    monkeypatch.setattr(torch, 'save', fail)
    with pytest.raises(OSError, match='disk full'):
        model.save(str(tmp_path / 'model'), overwrite=True)

    with pytest.raises(FileNotFoundError):
        load('SCVI', tmp_path / 'model', adata=adata)


def test_save_beside_takes_the_next_free_name(tmp_path, monkeypatch):
    # When the timestamped folder exists already (two saves in the same second), the next numbered one is used
    import piano.model._files
    monkeypatch.setattr(piano.model._files, '_timestamp', lambda: '20260101_000000')
    model = make_model('SCVI')
    model.save(str(tmp_path / 'model'))
    (tmp_path / 'model_20260101_000000').mkdir()

    with pytest.warns(UserWarning):
        returned = model.save(str(tmp_path / 'model'))

    assert returned == str(tmp_path / 'model_20260101_000000_1')
    assert os.listdir(tmp_path / 'model_20260101_000000') == []


# ---------------------------------------------------------------------------
# The AnnData at load: checked against the saved genes and columns; without one, the saved AnnData or none
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_load_with_other_cells_gives_their_latents(tmp_path, class_name, kwargs):
    # Another AnnData with the same genes and columns becomes the model's AnnData
    model = make_trained_model(class_name, **kwargs)
    model.save(str(tmp_path / 'model'))
    other = make_adata(n_cells=100, seed=1)

    loaded = load(class_name, tmp_path / 'model', adata=other)

    assert loaded.adata is other
    np.testing.assert_allclose(loaded.get_latent_representation(), model.get_latent_representation(adata=other),
                               rtol=1e-6, atol=1e-6)


def rename_genes(adata):
    adata.var_names = [f'other_gene_{i}' for i in range(adata.n_vars)]
    return adata


@pytest.mark.parametrize('make_other_genes, missing_genes', [
    # The message names the saved genes missing from the AnnData: all of them, or the 5 left out
    pytest.param(rename_genes, r'\bgene_0\b', id='other_names'),
    pytest.param(lambda adata: adata[:, :N_GENES - 5].copy(), r'\bgene_2[5-9]\b', id='fewer_genes'),
])
@pytest.mark.parametrize('class_name', CLASSES)
def test_load_with_other_genes_raises(tmp_path, class_name, make_other_genes, missing_genes):
    # scvi-tools raises for a different number of genes but only warns for other names of the same number; the plan
    # checks the genes, so both raise
    make_model(class_name).save(str(tmp_path / 'model'))
    with pytest.raises(ValueError, match=missing_genes):
        load(class_name, tmp_path / 'model', adata=make_other_genes(make_adata()))


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_with_genes_in_another_order_raises(tmp_path, class_name):
    # The genes must be the same and in the same order (scvi-tools only warns, and does not reorder); reordering is the
    # user's job, so the message says the order differs
    make_model(class_name).save(str(tmp_path / 'model'))
    reordered = make_adata()[:, list(reversed(range(N_GENES)))].copy()
    with pytest.raises(ValueError, match="model's genes in another order"):
        load(class_name, tmp_path / 'model', adata=reordered)


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_with_extra_genes_raises(tmp_path, class_name):
    # The same cells with 5 more genes after the saved ones: the message names the extra genes
    make_model(class_name).save(str(tmp_path / 'model'))
    adata = make_adata()
    counts = hstack([adata.X, make_adata(seed=1, n_genes=5).X], format='csr')
    extra = ad.AnnData(X=counts, obs=adata.obs.copy(), layers={'counts': counts.copy()})
    extra.var_names = [*adata.var_names, *[f'extra_gene_{i}' for i in range(5)]]
    with pytest.raises(ValueError, match=r'\bextra_gene_[0-4]\b'):
        load(class_name, tmp_path / 'model', adata=extra)


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_with_a_missing_column_raises(tmp_path, class_name):
    # scvi-tools raises a KeyError; the plan checks the columns at load with a ValueError naming the column
    make_model(class_name).save(str(tmp_path / 'model'))
    adata = make_adata()
    del adata.obs['batch']
    with pytest.raises(ValueError, match='batch'):
        load(class_name, tmp_path / 'model', adata=adata)


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_with_a_missing_layer_raises(tmp_path, class_name):
    make_model(class_name, layer='counts').save(str(tmp_path / 'model'))
    adata = make_adata()
    del adata.layers['counts']
    with pytest.raises(ValueError, match='counts'):
        load(class_name, tmp_path / 'model', adata=adata)


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_leaves_the_anndata_unchanged(tmp_path, class_name):
    # scvi-tools adds its own obs columns and uns entries to the AnnData at load; PIANO writes nothing into it
    make_trained_model(class_name).save(str(tmp_path / 'model'))
    adata = make_adata()
    expected = adata.copy()

    loaded = load(class_name, tmp_path / 'model', adata=adata)
    loaded.get_latent_representation()

    assert (adata.X != expected.X).nnz == 0
    pd.testing.assert_frame_equal(adata.obs, expected.obs)
    pd.testing.assert_frame_equal(adata.var, expected.var)
    assert set(adata.uns) == set(expected.uns) and set(adata.layers) == set(expected.layers)
    assert set(adata.obsm) == set(expected.obsm) and set(adata.obsp) == set(expected.obsp)


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_load_without_an_anndata_needs_one_for_latents(tmp_path, class_name, kwargs):
    # Without save_anndata the folder holds no cells, so latents need an AnnData; the model
    # itself loads, with its trained state
    adata = make_adata()
    model = make_trained_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'))

    loaded = load(class_name, tmp_path / 'model')

    assert loaded.adata is None
    assert_same_trained_state(loaded, model)
    with pytest.raises(ValueError, match='adata'):
        loaded.get_latent_representation()
    # Training needs the cells too
    with pytest.raises(ValueError, match='adata'):
        loaded.train(**TRAIN)
    np.testing.assert_allclose(loaded.get_latent_representation(adata=adata), model.get_latent_representation(),
                               rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_load_without_an_anndata_uses_the_saved_one(tmp_path, class_name, kwargs):
    # As in scvi-tools: with save_anndata=True, load(adata=None) uses the saved AnnData (a new object)
    adata = make_adata()
    model = make_trained_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'), save_anndata=True)

    loaded = load(class_name, tmp_path / 'model')

    assert loaded.adata is not None and loaded.adata is not adata
    assert list(loaded.adata.obs_names) == list(adata.obs_names)
    assert list(loaded.adata.var_names) == list(adata.var_names)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


@pytest.mark.parametrize('class_name', CLASSES)
def test_anndata_given_at_load_wins_over_the_saved_one(tmp_path, class_name):
    # As in scvi-tools
    model = make_trained_model(class_name)
    model.save(str(tmp_path / 'model'), save_anndata=True)
    other = make_adata(n_cells=100, seed=1)

    loaded = load(class_name, tmp_path / 'model', adata=other)

    assert loaded.adata is other
    assert loaded.get_latent_representation().shape == (100, NETWORK['n_latent'])


@pytest.mark.parametrize('column', ['batch', 'donor'])
def test_training_a_loaded_model_on_unseen_labels_raises(tmp_path, column):
    # The loaded model keeps the categories it was trained on, so train() refuses cells of a new batch or covariate
    # label, naming the column and label, instead of training them as unlabeled; latents of those cells still work (the
    # encoder does not read the covariates)
    adata = make_adata()
    make_trained_model('SCVI', adata, categorical_covariate_keys=['donor']).save(str(tmp_path / 'model'))
    other = make_adata(n_cells=100, seed=1)
    other.obs[column] = pd.Categorical(['new_label'] * 50 + list(adata.obs[column][:50]))

    loaded = load('SCVI', tmp_path / 'model', adata=other)

    with pytest.raises(ValueError, match=rf"{column}.*new_label"):
        loaded.train(**TRAIN)
    assert loaded.get_latent_representation().shape == (100, NETWORK['n_latent'])


def test_training_a_loaded_exact_model_on_a_missing_label_raises(tmp_path):
    # Exact scVI mode needs a label in every cell, also in the AnnData given to load: train() refuses a missing one
    make_model('SCVI', exact=True).save(str(tmp_path / 'model'))
    other = make_adata(n_cells=100, seed=1)
    other.obs['batch'] = pd.Categorical([None] + list(other.obs['batch'][1:]))

    loaded = load('SCVI', tmp_path / 'model', adata=other)

    with pytest.raises(ValueError, match="exact=True needs a label for every cell, but obs column 'batch' has missing"):
        loaded.train(**TRAIN)


def test_training_a_loaded_exact_model_on_unlabeled_cells_raises(tmp_path):
    # load() accepts the unlabeled value (a label of the saved encodings), but exact mode needs a label in every cell,
    # so train() refuses it before training
    make_model('SCVI', exact=True).save(str(tmp_path / 'model'))
    other = make_adata(n_cells=100, seed=1)
    other.obs['batch'] = pd.Categorical(['Unknown'] * 10 + list(other.obs['batch'][10:].astype(str)))

    loaded = load('SCVI', tmp_path / 'model', adata=other)

    with pytest.raises(ValueError, match="exact=True needs a label for every cell, but obs column 'batch'"):
        loaded.train(**TRAIN)


def test_default_max_epochs_after_load_follows_the_new_cells(tmp_path, monkeypatch):
    # As for a model built on them: train() without max_epochs takes scvi-tools' heuristic for the cells given to load
    # (here replaced by one epoch per 200 cells, so 200 cells train 1 epoch)
    import piano.model._scvi
    adata = make_adata()
    model = make_trained_model('SCVI', adata)
    model.save(str(tmp_path / 'model'))
    monkeypatch.setattr(piano.model._scvi, 'scvi_max_epochs', lambda n_cells: n_cells // 200)
    loaded = load('SCVI', tmp_path / 'model', adata=make_adata(n_cells=200, seed=1))

    loaded.train(**{key: value for key, value in TRAIN.items() if key != 'max_epochs'})

    assert len(loaded.history['train_loss']) == TRAIN['max_epochs'] + 1


def test_backed_model_round_trips_with_its_saved_anndata(tmp_path):
    # In memory_mode 'backed' the saved AnnData is read backed at load, as the model needs
    make_adata().write_h5ad(tmp_path / 'adata.h5ad')
    adata = ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')
    model = make_model('SCVI', adata, memory_mode='backed')
    model.train(**TRAIN)
    model.save(str(tmp_path / 'model'), save_anndata=True)

    loaded = load('SCVI', tmp_path / 'model')

    assert loaded.adata.isbacked
    np.testing.assert_allclose(loaded.get_latent_representation(), model.get_latent_representation(),
                               rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# Files: everything under dir_path; folders of the other class or of scvi-tools are refused
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('save_anndata', [False, True])
@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_save_and_load_write_only_under_dir_path(tmp_path, monkeypatch, class_name, kwargs, save_anndata):
    # The working directory, where logs or results would land by default, is an empty folder of its own
    (tmp_path / 'cwd').mkdir()
    monkeypatch.chdir(tmp_path / 'cwd')
    adata = make_adata()
    model = make_trained_model(class_name, adata, **kwargs)

    model.save(str(tmp_path / 'model'), save_anndata=save_anndata)
    loaded = load(class_name, tmp_path / 'model', adata=adata)
    loaded.get_latent_representation()

    outside = {path for path in paths_under(tmp_path)
               if path != 'cwd' and path != 'model' and not path.startswith('model' + os.sep)}
    assert outside == set()
    assert paths_under(tmp_path / 'model')


@pytest.mark.parametrize('saved_class, loading_class', [('PIANO', 'SCVI'), ('SCVI', 'PIANO')])
def test_load_of_the_other_class_folder_raises_naming_the_right_class(tmp_path, saved_class, loading_class):
    # scvi-tools raises a ValueError for a folder of another class; PIANO's message names the class to load it with
    adata = make_adata()
    make_model(saved_class, adata).save(str(tmp_path / 'model'))
    with pytest.raises(ValueError, match=rf'piano\.model\.{saved_class}'):
        load(loading_class, tmp_path / 'model', adata=adata)


class RenamedSCVI(piano.model.SCVI):
    """Another model class, so the class check is seen to name any class, not only SCVI and PIANO."""


def test_load_of_another_class_folder_raises_naming_it(tmp_path):
    adata = make_adata()
    make_model('SCVI', adata).save(str(tmp_path / 'scvi'))
    piano.settings.seed = SEED
    RenamedSCVI(adata, batch_key='batch', compile_model=False, **NETWORK).save(str(tmp_path / 'renamed'))

    with pytest.raises(ValueError, match=r'piano\.model\.RenamedSCVI'):
        piano.model.SCVI.load(str(tmp_path / 'renamed'), adata=adata, accelerator='cpu')
    with pytest.raises(ValueError, match=r'piano\.model\.SCVI'):
        RenamedSCVI.load(str(tmp_path / 'scvi'), adata=adata, accelerator='cpu')


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_of_a_missing_folder_raises(tmp_path, class_name):
    # scvi-tools raises a ValueError; PIANO raises Python's FileNotFoundError, naming the folder
    with pytest.raises(FileNotFoundError, match='no_such_model'):
        load(class_name, tmp_path / 'no_such_model', adata=make_adata())


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_of_an_empty_folder_raises_naming_the_missing_info_file(tmp_path, class_name):
    (tmp_path / 'empty').mkdir()
    with pytest.raises(FileNotFoundError, match=r'empty holds no model saved by piano \(piano_model\.json is '
                                                r'missing\): check dir_path and prefix'):
        load(class_name, tmp_path / 'empty', adata=make_adata())


@pytest.mark.parametrize('earlier_file', ['model_state.pkl', 'composer.pkl'])
@pytest.mark.parametrize('class_name', CLASSES)
def test_load_of_an_earlier_save_raises_naming_its_version(tmp_path, class_name, earlier_file):
    # A folder in an earlier save format: the info file, but a pickle instead of the state file. A ValueError naming the
    # missing file and the version that saved the folder
    adata = make_adata()
    make_model(class_name, adata).save(str(tmp_path / 'model'))
    os.rename(tmp_path / 'model' / STATE_FILE, tmp_path / 'model' / earlier_file)

    with pytest.raises(ValueError, match=r'model holds no model_state\.pt') as error:
        load(class_name, tmp_path / 'model', adata=adata)
    assert_load_error_names(error, tmp_path / 'model', 'Train the model again')


@pytest.mark.parametrize('class_name', CLASSES)
@pytest.mark.parametrize('memory_mode', [None, 'CPU'])
def test_round_trip_keeps_the_requested_memory_mode(tmp_path, class_name, memory_mode):
    # The constructor's memory_mode (None: train() picks one for its accelerator) is saved and loaded as given
    adata = make_adata()
    make_model(class_name, adata, memory_mode=memory_mode).save(str(tmp_path / 'model'))
    assert load(class_name, tmp_path / 'model', adata=adata)._requested_memory_mode == memory_mode


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_of_a_scvi_tools_folder_raises_not_supported(tmp_path, monkeypatch, class_name):
    # Loading folders saved by scvi-tools is not supported yet: a clear error, not a crash or a wrong model
    scvi = pytest.importorskip('scvi')
    monkeypatch.chdir(tmp_path)  # scvi-tools may write logs to the working directory
    adata = make_adata()
    scvi.settings.seed = SEED
    scvi_tools_adata = adata.copy()  # setup_anndata adds its fields to the AnnData
    scvi.model.SCVI.setup_anndata(scvi_tools_adata, batch_key='batch')
    scvi_tools_model = scvi.model.SCVI(scvi_tools_adata, **NETWORK)
    scvi_tools_model.train(max_epochs=1, batch_size=64, accelerator='cpu', enable_progress_bar=False)
    scvi_tools_model.save(str(tmp_path / 'scvi_tools_model'))

    with pytest.raises(NotImplementedError, match='(?i)scvi-tools'):
        load(class_name, tmp_path / 'scvi_tools_model', adata=adata)


# ---------------------------------------------------------------------------
# Loading without a GPU
# ---------------------------------------------------------------------------
@NO_GPU
@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_load_with_the_auto_accelerator_without_a_gpu_uses_the_cpu(tmp_path, class_name, kwargs):
    # load() may warn here, as train() does without a GPU; the test does not pin the warning
    adata = make_adata()
    model = make_trained_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'))

    loaded = load(class_name, tmp_path / 'model', adata=adata, accelerator='auto')

    assert torch.device(loaded.device) == torch.device('cpu')
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


@pytest.mark.parametrize('class_name', CLASSES)
def test_load_accepts_the_auto_device(tmp_path, class_name):
    # As in scvi-tools' load signature
    adata = make_adata()
    model = make_trained_model(class_name, adata)
    model.save(str(tmp_path / 'model'))

    loaded = load(class_name, tmp_path / 'model', adata=adata, device='auto')

    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


@NO_GPU
@pytest.mark.parametrize('accelerator', ['gpu', 'cuda'])
@pytest.mark.parametrize('class_name', CLASSES)
def test_load_with_a_gpu_accelerator_without_a_gpu_raises(tmp_path, class_name, accelerator):
    # As train() (scvi-tools raises Lightning's MisconfigurationException): a ValueError naming accelerator
    make_model(class_name).save(str(tmp_path / 'model'))
    with pytest.raises(ValueError, match='accelerator'):
        load(class_name, tmp_path / 'model', adata=make_adata(), accelerator=accelerator)


@GPU
@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_loaded_model_trains_on_any_accelerator_then_keeps_it(tmp_path, class_name, kwargs):
    # A save holds no training data, so the first train() after load picks its accelerator freely, here another than
    # the saved model's and the load's; later calls keep it, as for a model that was never saved
    adata = make_adata()
    make_trained_model(class_name, adata, **kwargs).save(str(tmp_path / 'model'))
    loaded = load(class_name, tmp_path / 'model', adata=adata)

    loaded.train(**{**TRAIN, 'max_epochs': 1, 'accelerator': 'gpu'})

    assert torch.device(loaded.device).type == 'cuda'
    with pytest.raises(ValueError, match='accelerator'):
        loaded.train(**{**TRAIN, 'max_epochs': 1})


# Repository root, put on the subprocess's PYTHONPATH so that it imports this checkout of piano
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Loads a saved model in a process that sees no GPU and writes its latents and device; argv: class name, model folder,
# AnnData file, output file
LOAD_WITHOUT_GPU_SCRIPT = """
import sys
import anndata as ad
import numpy as np
import torch
import piano.model
class_name, dir_path, adata_path, output_path = sys.argv[1:]
assert not torch.cuda.is_available()
loaded = getattr(piano.model, class_name).load(dir_path, adata=ad.read_h5ad(adata_path), accelerator='cpu')
np.save(output_path, loaded.get_latent_representation())
print('DEVICE', torch.device(loaded.device))
"""


def run_without_gpu(working_directory, *arguments):
    """
    Run LOAD_WITHOUT_GPU_SCRIPT in a fresh process that sees no CUDA GPU (as on a CPU-only node), in working_directory;
    return its stdout.
    """
    python_path = os.pathsep.join(filter(None, [REPO_ROOT, os.environ.get('PYTHONPATH')]))
    result = subprocess.run(
        [sys.executable, '-c', LOAD_WITHOUT_GPU_SCRIPT, *map(str, arguments)], cwd=working_directory,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': python_path}, capture_output=True, text=True,
        timeout=600,
        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)),  # No core dump if the process crashes
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@GPU
@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_model_trained_on_a_gpu_loads_without_one(tmp_path, class_name, kwargs):
    # Trained and saved on the GPU, then loaded and used in a process without a GPU. FP32 matmuls (SCVI's default; PIANO
    # defaults to TF32 on the GPU), so the GPU latent is comparable with the CPU one at this tolerance
    adata = make_adata()
    model = make_model(class_name, adata, matmul_precision='highest', **kwargs)
    model.train(**{**TRAIN, 'accelerator': 'gpu'})
    latent = model.get_latent_representation()
    model.save(str(tmp_path / 'model'))
    adata.write_h5ad(tmp_path / 'adata.h5ad')

    stdout = run_without_gpu(tmp_path, class_name, tmp_path / 'model', tmp_path / 'adata.h5ad', tmp_path / 'latent.npy')

    assert 'DEVICE cpu' in stdout
    np.testing.assert_allclose(np.load(tmp_path / 'latent.npy'), latent, rtol=1e-4, atol=1e-4)
