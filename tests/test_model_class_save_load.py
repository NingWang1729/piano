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
# returns a model of that class.

import json
import os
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
from piano import Composer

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

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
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
    Poisson counts in X and in layers['counts'], with a batch column, a donor column and a continuous covariate.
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
    """is_trained, the per-epoch history and the training/validation split as in the saved model."""
    assert loaded.is_trained == model.is_trained
    assert_same_history(loaded.history, model.history)
    for name in ('train_indices', 'validation_indices'):
        expected = getattr(model, name)
        if expected is None:
            assert getattr(loaded, name) is None, name
        else:
            assert np.array_equal(np.asarray(getattr(loaded, name)), np.asarray(expected)), name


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


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_round_trip_after_training_gives_identical_latents_and_state(tmp_path, class_name, kwargs):
    adata = make_adata()
    model = make_trained_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'))

    loaded = load(class_name, tmp_path / 'model', adata=adata)

    assert type(loaded) is model_class(class_name)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())
    assert loaded.is_trained
    assert_same_trained_state(loaded, model)
    # The AnnData given at load is the model's AnnData, as in scvi-tools
    assert loaded.adata is adata


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_round_trip_keeps_layer_and_covariates(tmp_path, class_name, kwargs):
    # The constructor settings survive: the loaded model reads the counts layer (X holds log values, which are not
    # counts) and the same covariates, so new cells embed as in the saved model, and a missing covariate column raises
    settings = {'layer': 'counts', 'categorical_covariate_keys': ['donor'], 'continuous_covariate_keys': ['depth'],
                **kwargs}
    adata = make_adata()
    adata.X = csr_matrix(np.log1p(adata.X.toarray()))
    model = make_trained_model(class_name, adata, **settings)
    model.save(str(tmp_path / 'model'))
    query = make_adata(n_cells=100, seed=1)
    query.X = csr_matrix(np.log1p(query.X.toarray()))

    loaded = load(class_name, tmp_path / 'model', adata=adata)

    np.testing.assert_allclose(loaded.get_latent_representation(adata=query),
                               model.get_latent_representation(adata=query), rtol=1e-6, atol=1e-6)
    del query.obs['donor']
    with pytest.raises(ValueError, match='donor'):
        loaded.get_latent_representation(adata=query)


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
    model = make_trained_model(class_name, adata, **kwargs)
    model.save(str(tmp_path / 'model'))
    loaded = load(class_name, tmp_path / 'model', adata=adata)

    loaded.train(**{**TRAIN, 'max_epochs': 1})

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
    # The output settings the model class sets on its Composer survive the round trip: train(checkpoint_dir=...) writes
    # its documented files into checkpoint_dir itself, not into a subfolder, as before saving
    adata = make_adata()
    make_trained_model('SCVI', adata).save(str(tmp_path / 'model'))
    loaded = load('SCVI', tmp_path / 'model', adata=adata)

    loaded.train(**{**TRAIN, 'max_epochs': 1}, checkpoint_dir=str(tmp_path / 'checkpoints'))

    files = os.listdir(tmp_path / 'checkpoints')
    assert 'model_last.pt' in files and 'model_checkpoint.pt' in files
    assert all(os.path.isfile(tmp_path / 'checkpoints' / name) for name in files)


@pytest.mark.parametrize('class_name', CLASSES)
def test_saved_composer_pickle_loads_as_a_plain_composer(class_name, tmp_path, capfd):
    # The output settings of the model class's train() calls (training files in checkpoint_dir itself, its own epoch
    # lines, no notes, no minibatch bar) are not in the saved pickle: the Composer that Composer.load gives trains with
    # the Composer's output (files in outdir/checkpoints, its notes and lines, the bar labeled from epoch 0), and the
    # saved model keeps its own output
    adata = make_adata()
    model = make_model(class_name, adata)
    model.train(**TRAIN, checkpoint_dir=str(tmp_path / 'model_checkpoints'))
    model.save(str(tmp_path / 'model'))

    pianist = Composer.load(tmp_path / 'model' / 'composer.pkl', device='cpu')
    # A loaded Composer holds no training AnnDatas and has no public way to take new ones; the model classes' load()
    # attaches them with this private method, so the test does the same to train the loaded Composer
    pianist._set_training_adatas([adata])
    pianist.configure_training(outdir=str(tmp_path / 'composer'), max_epochs=1)
    capfd.readouterr()
    pianist.train()
    captured = capfd.readouterr()

    assert 'model_last.pt' in os.listdir(tmp_path / 'composer' / 'checkpoints')
    assert 'Training ' in captured.out and 'saved to' in captured.out
    assert 'Epoch 1/1:' not in captured.out and 'Time:' not in captured.out
    assert 'Epoch 0/1: ' in captured.err
    model.train(**{**TRAIN, 'max_epochs': 1}, checkpoint_dir=str(tmp_path / 'checkpoints'))
    assert 'model_last.pt' in os.listdir(tmp_path / 'checkpoints')


# Each class's default train() batch size, which the Composer pickle of an untrained save holds
DEFAULT_TRAIN_BATCH_SIZES = {'SCVI': 128, 'PIANO': 512}


def saved_composer_batch_size(model, dir_path):
    """The batch size of the Composer pickle that saving model to dir_path writes, read back with Composer.load."""
    model.save(str(dir_path))
    return Composer.load(dir_path / 'composer.pkl', device='cpu').batch_size


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_untrained_save_holds_the_default_train_batch_size(tmp_path, class_name, kwargs):
    # Composer.load on an untrained save, then train(), trains with the class's default batch size, not a placeholder
    model = make_model(class_name, **kwargs)

    assert saved_composer_batch_size(model, tmp_path / 'model') == DEFAULT_TRAIN_BATCH_SIZES[class_name]


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_trained_save_holds_the_batch_size_train_used(tmp_path, class_name, kwargs):
    # Coverage: a trained save keeps train()'s batch size (TRAIN's), not the class default
    model = make_trained_model(class_name, **kwargs)

    assert saved_composer_batch_size(model, tmp_path / 'model') == TRAIN['batch_size']


@pytest.mark.parametrize('class_name, kwargs', MODELS)
def test_untrained_save_on_fewer_cells_than_the_default_batch_size(tmp_path, class_name, kwargs):
    # 100 cells are fewer than both default batch sizes: construction still works (no batch check before train()), and
    # the save still holds the default
    model = make_model(class_name, make_adata(n_cells=100), **kwargs)

    assert saved_composer_batch_size(model, tmp_path / 'model') == DEFAULT_TRAIN_BATCH_SIZES[class_name]
    model.train(**TRAIN)


# ---------------------------------------------------------------------------
# SCVI's train_size: the Composer pickle keeps the last call's value, but train() is per call, as in scvi-tools, so a
# loaded model splits by its own argument (200 cells: 180 training cells by default, 160 with train_size=0.8)
# ---------------------------------------------------------------------------
def split_sizes(model):
    """The numbers of training and validation cells of the model's last train() call."""
    return len(model.train_indices), len(model.validation_indices)


def test_save_keeps_train_size_and_the_loaded_model_splits_by_its_own(tmp_path):
    adata = make_adata(n_cells=200)
    model = make_model('SCVI', adata)
    model.train(**TRAIN, train_size=0.8)
    assert split_sizes(model) == (160, 40)
    model.save(str(tmp_path / 'model'))

    assert Composer.load(tmp_path / 'model' / 'composer.pkl', device='cpu').train_size == 0.8
    loaded = load('SCVI', tmp_path / 'model', adata=adata)
    loaded.train(**{**TRAIN, 'max_epochs': 1})
    assert split_sizes(loaded) == (180, 20)


# ---------------------------------------------------------------------------
# Saving where a save exists: without overwrite, a new save beside it; with overwrite=True, in place
# ---------------------------------------------------------------------------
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
SAVE_FILE_NAMES = ('piano_model.json', 'composer.pkl', 'adata.h5ad')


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

    monkeypatch.setattr(Composer, 'save', fail)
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
    # Without save_anndata the folder holds no cells, so latents need an AnnData, as for a loaded Composer; the model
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


# ---------------------------------------------------------------------------
# Composer pickles stay supported next to the model folders (coverage: these pass before the model classes exist)
# ---------------------------------------------------------------------------
def train_composer(tmp_path, adata):
    """A Composer trained for one epoch on the CPU, its checkpoints under tmp_path."""
    pianist = Composer(adata, memory_mode='CPU', compile_model=False, categorical_covariate_keys=['batch'],
                       max_epochs=1, batch_size=64, early_stopping=False, deterministic=False,
                       outdir=str(tmp_path / 'results'))
    pianist.run_pipeline()
    return pianist


def test_composer_pickle_round_trip_still_works(tmp_path):
    adata = make_adata()
    pianist = train_composer(tmp_path, adata)
    pianist.save(tmp_path / 'pianist.pkl')

    loaded = Composer.load(tmp_path / 'pianist.pkl')

    np.testing.assert_allclose(loaded.get_latent_representation(adata), pianist.get_latent_representation(adata),
                               rtol=1e-5, atol=1e-5)
