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

# Tests that piano's warnings point at the user's line (warning.filename is this file), however deep in piano they are
# raised: under piano.model.SCVI and piano.model.PIANO, in the training plans, and in the Composer. Also tests of
# piano._warnings.warn, the helper that finds the user's frame. Further location tests of single warnings are in the
# test files of their features (grep "filename == __file__").

import inspect
import os
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano
import piano.model
from piano import Composer

N_CELLS = 64
N_GENES = 20
# Small explicit settings, so the tests run in seconds: a small network, CPU memory mode, uncompiled, nondeterministic
SMALL_NETWORK = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 2}
SMALL_SETUP = {'memory_mode': 'CPU', 'compile_model': False, 'deterministic': False}
SMALL_TRAINING = {'max_epochs': 1, 'batch_size': 16, 'accelerator': 'cpu'}
MODEL_CLASSES = [piano.model.SCVI, piano.model.PIANO]
MODEL_CLASS_IDS = ['SCVI', 'PIANO']
NO_GPU = pytest.mark.skipif(torch.cuda.is_available(), reason='checks the behavior without a GPU')


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch covariate; a small model of either class; the files the warnings point at
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
        'cell_type': pd.Categorical(rng.choice(['t1', 't2'], N_CELLS)),
        'drug': rng.choice(['A', 'B'], N_CELLS),
        'dose': rng.uniform(size=N_CELLS),
    }, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(model_class, adata=None, **kwargs):
    # The batch covariate is batch_key in both classes (PIANO uses it as its first categorical covariate)
    kwargs.setdefault('batch_key', 'batch')
    settings = {**SMALL_SETUP, **SMALL_NETWORK, **kwargs}
    return model_class(make_adata() if adata is None else adata, **settings)


def make_composer(adata=None, **kwargs):
    kwargs.setdefault('categorical_covariate_keys', ['batch'])
    return Composer(make_adata() if adata is None else adata, **SMALL_SETUP, n_hidden=8, n_layers=1, latent_size=2,
                    max_epochs=1, batch_size=16, early_stopping=False, outdir=None, **kwargs)


def warning_files(record, text):
    """The files the warnings in record whose message holds text point at."""
    return [warning.filename for warning in record if text in str(warning.message)]


# ---------------------------------------------------------------------------
# Model class construction
# ---------------------------------------------------------------------------
@NO_GPU
@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_construction_memory_mode_fallback_points_at_the_call(model_class):
    # A GPU memory mode without a GPU falls back to the CPU one when the Composer is built
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(model_class, memory_mode='GPU')
    assert warning_files(record, "memory_mode='GPU' needs a CUDA GPU") == [__file__]


@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_construction_missing_covariate_values_point_at_the_call(model_class):
    adata = make_adata()
    adata.obs['batch'] = adata.obs['batch'].astype(object)
    adata.obs.iloc[:3, adata.obs.columns.get_loc('batch')] = np.nan
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(model_class, adata)
    assert warning_files(record, "missing values, encoded as 'Unknown' (no label)") == [__file__]


@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_construction_mixed_int_float_covariate_points_at_the_call(model_class):
    # Whole numbers only, so the column gets this warning and not the non-whole float one
    adata = make_adata()
    adata.obs['level'] = pd.Series([1 if i % 2 else 2.0 for i in range(N_CELLS)], index=adata.obs_names, dtype=object)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(model_class, adata, categorical_covariate_keys=['level'])
    assert warning_files(record, 'mixes int and float values') == [__file__]


@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_construction_non_whole_float_covariate_points_at_the_call(model_class):
    adata = make_adata()
    adata.obs['level'] = np.where(np.arange(N_CELLS) % 2, 0.5, 1.5)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(model_class, adata, categorical_covariate_keys=['level'])
    assert warning_files(record, 'not all whole numbers') == [__file__]


@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_construction_unapplied_hvg_mask_points_at_the_call(model_class):
    adata = make_adata()
    adata.var['highly_variable'] = np.arange(N_GENES) < N_GENES // 2
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(model_class, adata)
    assert warning_files(record, "var['highly_variable'] column with False values") == [__file__]


def test_piano_stratify_column_without_samples_per_class_points_at_the_call():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(piano.model.PIANO, stratify_column='cell_type')
    assert warning_files(record, 'samples_per_class is None') == [__file__]


def test_piano_duplicate_batch_key_points_at_the_call():
    # Coverage: this warning already points at the user's PIANO(...)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(piano.model.PIANO, categorical_covariate_keys=['batch'])
    assert warning_files(record, 'is also in categorical_covariate_keys') == [__file__]


def test_scvi_labels_key_points_at_the_call():
    # Coverage: this warning already points at the user's SCVI(...)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(piano.model.SCVI, labels_key='cell_type')
    assert warning_files(record, 'labels_key=') == [__file__]


# ---------------------------------------------------------------------------
# Model class training
# ---------------------------------------------------------------------------
@NO_GPU
@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_train_auto_accelerator_without_gpu_points_at_the_call(model_class):
    # SCVI: coverage (already points at the call); PIANO: fails on the parent, as its train() is one level deeper
    model = make_model(model_class)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.train(**{**SMALL_TRAINING, 'accelerator': 'auto'})
    assert warning_files(record, 'No CUDA GPU is available') == [__file__]


@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_train_clipped_counts_point_at_the_call(model_class):
    # The training data are built (and their counts clipped to uint16) when train() starts
    adata = make_adata()
    adata.X[0, 0] = 70_000
    model = make_model(model_class, adata)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.train(**SMALL_TRAINING)
    assert warning_files(record, 'the largest uint16 value; clipping') == [__file__]


@pytest.mark.parametrize('model_class, settings', [
    (piano.model.SCVI, {}), (piano.model.SCVI, {'exact': True}), (piano.model.PIANO, {}),
], ids=['SCVI', 'SCVI-exact', 'PIANO'])
def test_train_unsaved_checkpoint_epochs_point_at_the_call(tmp_path, model_class, settings):
    # No epoch improves by min_delta, so early stopping ends training after 2 epochs, before epoch 4 is saved
    model = make_model(model_class, **settings)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.train(**{**SMALL_TRAINING, 'max_epochs': 5}, early_stopping=True, early_stopping_patience=1,
                    early_stopping_min_delta=1e9, checkpoint_dir=tmp_path, checkpoint_epochs=[1, 4])
    assert warning_files(record, 'were not saved') == [__file__]


# ---------------------------------------------------------------------------
# Model class latents of a query
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_latents_unseen_labels_point_at_the_call(model_class):
    model = make_model(model_class)
    query = make_adata(seed=1)
    query.obs['batch'] = pd.Categorical(np.where(np.arange(N_CELLS) % 2, 'a', 'c'))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.get_latent_representation(query)
    assert warning_files(record, 'values not seen in training') == [__file__]


@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_latents_missing_covariate_values_point_at_the_call(model_class):
    model = make_model(model_class)
    query = make_adata(seed=1)
    query.obs['batch'] = query.obs['batch'].astype(object)
    query.obs.iloc[:3, query.obs.columns.get_loc('batch')] = np.nan
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.get_latent_representation(query)
    assert warning_files(record, "missing values, encoded as 'Unknown' (no label)") == [__file__]


@pytest.mark.parametrize('model_class', MODEL_CLASSES, ids=MODEL_CLASS_IDS)
def test_latents_reordered_genes_point_at_the_call(model_class):
    model = make_model(model_class)
    query = make_adata(seed=1)
    query = query[:, query.var_names[::-1]].copy()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.get_latent_representation(query)
    assert warning_files(record, "adata has other genes than the model's") == [__file__]


def test_piano_counterfactual_reordered_genes_point_at_the_call():
    model = make_model(piano.model.PIANO)
    query = make_adata(seed=1)
    query = query[:, query.var_names[::-1]].copy()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.get_counterfactual(query, batch_size=16)
    assert warning_files(record, "adata has other genes than the model's") == [__file__]


def test_piano_latents_unseen_sparse_categories_point_at_the_call():
    model = make_model(piano.model.PIANO, memory_mode='SparseCPU', sparse_continuous_covariate_keys=[('drug', 'dose')])
    query = make_adata(seed=1)
    query.obs['drug'] = np.where(np.arange(N_CELLS) % 2, 'A', 'C')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.get_latent_representation(query)
    assert warning_files(record, 'zeros in every column of this covariate') == [__file__]


# ---------------------------------------------------------------------------
# Model class save and load
# ---------------------------------------------------------------------------
def test_save_beside_an_earlier_save_points_at_the_call(tmp_path):
    # Coverage: this warning already points at the user's save()
    model = make_model(piano.model.SCVI)
    model.save(tmp_path / 'model')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.save(tmp_path / 'model')
    assert warning_files(record, 'already holds') == [__file__]


@NO_GPU
def test_load_auto_accelerator_without_gpu_points_at_the_call(tmp_path):
    # Coverage: this warning already points at the user's load()
    make_model(piano.model.SCVI).save(tmp_path / 'model')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        piano.model.SCVI.load(tmp_path / 'model', adata=make_adata())
    assert warning_files(record, 'No CUDA GPU is available') == [__file__]


# ---------------------------------------------------------------------------
# Composer warnings that pointed into piano before (no or a too small stacklevel)
# ---------------------------------------------------------------------------
def test_composer_mixed_int_float_covariate_points_at_the_call():
    adata = make_adata()
    adata.obs['level'] = pd.Series([1 if i % 2 else 2.0 for i in range(N_CELLS)], index=adata.obs_names, dtype=object)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_composer(adata, categorical_covariate_keys=['level'])
    assert warning_files(record, 'mixes int and float values') == [__file__]


def test_composer_non_whole_float_covariate_points_at_the_call():
    adata = make_adata()
    adata.obs['level'] = np.where(np.arange(N_CELLS) % 2, 0.5, 1.5)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_composer(adata, categorical_covariate_keys=['level'])
    assert warning_files(record, 'not all whole numbers') == [__file__]


def test_composer_stratify_column_without_samples_per_class_points_at_the_call():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_composer(stratify_column='cell_type')
    assert warning_files(record, 'samples_per_class is None') == [__file__]


def test_composer_clipped_counts_point_at_the_call():
    adata = make_adata()
    adata.X[0, 0] = 70_000
    pianist = make_composer(adata)
    pianist.initialize_features()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        pianist.prepare_data()
    assert warning_files(record, 'the largest uint16 value; clipping') == [__file__]


# ---------------------------------------------------------------------------
# A warning raised in code that a library calls back
# ---------------------------------------------------------------------------
def test_backed_counts_clipped_points_into_piano(tmp_path):
    # Coverage: raised as torch's DataLoader reads a batch (maybe in a worker process, with no user frame above it),
    # so it points at piano's dataset rather than into torch. Backed mode reads a .h5ad file, written to tmp_path
    adata = make_adata()
    adata.X[0, 0] = 70_000
    adata.write_h5ad(tmp_path / 'counts.h5ad')
    model = make_model(piano.model.SCVI, ad.read_h5ad(tmp_path / 'counts.h5ad', backed='r'), memory_mode='backed')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.train(**SMALL_TRAINING)
    files = warning_files(record, 'backed mode clips them')
    assert files and set(files) == {os.path.join(os.path.dirname(piano.__file__), 'utils', 'data.py')}


# ---------------------------------------------------------------------------
# Gene sets
# ---------------------------------------------------------------------------
def test_read_gene_set_genes_missing_genes_point_at_the_call(tmp_path):
    # One gene of the set is not in the data; the gene set file is written to tmp_path
    adata = make_adata()
    path = tmp_path / 'gene_set.csv'
    path.write_text('gene_0\ngene_1\nnot_a_gene\n')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        piano.read_gene_set_genes(adata.var_names, str(path))
    assert warning_files(record, 'are not in the data') == [__file__]


# ---------------------------------------------------------------------------
# piano._warnings.warn. Imported in each test, so that the tests above fail for their own reason without the module.
# Code "inside piano" is compiled with a file name in the piano package and a piano module name
# ---------------------------------------------------------------------------
PIANO_DIR = os.path.dirname(piano.__file__)
NESTED_HELPERS = '''
from piano._warnings import warn

def inner(message, category):
    warn(message, category)

def outer(message, category):
    inner(message, category)
'''


def compile_piano_module(source, file_name, module_name):
    """
    The namespace of source run as if it were the module module_name, in the file file_name of the piano package (or
    at file_name itself, for an absolute path: os.path.join keeps it).
    """
    namespace = {'__name__': module_name}
    exec(compile(source, os.path.join(PIANO_DIR, file_name), 'exec'), namespace)
    return namespace


def test_warn_from_nested_piano_helpers_points_at_the_caller():
    helpers = compile_piano_module(NESTED_HELPERS, '_test_nested_helpers.py', 'piano._test_nested_helpers')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        line = inspect.currentframe().f_lineno + 1
        helpers['outer']('from deep inside piano', UserWarning)
    assert [(warning.filename, warning.lineno) for warning in record] == [(__file__, line)]


def test_warn_called_by_the_user_points_at_the_call():
    from piano._warnings import warn

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        line = inspect.currentframe().f_lineno + 1
        warn('called directly')
    assert [(warning.filename, warning.lineno) for warning in record] == [(__file__, line)]


@pytest.mark.parametrize('category', [UserWarning, DeprecationWarning, RuntimeWarning])
def test_warn_passes_the_category_through(category):
    helpers = compile_piano_module(NESTED_HELPERS, '_test_nested_helpers.py', 'piano._test_nested_helpers')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        helpers['outer']('a warning', category)
    assert [warning.category for warning in record] == [category]
    assert str(record[0].message) == 'a warning'


def test_warn_defaults_to_user_warning():
    from piano._warnings import warn

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        warn('no category')
    assert [warning.category for warning in record] == [UserWarning]


@pytest.mark.parametrize('module_name', ['piano.__main__', '__main__'], ids=['imported', 'run_as_script'])
def test_warn_from_the_command_line_module_points_at_its_line(module_name):
    # piano/__main__.py is the user's entry point, so it counts as outside piano: its warnings point at its own lines,
    # whether it is imported or run with python -m piano (module name '__main__')
    helpers = compile_piano_module(NESTED_HELPERS, '_test_nested_helpers.py', 'piano._test_nested_helpers')
    cli_source = '\n'.join(['def main(helpers):', "    helpers['outer']('from the command line', UserWarning)"])
    cli = compile_piano_module(cli_source, '__main__.py', module_name)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        cli['main'](helpers)
    assert [(warning.filename, warning.lineno) for warning in record] == [(os.path.join(PIANO_DIR, '__main__.py'), 2)]


def test_warn_from_a_sibling_folder_of_piano_points_at_its_line():
    # A folder whose name starts with the package folder's (piano_extras beside piano) is outside piano
    helpers = compile_piano_module(NESTED_HELPERS, '_test_nested_helpers.py', 'piano._test_nested_helpers')
    user_file = os.path.join(PIANO_DIR + '_extras', 'user.py')
    user_source = '\n'.join(['def main(helpers):', "    helpers['outer']('from beside piano', UserWarning)"])
    user = compile_piano_module(user_source, user_file, 'piano_extras.user')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        user['main'](helpers)
    assert [(warning.filename, warning.lineno) for warning in record] == [(user_file, 2)]
