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

import re
import types
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano.model
from piano.core import adata_checks
from piano.core.config import build_config
from piano.core.counterfactuals import validate_counterfactual_query
from piano.core.model_factory import model_implementation
from piano.utils.covariates import encode_categorical_covariates, encode_sparse_continuous_covariates
from settings_helpers import config_arguments

# The expected messages are copied as text; the model class cases pin that creating (and training) a model raises and
# warns the same messages as the functions of piano.core.adata_checks.

N_CELLS = 12
N_GENES = 5

# Small explicit settings on the CPU, so the model class cases are cheap and the default network is not built
SMALL = {
    'n_hidden': 8, 'n_layers': 1, 'latent_size': 2, 'batch_size': 4, 'max_epochs': 1, 'memory_mode': 'CPU',
    'compile_model': False, 'deterministic': False, 'outdir': None, 'categorical_covariate_keys': ['batch'],
}
# SMALL's settings that the model classes' constructors take, under their names
MODEL_CLASS_SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 2, 'memory_mode': 'CPU', 'compile_model': False,
                     'categorical_covariate_keys': ['batch']}
# The settings of the cases that the model classes take in train(), not in their constructors
TRAIN_SETTINGS = ('batch_size', 'train_size', 'early_stopping', 'checkpoint_epochs', 'drop_last')
# The front ends of the training checks: the check functions themselves, and creating a model of a model class
FRONT_ENDS = ['adata_checks', 'model class']
# scVI mode with its batch column, and exact scVI mode, which needs a seed
SCVI = {'mode': 'scvi', 'batch_key': 'batch', 'categorical_covariate_keys': None}
EXACT = {**SCVI, 'exact': True, 'random_seed': 3}
# A sparse continuous covariate, which needs the SparseCPU memory mode
SPARSE = {'memory_mode': 'SparseCPU', 'sparse_continuous_covariate_keys': [('drug', 'dose')]}


# ---------------------------------------------------------------------------
# Helpers: small AnnDatas, their Config from build_config, and their encodings
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS, n_genes=N_GENES, **columns):
    """
    Poisson counts in X (CSR) with obs columns batch (a/b), age (float), cls (x/y), drug (A/B) and dose (float);
    columns replaces or adds obs columns (lists of n_cells values, kept as object columns).
    """
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({
        'batch': np.array(['a', 'b'] * n_cells, dtype=object)[:n_cells],
        'age': np.arange(n_cells, dtype=np.float64),
        'cls': np.array(['x', 'y'] * n_cells, dtype=object)[:n_cells],
        'drug': np.array(['A', 'B'] * n_cells, dtype=object)[:n_cells],
        'dose': np.linspace(0.0, 1.0, n_cells),
    }, index=[f'cell_{i}' for i in range(n_cells)])
    for name, values in columns.items():
        obs[name] = pd.Series(values, index=obs.index, dtype=None if isinstance(values, np.ndarray) else object)
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, n_genes)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(n_genes)]
    return adata


def with_negative_count(adata):
    """adata with its first count set to -1."""
    counts = adata.X.toarray()
    counts[0, 0] = -1
    adata.X = csr_matrix(counts)
    return adata


def with_hvg_mask(adata):
    """adata with a boolean var['highly_variable'] column that marks only its first gene."""
    adata.var['highly_variable'] = np.arange(adata.n_vars) == 0
    return adata


def reversed_genes(adata):
    """A copy of adata with its genes in reverse order."""
    return adata[:, adata.var_names[::-1]].copy()


def without_column(adata, column):
    """adata without obs column column."""
    del adata.obs[column]
    return adata


def write_backed(adata, tmp_path):
    """adata written to an .h5ad file in tmp_path and read back backed."""
    path = tmp_path / 'adata.h5ad'
    adata.write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


def make_config(n_cells=N_CELLS, **changes):
    """Return the Config of a model on n_cells cells with SMALL settings and changes, from build_config."""
    return build_config(n_cells, **config_arguments(**{**SMALL, **changes}))[0]


def make_encodings(adatas, config):
    """
    Return the encodings of adatas for config (the categorical encoding and the sparse continuous covariates), under
    the field names of the encodings object: categorical and sparse.
    """
    obs_list = [adata.obs for adata in adatas]
    _, categorical, _ = encode_categorical_covariates(obs_list, config.categorical_covariate_keys)
    sparse = encode_sparse_continuous_covariates(obs_list, config.data.sparse_continuous_covariate_keys)
    return types.SimpleNamespace(categorical=categorical, sparse=sparse)


def exact_checks(config):
    """Return Config's extra training-AnnData checks, as the model classes look them up (exact scVI mode's only)."""
    return model_implementation(config.model).adata_checks


def n_obs(adatas):
    """The number of cells of adatas, counting 0 for an entry that is not an AnnData."""
    return sum(getattr(adata, 'n_obs', 0) for adata in adatas)


# ---------------------------------------------------------------------------
# check_training_adatas: the training AnnDatas' contents and their fit with the settings, as at model creation
# ---------------------------------------------------------------------------
# (case, training AnnDatas, settings, error type, today's message)
TRAINING_ERRORS = [
    ('not_an_anndata', lambda: [make_adata(), 'data.h5ad'], {}, TypeError,
     "adata 1 is a str, but piano takes AnnData objects: read the file first, e.g. ad.read_h5ad(path), or "
     "ad.read_h5ad(path, backed='r') for memory_mode='backed'"),
    ('no_cells', lambda: [make_adata(n_cells=0)], {}, ValueError,
     "adata 0 has no cells (n_obs is 0): remove it, or pass AnnDatas with at least one cell (e.g. check the filter or "
     "subset that produced it)"),
    ('in_memory_for_backed', lambda: [make_adata()], {'memory_mode': 'backed'}, ValueError,
     "adata 0 is in memory, but backed mode keeps counts on disk: read it with ad.read_h5ad(path, backed='r'), or use "
     "memory_mode 'GPU', 'SparseGPU', 'CPU' or 'SparseCPU'"),
    ('missing_layer', lambda: [make_adata()], {'layer': 'counts'}, ValueError,
     "adata 0 has no layer 'counts' (its layers: []): give the layer that holds the raw counts, or layer=None to use X"),
    ('negative_counts', lambda: [with_negative_count(make_adata())], {}, ValueError,
     "adata 0.X has 0 NaN, 0 infinite and 1 negative values, but piano models counts, which must be finite and "
     "non-negative: check that adata.X holds raw counts, not normalized, log-transformed or scaled data"),
    ('missing_categorical_column', lambda: [make_adata()], {'categorical_covariate_keys': ['cell_type']}, ValueError,
     "adata 0.obs has no column 'cell_type', which categorical_covariate_keys names: add the column or remove it from "
     "categorical_covariate_keys"),
    ('mixed_value_kinds', lambda: [make_adata(batch=[1, 'a'] * 6)], {}, ValueError,
     "adata 0.obs['batch'] mixes value types in a categorical covariate: number (e.g. 1), str (e.g. 'a'). Values of "
     "different types can share a category when they look alike (1 and '1') or are equal (1 and True), so the column "
     "must hold one kind of value: relabel the values, or convert the column to one type, e.g. to str with "
     "adata.obs['batch'].map(str, na_action='ignore'), which keeps missing values missing, if values that look alike, "
     "such as 1 and '1', should be one category"),
    ('no_labels', lambda: [make_adata(batch=['Unknown'] * 12)], {}, ValueError,
     "Categorical covariate 'batch' has no labeled values in any training adata, only missing values or the unlabeled "
     "value 'Unknown': label its cells, or remove it from categorical_covariate_keys"),
    ('continuous_nan', lambda: [make_adata(age=np.array([np.nan] + [1.0] * 11))],
     {'continuous_covariate_keys': ['age']}, ValueError,
     "adata 0.obs['age'] has 1 NaN and 0 infinite values, but continuous covariates must be finite: fill or remove the "
     "cells with missing values, or drop the column from the covariate keys"),
    ('sparse_value_not_numbers', lambda: [make_adata(dose=np.array([True, False] * 6))], SPARSE, ValueError,
     "adata 0.obs['dose'] has dtype bool, but continuous covariates must be numbers (float or int): convert the column "
     "to numbers (e.g. with pd.to_numeric, or .astype(float) for bool)"),
    ('other_genes', lambda: [make_adata(), reversed_genes(make_adata())], {}, ValueError,
     "adata 1 has other genes than adata 0, or the same genes in another order, but piano trains on all genes of "
     "the training AnnDatas: subset every AnnData to the same genes in the same order, e.g. adata = adata[:, "
     "genes].copy() (for a backed AnnData, the view adata[:, genes])"),
    ('missing_stratify_column', lambda: [make_adata()], {'stratify_column': 'group'}, ValueError,
     "adata 0.obs has no column 'group', which stratify_column names: add the column or remove it from "
     "stratify_column"),
    ('stratify_nan', lambda: [make_adata(cls=[None] + ['x'] * 11)],
     {'stratify_column': 'cls', 'samples_per_class': 2}, ValueError,
     "adata 0.obs['cls'] has 1 NaN values, but stratified sampling needs a class for every cell: fill them (e.g. with "
     "an 'unknown' class) or drop those cells"),
    ('exact_two_adatas', lambda: [make_adata(), make_adata()], EXACT, ValueError,
     "exact=True needs one AnnData, as scvi-tools trains on one (its categories in that AnnData's order): concatenate "
     "the training AnnDatas first"),
    ('exact_missing_label', lambda: [make_adata(batch=[None] + ['a', 'b'] * 5 + ['a'])], EXACT, ValueError,
     "exact=True needs a label for every cell, but obs column 'batch' has missing values or the unlabeled value "
     "'Unknown' (as a value or a category), which scvi-tools treats differently: fill them with a category of their "
     "own, or rename a real category named 'Unknown'"),
]

# (case, training AnnDatas, settings, today's warning)
TRAINING_WARNINGS = [
    ('missing_values', lambda: [make_adata(batch=[None, None] + ['a', 'b'] * 5)], {},
     "adata 0.obs['batch'] has 2 missing values, encoded as 'Unknown' (no label): fill them with 'Unknown' "
     "to silence this"),
    ('mixed_int_float', lambda: [make_adata(batch=[1, 2.0] * 6)], {},
     "adata 0.obs['batch'] is a categorical covariate that mixes int and float values (e.g. 1 and 2.0): equal values "
     "such as 1 and 1.0 share one category, labelled as the value seen first; convert the column to one type (e.g. all "
     "int, or all str) to make the labels explicit"),
    ('non_whole_floats', lambda: [make_adata(batch=np.array([0.5, 1.5] * 6))], {},
     "adata 0.obs['batch'] is used as a categorical covariate but holds 2 distinct float values that are not all whole "
     "numbers, each used as its own category: if it measures a quantity, pass it in continuous_covariate_keys instead"),
    ('unapplied_hvg_mask', lambda: [with_hvg_mask(make_adata())], {},
     "Training AnnData 0 has a boolean var['highly_variable'] column with False values, but piano trains on all "
     "5 genes of the AnnDatas it is given: to train on the highly variable genes only, subset first, e.g. adata = "
     "adata[:, adata.var['highly_variable']].copy() (for a backed AnnData, the view "
     "adata[:, adata.var['highly_variable']])"),
]


def make_model(adatas, settings):
    """
    Return a small model on adatas with the cases' settings: SCVI for settings in scVI mode, else PIANO.

    The cases' settings that the model classes take have the same names in their constructors.
    """
    arguments = {**MODEL_CLASS_SMALL, **settings}
    model_class = piano.model.SCVI if arguments.pop('mode', 'piano') == 'scvi' else piano.model.PIANO
    return model_class(adatas, **arguments)


def check_with_front_end(front_end, adatas, settings):
    """Run the training checks on adatas with settings: through check_training_adatas, or by creating a model."""
    if front_end == 'model class':
        make_model(adatas, settings)
        return
    config = make_config(n_obs(adatas), **settings)
    adata_checks.check_training_adatas(adatas, config, exact_checks(config))


@pytest.mark.parametrize('front_end', FRONT_ENDS)
@pytest.mark.parametrize('case, make_adatas, settings, error, message', TRAINING_ERRORS,
                         ids=[case[0] for case in TRAINING_ERRORS])
def test_check_training_adatas_raises_todays_errors(case, make_adatas, settings, error, message, front_end):
    with pytest.raises(error, match=re.escape(message)):
        check_with_front_end(front_end, make_adatas(), settings)


@pytest.mark.parametrize('front_end', FRONT_ENDS)
@pytest.mark.parametrize('case, make_adatas, settings, message', TRAINING_WARNINGS,
                         ids=[case[0] for case in TRAINING_WARNINGS])
def test_check_training_adatas_gives_todays_warnings(case, make_adatas, settings, message, front_end):
    with pytest.warns(UserWarning, match=re.escape(message)):
        check_with_front_end(front_end, make_adatas(), settings)


@pytest.mark.parametrize('front_end', FRONT_ENDS)
def test_exact_mode_reports_an_adatas_own_problem_before_needing_one_adata(front_end):
    # Exact scVI mode's one-AnnData check runs after the AnnDatas' own checks, so with two AnnDatas, one of them
    # without the batch column, the missing column is reported
    message = ("adata 1.obs has no column 'batch', which categorical_covariate_keys names: add the column or remove it "
               "from categorical_covariate_keys")
    with pytest.raises(ValueError, match=re.escape(message)):
        check_with_front_end(front_end, [make_adata(), without_column(make_adata(), 'batch')], EXACT)


def test_check_training_adatas_accepts_valid_adatas_silently():
    adatas = [make_adata(), make_adata()]
    config = make_config(2 * N_CELLS, continuous_covariate_keys=['age'], stratify_column='cls', samples_per_class=2)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        adata_checks.check_training_adatas(adatas, config, ())


def test_check_training_adatas_runs_the_extra_checks():
    # The implementation's extra checks get the AnnDatas and the Config, and their errors pass through
    adatas = [make_adata()]
    config = make_config()
    calls = []

    def refuse(given_adatas, given_config):
        calls.append((given_adatas, given_config))
        raise ValueError('refused by the extra check')

    with pytest.raises(ValueError, match='refused by the extra check'):
        adata_checks.check_training_adatas(adatas, config, (refuse,))
    given_adatas, given_config = calls[0]
    assert len(calls) == 1 and given_config is config
    assert len(given_adatas) == 1 and given_adatas[0] is adatas[0]


def test_check_training_adatas_accepts_a_backed_adata_and_its_gene_view(tmp_path):
    backed = write_backed(make_adata(), tmp_path)
    try:
        config = make_config(memory_mode='backed')
        adata_checks.check_training_adatas([backed], config, ())
        adata_checks.check_training_adatas([backed[:, backed.var_names[:3]]], config, ())
    finally:
        backed.file.close()


@pytest.mark.parametrize('memory_mode, select, message', [
    ('backed', lambda backed: backed[:6],
     "adata 0 is a view of a backed AnnData that drops, reorders or renames the cells of its file, which backed mode "
     "cannot read: write the subset to a new file, e.g. adata = adata[cells].copy(filename='subset.h5ad'), which "
     "returns it backed (a view that selects only genes, adata[:, genes], is read as it is)"),
    ('CPU', lambda backed: backed,
     "adata 0 keeps its counts on disk, which memory_mode='CPU' cannot use: use memory_mode='backed', or load it into "
     "memory first (e.g. adata.to_memory())"),
], ids=['cell_view', 'in_memory_mode'])
def test_check_training_adatas_refuses_backed_adatas_it_cannot_read(memory_mode, select, message, tmp_path):
    backed = write_backed(make_adata(), tmp_path)
    try:
        adatas = [select(backed)]
        with pytest.raises(ValueError, match=re.escape(message)):
            adata_checks.check_training_adatas(adatas, make_config(n_obs(adatas), memory_mode=memory_mode), ())
    finally:
        backed.file.close()


# ---------------------------------------------------------------------------
# class_sizes and check_settings_fit_cells: the settings against the number of training cells
# ---------------------------------------------------------------------------
def test_class_sizes_counts_each_class_across_adatas():
    adatas = [make_adata(n_cells=3, cls=['x', 'y', 'x']), make_adata(n_cells=2, cls=['y', 'x'])]
    sizes = adata_checks.class_sizes(adatas, 'cls')
    assert isinstance(sizes, dict)
    assert sizes == {'x': 3, 'y': 2}


# (case, number of cells, settings, class sizes (stratified sampling only), today's message)
FIT_ERRORS = [
    ('piano_epoch_without_batches', 3, {}, None,
     "Training would have no batches: an epoch draws 3 cells, fewer than batch_size=4 with drop_last=True: lower "
     "batch_size or set drop_last=False (or raise samples_per_class with stratified sampling)"),
    ('stratified_epoch_without_batches', 5, {'stratify_column': 'cls', 'samples_per_class': 1}, {'x': 3, 'y': 2},
     "Training would have no batches: an epoch draws 2 cells, fewer than batch_size=4 with drop_last=True: lower "
     "batch_size or set drop_last=False (or raise samples_per_class with stratified sampling)"),
    ('scvi_epoch_without_batches', 6, {**SCVI, 'train_size': 0.5, 'drop_last': True}, None,
     "Training would have no batches: an epoch draws 3 cells, fewer than batch_size=4 with drop_last=True: lower "
     "batch_size, raise train_size or set drop_last=False (or raise samples_per_class with stratified sampling)"),
    ('scvi_last_batch_of_one_cell', 6, {**SCVI, 'train_size': 0.5, 'batch_size': 2}, None,
     "train_size=0.5 of 6 cells gives 3 training cells, whose last minibatch of batch_size=2 holds 1 cell, which batch "
     "normalization cannot train on: change train_size or batch_size (or set drop_last=True)"),
    ('scvi_early_stopping_without_validation_cells', 10, {**SCVI, 'train_size': 1.0, 'early_stopping': True}, None,
     "early_stopping in scVI mode scores the validation cells, but scVI's split of 10 cells with train_size=1.0 leaves "
     "none: set early_stopping=False, lower train_size or train on more cells"),
    ('scvi_checkpoint_epochs_without_validation_cells', 10, {**SCVI, 'train_size': 1.0, 'checkpoint_epochs': [1]}, None,
     "checkpoint_epochs in scVI mode scores the validation cells every epoch to find the best epoch (model_best.pt), "
     "but scVI's split of 10 cells with train_size=1.0 leaves none: set checkpoint_epochs=None, lower train_size or "
     "train on more cells"),
]


# Each case through each front end
FIT_CASES = [
    pytest.param(front_end, *case, id=f'{front_end}-{case[0]}') for front_end in FRONT_ENDS for case in FIT_ERRORS
]


def train_with_settings(adata, settings, checkpoint_dir):
    """Create a small model on adata with the case's settings, and train it with those train() takes."""
    train_settings = {name: value for name, value in settings.items() if name in TRAIN_SETTINGS}
    model = make_model(adata, {name: value for name, value in settings.items() if name not in TRAIN_SETTINGS})
    model.train(**{'max_epochs': 1, 'batch_size': SMALL['batch_size'], 'accelerator': 'cpu', **train_settings},
                checkpoint_dir=checkpoint_dir)


@pytest.mark.parametrize('front_end, case, n_cells, settings, sizes, message', FIT_CASES)
def test_check_settings_fit_cells_raises_todays_errors(front_end, case, n_cells, settings, sizes, message, tmp_path):
    with pytest.raises(ValueError, match=re.escape(message)):
        if front_end == 'model class':
            # The cells of each class as sizes gives them (x first), else alternating. The model classes check the fit
            # at train(), before training; a checkpoint_dir for checkpoint_epochs, which changes nothing else here
            columns = {'cls': [label for label, size in sizes.items() for _ in range(size)]} if sizes else {}
            train_with_settings(make_adata(n_cells=n_cells, **columns), settings, tmp_path)
        else:
            # An outdir for checkpoint_epochs, which changes nothing else here
            settings = {**settings, 'outdir': tmp_path}
            adata_checks.check_settings_fit_cells(make_config(n_cells, **settings), n_cells, sizes)


@pytest.mark.parametrize('settings', [{}, SCVI], ids=['piano', 'scvi'])
@pytest.mark.parametrize('drop_last', [False, True])
def test_training_rejects_batches_of_one_cell(settings, drop_last, tmp_path):
    settings = {**settings, 'batch_size': 1, 'drop_last': drop_last}
    with pytest.raises(ValueError, match='batch_size=1.*batch normalization'):
        train_with_settings(make_adata(), settings, tmp_path)


@pytest.mark.parametrize('settings', [{}, SCVI, {'stratify_column': 'cls', 'samples_per_class': 4}],
                         ids=['piano', 'scvi', 'stratified'])
def test_check_settings_fit_cells_accepts_settings_that_fit(settings):
    # 12 cells: 3 minibatches of 4 in PIANO mode; scVI's default split trains on 11 (last minibatch of 3), validates 1
    sizes = {'x': 6, 'y': 6} if 'samples_per_class' in settings else None
    adata_checks.check_settings_fit_cells(make_config(N_CELLS, **settings), N_CELLS, sizes)


# ---------------------------------------------------------------------------
# check_query_adata: a query AnnData for a trained model, before any dataset is built
# ---------------------------------------------------------------------------
VAR_NAMES = pd.Index([f'gene_{i}' for i in range(N_GENES)])

# (case, query, settings, memory mode, today's message)
QUERY_ERRORS = [
    ('layer_in_backed_mode', lambda: make_adata(), {'layer': 'counts'}, 'backed',
     "layer='counts' cannot be used with memory_mode='backed': backed mode reads counts from X on disk: write the "
     "counts layer to X, or use an in-memory memory mode"),
    ('no_cells', lambda: make_adata(n_cells=0), {}, 'CPU',
     "adata query has no cells (n_obs is 0): remove it, or pass AnnDatas with at least one cell (e.g. check the filter "
     "or subset that produced it)"),
    ('missing_genes', lambda: make_adata(n_genes=3), {}, 'CPU',
     "adata query is missing 2 of the 5 selected genes, e.g. ['gene_3', 'gene_4']: a query must have all of the "
     "model's genes (model.var_names)"),
    ('missing_categorical_column', lambda: without_column(make_adata(), 'batch'), {}, 'CPU',
     "adata query.obs has no column 'batch', which categorical_covariate_keys names: add the column or remove it from "
     "categorical_covariate_keys"),
    ('continuous_nan', lambda: make_adata(age=np.array([np.nan] + [1.0] * 11)), {'continuous_covariate_keys': ['age']},
     'CPU',
     "adata query.obs['age'] has 1 NaN and 0 infinite values, but continuous covariates must be finite: fill or remove "
     "the cells with missing values, or drop the column from the covariate keys"),
]


@pytest.mark.parametrize('case, make_query, settings, memory_mode, message', QUERY_ERRORS,
                         ids=[case[0] for case in QUERY_ERRORS])
def test_check_query_adata_raises_todays_errors(case, make_query, settings, memory_mode, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        adata_checks.check_query_adata(make_query(), make_config(**settings), VAR_NAMES, memory_mode)


def test_check_query_adata_accepts_extra_genes_and_unseen_labels_silently():
    # Unseen labels are reported by unseen_categorical_values, not by the query checks
    query = make_adata(n_genes=N_GENES + 1, batch=['c'] * N_CELLS)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        adata_checks.check_query_adata(query, make_config(), VAR_NAMES, 'CPU')


# The training warnings about a categorical covariate's values, which the query checks give too, naming the query
QUERY_WARNINGS = [
    (case, make_adatas, message.replace('adata 0', 'adata query'))
    for case, make_adatas, _, message in TRAINING_WARNINGS if case in ('mixed_int_float', 'non_whole_floats')
]


@pytest.mark.parametrize('case, make_adatas, message', QUERY_WARNINGS, ids=[case[0] for case in QUERY_WARNINGS])
def test_check_query_adata_gives_todays_categorical_warnings(case, make_adatas, message):
    with pytest.warns(UserWarning, match=re.escape(message)):
        adata_checks.check_query_adata(make_adatas()[0], make_config(), VAR_NAMES, 'CPU')


# ---------------------------------------------------------------------------
# check_same_genes_as_model and check_adatas_for_trained_model: AnnDatas given to a loaded model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('n_genes, reverse, index, message', [
    (N_GENES - 1, False, 0,
     "adata 0 lacks 1 of the model's 5 genes, e.g. ['gene_4']: load needs the genes the model was trained on, in the "
     "same order"),
    (N_GENES + 1, False, 1,
     "adata 1 has 1 genes the model was not trained on, e.g. ['gene_5']: subset it to the model's genes, in the "
     "model's order, first"),
    (N_GENES, True, 0,
     "adata 0 has the model's genes in another order (or some twice): reorder them to the model's order first"),
], ids=['missing', 'extra', 'reordered'])
def test_check_same_genes_as_model_names_the_difference(n_genes, reverse, index, message):
    adata = reversed_genes(make_adata(n_genes=n_genes)) if reverse else make_adata(n_genes=n_genes)
    with pytest.raises(ValueError, match=re.escape(message)):
        adata_checks.check_same_genes_as_model(adata, VAR_NAMES, index)


def test_check_same_genes_as_model_accepts_the_models_genes():
    adata_checks.check_same_genes_as_model(make_adata(), VAR_NAMES, 0)


def test_check_adatas_for_trained_model_refuses_an_in_memory_adata_for_backed_mode():
    message = ("adata 0 is in memory, but the model was saved in memory_mode='backed', which reads the counts from the "
               "file: read it with ad.read_h5ad(path, backed='r')")
    with pytest.raises(ValueError, match=re.escape(message)):
        adata_checks.check_adatas_for_trained_model([make_adata()], make_config(memory_mode='backed'), VAR_NAMES)


def test_check_adatas_for_trained_model_refuses_a_backed_adata_for_an_in_memory_mode(tmp_path):
    backed = write_backed(make_adata(), tmp_path)
    message = ("adata 0 keeps its counts on disk, but the model was saved in memory_mode='CPU': load it into memory "
               "first (adata.to_memory())")
    try:
        with pytest.raises(ValueError, match=re.escape(message)):
            adata_checks.check_adatas_for_trained_model([backed], make_config(), VAR_NAMES)
    finally:
        backed.file.close()


def test_check_adatas_for_trained_model_runs_the_query_checks():
    # Today's message names the AnnData 'query', as the query checks do
    message = ("adata query.obs has no column 'batch', which categorical_covariate_keys names: add the column or "
               "remove it from categorical_covariate_keys")
    adatas = [make_adata(), without_column(make_adata(), 'batch')]
    with pytest.raises(ValueError, match=re.escape(message)):
        adata_checks.check_adatas_for_trained_model(adatas, make_config(), VAR_NAMES)


def test_check_adatas_for_trained_model_accepts_valid_adatas():
    adata_checks.check_adatas_for_trained_model([make_adata(), make_adata()], make_config(), VAR_NAMES)


# ---------------------------------------------------------------------------
# check_training_labels, unseen_categorical_values, unseen_sparse_categories: labels against the training encodings
# ---------------------------------------------------------------------------
def test_check_training_labels_refuses_labels_the_model_was_not_trained_on():
    config = make_config()
    encodings = make_encodings([make_adata()], config)
    adatas = [make_adata(), make_adata(batch=['c', 'c'] + ['a'] * 10)]
    message = ("adata 1.obs['batch'] has labels the model was not trained on (cells per label: {'c': 2}). The model "
               "keeps the categories it was trained on, so training cannot learn new ones: train a new model on all "
               "cells, or leave those cells out")
    with pytest.raises(ValueError, match=re.escape(message)):
        adata_checks.check_training_labels(adatas, config, encodings, ())


def test_check_training_labels_runs_the_exact_label_check():
    # Exact scVI mode passes its label check as an extra check, which refuses missing labels as at creation
    config = make_config(**EXACT)
    encodings = make_encodings([make_adata()], config)
    message = ("exact=True needs a label for every cell, but obs column 'batch' has missing values or the unlabeled "
               "value 'Unknown'")
    with pytest.raises(ValueError, match=re.escape(message)):
        adata_checks.check_training_labels([make_adata(batch=[None] + ['a'] * 11)], config, encodings,
                                           (adata_checks.check_exact_categorical_labels,))


def test_check_training_labels_accepts_trained_missing_and_unlabeled_values():
    # PIANO mode encodes missing values and the unlabeled value as unlabeled cells
    config = make_config()
    encodings = make_encodings([make_adata()], config)
    adatas = [make_adata(batch=[None, 'Unknown'] + ['a', 'b'] * 5)]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        adata_checks.check_training_labels(adatas, config, encodings, ())


def test_unseen_categorical_values_counts_unseen_values_but_not_missing_ones():
    config = make_config()
    encodings = make_encodings([make_adata()], config)
    obs = make_adata(batch=['c', 'c', None, 'Unknown'] + ['a', 'b'] * 4).obs
    assert adata_checks.unseen_categorical_values(obs, config, encodings) == {'batch': {'c': 2}}


@pytest.mark.parametrize('settings, argument', [({}, 'categorical_covariate_keys'), (SCVI, 'batch_key')],
                         ids=['piano', 'scvi'])
def test_unseen_categorical_values_names_the_argument_of_a_missing_column(settings, argument):
    config = make_config(**settings)
    encodings = make_encodings([make_adata()], config)
    message = (f"The query's file has no column 'batch' in obs (which {argument} names): backed mode reads obs from "
               "the file, so write the column to the file first")
    with pytest.raises(ValueError, match=re.escape(message)):
        adata_checks.unseen_categorical_values(without_column(make_adata(), 'batch').obs, config, encodings)


def test_unseen_sparse_categories_counts_unseen_categories():
    config = make_config(**SPARSE)
    encodings = make_encodings([make_adata()], config)
    query = make_adata(drug=['C', 'C'] + ['A', 'B'] * 5)
    assert adata_checks.unseen_sparse_categories(query.obs, config, encodings) == {'drug': {'C': 2}}


def test_unseen_sparse_categories_refuses_a_missing_category_column():
    config = make_config(**SPARSE)
    encodings = make_encodings([make_adata()], config)
    message = ("adata query.obs has no column 'drug', which sparse_continuous_covariate_keys names: add the column or "
               "remove it from sparse_continuous_covariate_keys")
    with pytest.raises(ValueError, match=re.escape(message)):
        adata_checks.unseen_sparse_categories(without_column(make_adata(), 'drug').obs, config, encodings)


# ---------------------------------------------------------------------------
# query_obs: the obs a query dataset encodes
# ---------------------------------------------------------------------------
def test_query_obs_is_the_in_memory_obs():
    adata = make_adata()
    assert adata_checks.query_obs(adata, 'CPU') is adata.obs


def test_query_obs_in_backed_mode_is_the_obs_stored_in_the_file(tmp_path):
    backed = write_backed(make_adata(), tmp_path)
    try:
        # A column added in memory only, which backed mode does not read
        backed.obs['added'] = 1
        obs = adata_checks.query_obs(backed, 'backed')
        assert 'batch' in obs.columns and 'added' not in obs.columns
        assert list(obs.index) == list(backed.obs_names)
    finally:
        backed.file.close()

def test_panel_query_validates_selected_batches_from_file(tmp_path):
    query = write_backed(make_adata(n_genes=1), tmp_path)
    config = make_config(memory_mode='backed', parameterization='mu-theta',
                         gene_availability={'a': ['gene_0'], 'b': ['gene_1']})
    genes = pd.Index(['gene_0', 'gene_1'])
    try:
        query.obs['batch'] = 'b'
        obs = adata_checks.check_query_adata(query, config, genes, 'backed', np.array([2, 0, 2]))
        assert list(obs['batch']) == ['a'] * 3
        with pytest.raises(ValueError, match="missing genes.*gene_1"):
            adata_checks.check_query_adata(query, config, genes, 'backed', np.array([1]))
    finally:
        query.file.close()

def test_panel_training_rejects_batch_edits_hidden_from_backed_reader(tmp_path):
    source = write_backed(make_adata(n_genes=2), tmp_path)
    config = make_config(memory_mode='backed', parameterization='mu-theta',
                         gene_availability={'a': ['gene_0'], 'b': ['gene_1']})
    try:
        adata_checks.check_training_adatas([source], config, [])
        source.obs['batch'] = list(source.obs['batch'])[::-1]
        with pytest.raises(ValueError, match='batch.*file'):
            adata_checks.check_training_adatas([source], config, [])
    finally:
        source.file.close()

def test_panel_counterfactual_requires_original_batch_genes():
    query = make_adata(n_genes=1)
    config = make_config(parameterization='mu-theta', gene_availability={'a': ['gene_0'], 'b': ['gene_1']})
    encodings = types.SimpleNamespace(var_names=('gene_0', 'gene_1'))
    with pytest.raises(ValueError, match="missing genes.*gene_1"):
        validate_counterfactual_query(query, {'batch': 'a'}, 'CPU', config, encodings, np.array([1]))
