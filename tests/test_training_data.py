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

import copy
import io
import pickle
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano import Composer
from piano.core.adata_checks import unseen_categorical_values, unseen_sparse_categories
from piano.core.config import build_config
from piano.core.training_data import Encodings, TrainingData, encode_covariates, make_dataset, sampler_device
from piano.utils.covariates import encode_categorical_covariates, encode_categorical_covariates_as_pandas
from piano.utils.data import AnnDataset, BackedAnnDataset, SparseCPUAnnDataset
from settings_helpers import config_arguments

# Expected values are those of the code before piano.core.training_data, written out as literals.

# The counts of the 8 cells (rows) and 4 genes of make_adata
COUNTS = np.array([
    [1, 0, 0, 3], [3, 1, 1, 2], [1, 0, 2, 3], [2, 0, 2, 3], [1, 1, 1, 0], [1, 2, 1, 0], [0, 1, 0, 0], [1, 0, 1, 1],
], dtype=np.float32)
GENES = ['gene_0', 'gene_1', 'gene_2', 'gene_3']

# Small explicit settings on the CPU, so the cases are cheap and the default network is not built
SMALL = {
    'n_hidden': 8, 'n_layers': 1, 'latent_size': 2, 'batch_size': 4, 'max_epochs': 1, 'memory_mode': 'CPU',
    'compile_model': False, 'deterministic': False, 'early_stopping': False, 'outdir': None,
}
# PIANO mode with two categorical covariates (int labels, and str labels with the unlabeled value) and a continuous one
PIANO = {'categorical_covariate_keys': ['cls', 'tissue'], 'continuous_covariate_keys': ['age']}
# Exact scVI mode (scvi-tools' numbering of the categories), which needs a seed
EXACT = {'mode': 'scvi', 'exact': True, 'random_seed': 3, 'batch_key': 'batch', 'categorical_covariate_keys': ['cls']}
# A sparse continuous covariate with int categories, which needs the SparseCPU memory mode
SPARSE = {
    'categorical_covariate_keys': ['batch'], 'sparse_continuous_covariate_keys': [('drug', 'dose')],
    'memory_mode': 'SparseCPU',
}

# PIANO's encodings: labels sorted as str (so '10' before '2'), the unlabeled value 'Unknown' coded -1
PIANO_CATEGORICAL = {
    'cls': {'Unknown': -1, '1': 0, '10': 1, '2': 2},
    'tissue': {'Unknown': -1, 'x': 0, 'y': 1},
}
PIANO_DECODING = {
    'cls': {-1: 'Unknown', 0: '1', 1: '10', 2: '2'},
    'tissue': {-1: 'Unknown', 0: 'x', 1: 'y'},
}
# The counterfactual covariates (each category's share, zeros for the continuous covariate) and the mask that keeps
# only the continuous covariate
PIANO_COUNTERFACTUAL = np.array([1 / 3, 1 / 3, 1 / 3, 0.5, 0.5, 0.0], dtype=np.float32)
PIANO_MASK = np.array([0, 0, 0, 0, 0, 1], dtype=np.float32)
# The dataset rows of make_adata under PIANO's encodings: counts, one-hot cls, one-hot tissue (zeros for 'Unknown'), age
PIANO_ROWS = np.array([
    [1, 0, 0, 3, 0, 0, 1, 1, 0, 0],
    [3, 1, 1, 2, 0, 1, 0, 0, 0, 1],
    [1, 0, 2, 3, 0, 0, 1, 0, 1, 2],
    [2, 0, 2, 3, 0, 1, 0, 1, 0, 3],
    [1, 1, 1, 0, 1, 0, 0, 1, 0, 4],
    [1, 2, 1, 0, 1, 0, 0, 0, 1, 5],
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 6],
    [1, 0, 1, 1, 0, 1, 0, 1, 0, 7],
], dtype=np.float32)

# Exact scVI mode numbers the categories in pandas' order (numbers numerically), the batch first
EXACT_CATEGORICAL = {
    'batch': {'Unknown': -1, 'a': 0, 'b': 1, 'c': 2},
    'cls': {'Unknown': -1, '1': 0, '2': 1, '10': 2},
}

# The message for latents without adata on a Composer that kept no training AnnDatas
NO_TRAINING_ADATA_MESSAGE = (
    "This Composer holds no training AnnData: Composer.save/load and copies of a Composer do not keep it; pass adata "
    "to get_latent_representation / get_counterfactual"
)

# One training epoch of make_model on the CPU
MODEL_TRAINING = {'max_epochs': 1, 'batch_size': 4, 'accelerator': 'cpu'}
# Skips a case without a CUDA GPU
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


# ---------------------------------------------------------------------------
# Helpers: a small AnnData, its Config from build_config, the encodings, and no GPU
# ---------------------------------------------------------------------------
@pytest.fixture
def no_gpu(monkeypatch):
    """Pretend that no CUDA GPU is available, so the CPU rule is tested on GPU nodes too."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def make_adata(**columns):
    """
    COUNTS in X (CSR) with obs columns batch (a/b/c), cls (int), tissue (str with 'Unknown'), age (float), drug (int)
    and dose (float); columns replaces obs columns (lists of 8 values, kept as object columns).
    """
    obs = pd.DataFrame({
        'batch': np.array(['b', 'a', 'b', 'a', 'c', 'c', 'a', 'b'], dtype=object),
        'cls': np.array([2, 10, 2, 10, 1, 1, 2, 10]),
        'tissue': np.array(['x', 'Unknown', 'y', 'x', 'x', 'y', 'Unknown', 'x'], dtype=object),
        'age': np.arange(8, dtype=np.float64),
        'drug': np.array([3, 1, 3, 1, 2, 2, 3, 1]),
        'dose': np.linspace(0.0, 1.0, 8),
    }, index=[f'cell_{i}' for i in range(8)])
    for name, values in columns.items():
        obs[name] = pd.Series(values, index=obs.index, dtype=object)
    adata = ad.AnnData(X=csr_matrix(COUNTS), obs=obs)
    adata.var_names = GENES
    return adata


def with_counts_layer(adata):
    """adata with its counts in layers['counts'] and zeros in X."""
    adata.layers['counts'] = adata.X.copy()
    adata.X = csr_matrix(np.zeros(adata.shape, dtype=np.float32))
    return adata


def write_backed(adata, tmp_path):
    """adata written to an .h5ad file in tmp_path and read back backed."""
    path = tmp_path / 'adata.h5ad'
    adata.write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


def make_config(n_cells=8, **changes):
    """Return the Config of a model on n_cells cells with SMALL settings and changes, from build_config."""
    return build_config(n_cells, **config_arguments(**{**SMALL, **changes}))[0]


def make_composer(adata, **changes):
    """A Composer on adata with SMALL settings and changes."""
    return Composer(adata, **{**SMALL, **changes})


def make_model(adata):
    """A small PIANO model on adata in the CPU memory mode, with PIANO's covariates."""
    return piano.model.PIANO(adata, memory_mode='CPU', n_hidden=8, n_layers=1, n_latent=2, compile_model=False, **PIANO)


def encode(adatas, **changes):
    """The encodings of adatas for a Config with changes, numbered as PIANO and fast scVI modes number them."""
    return encode_covariates(adatas, make_config(**changes), encode_categorical_covariates)


def prepared_training_data(adatas, **changes):
    """A TrainingData over adatas, prepared for training in a Config with changes, and that Config."""
    config = make_config(n_cells=sum(adata.n_obs for adata in adatas), **changes)
    data = TrainingData(adatas)
    data.prepare_adatas(config.data.layer, config.data.copy_adata, config.data.memory_mode)
    data.set_training_memory_mode(config.data.memory_mode)
    return data, config


def all_rows(dataset):
    """Every row of a dataset (counts, then covariates) as a numpy array."""
    return np.asarray(dataset[np.arange(len(dataset))].cpu())


def plain_values(value):
    """Whether value holds only builtins (str, int, float, bool, None, and tuples, lists and dicts of them)."""
    if isinstance(value, (tuple, list)):
        return type(value) in (tuple, list) and all(plain_values(item) for item in value)
    if isinstance(value, dict):
        return type(value) is dict and all(plain_values(k) and plain_values(v) for k, v in value.items())
    return value is None or type(value) in (str, int, float, bool)


def pickled_globals(obj):
    """The (module, name) globals in obj's pickle, recorded while it unpickles."""
    found = set()

    class RecordingUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            found.add((module, name))
            return super().find_class(module, name)

    RecordingUnpickler(io.BytesIO(pickle.dumps(obj))).load()
    return found


# ---------------------------------------------------------------------------
# Encodings: built from obs by encode_covariates, held as builtins
# ---------------------------------------------------------------------------
def test_encodings_hold_codes_labels_and_genes():
    encodings = encode([make_adata()], **PIANO)
    assert encodings.categorical == PIANO_CATEGORICAL
    assert encodings.decoding == PIANO_DECODING
    assert encodings.sparse == {}
    assert list(encodings.var_names) == GENES


def test_encodings_leave_missing_values_out_of_the_categories():
    # Missing values, like the unlabeled value, are not categories: their cells are encoded as unlabeled
    adata = make_adata(tissue=['x', np.nan, 'y', 'x', None, 'y', 'Unknown', 'x'])
    assert encode([adata], **PIANO).categorical['tissue'] == {'Unknown': -1, 'x': 0, 'y': 1}


def test_encodings_take_labels_from_every_training_adata():
    second = make_adata(cls=[7] * 8)
    expected = {'Unknown': -1, '1': 0, '10': 1, '2': 2, '7': 3}
    assert encode([make_adata(), second], **PIANO).categorical['cls'] == expected


def test_encodings_use_the_given_numbering():
    # Exact scVI mode's numbering (pandas' category order, the batch first) is passed in by the caller
    config = make_config(**EXACT)
    encodings = encode_covariates([make_adata()], config, encode_categorical_covariates_as_pandas)
    assert encodings.categorical == EXACT_CATEGORICAL
    # The order of the keys sets the one-hot layout: scVI's batch first
    assert list(encodings.categorical) == ['batch', 'cls']


def test_encodings_hold_sparse_covariate_categories():
    encodings = encode([make_adata()], **SPARSE)
    assert encodings.sparse == {'drug': (3, {1: 0, 2: 1, 3: 2})}
    assert encodings.n_sparse_dims == 3
    np.testing.assert_array_equal(
        encodings.marginal_counterfactual_mask, np.array([0, 0, 0, 1, 1, 1], dtype=np.float32),
    )


def test_encodings_compute_the_covariate_sizes():
    encodings = encode([make_adata()], **PIANO)
    sizes = (
        encodings.n_categories, encodings.n_categorical_dims, encodings.n_continuous_dims, encodings.n_sparse_dims,
        encodings.n_total_dims,
    )
    assert sizes == ((3, 2), 5, 1, 0, 6)
    assert all(type(n) is int for n in encodings.n_categories)
    assert all(type(size) is int for size in sizes[1:])


def test_encodings_give_the_marginal_counterfactual_values_and_mask():
    encodings = encode([make_adata()], **PIANO)
    assert encodings.marginal_counterfactual_values.dtype == np.float32
    assert encodings.marginal_counterfactual_mask.dtype == np.float32
    np.testing.assert_array_equal(encodings.marginal_counterfactual_values, PIANO_COUNTERFACTUAL)
    np.testing.assert_array_equal(encodings.marginal_counterfactual_mask, PIANO_MASK)


def test_encodings_store_builtins():
    # pd.factorize gives numpy codes; the encodings keep plain ints, so saved values are plain
    encodings = encode([make_adata()], **{**PIANO, **SPARSE, 'categorical_covariate_keys': ['cls', 'tissue']})
    for field in ('categorical', 'decoding', 'sparse'):
        assert plain_values(getattr(encodings, field)), field
    assert all(type(name) is str for name in encodings.var_names)


def test_encodings_round_trip_through_a_dict_of_builtins():
    encodings = encode([make_adata()], **PIANO)
    values = encodings.as_dict()
    assert plain_values(values)
    assert Encodings.from_dict(values) == encodings


def test_encodings_find_unseen_query_values():
    # The AnnData checks read the encodings' categorical and sparse fields
    encodings = encode([make_adata()], **SPARSE)
    config = make_config(**SPARSE)
    query = make_adata(batch=['a', 'd', 'd', 'b', 'a', 'a', 'a', 'a'], drug=[1, 1, 4, 1, 1, 1, 1, 1])
    assert unseen_categorical_values(query.obs, config, encodings) == {'batch': {'d': 2}}
    assert unseen_sparse_categories(query, config, encodings) == {'drug': {4: 1}}


# ---------------------------------------------------------------------------
# TrainingData: the caller's AnnDatas, the AnnDatas training reads and their datasets
# ---------------------------------------------------------------------------
def test_training_data_counts_cells_and_classes():
    first, second = make_adata(), make_adata()
    data = TrainingData([first, second])
    assert data.adatas[0] is first and data.adatas[1] is second
    assert data.n_cells == 16 and type(data.n_cells) is int
    assert data.class_sizes('batch') == {'a': 6, 'b': 6, 'c': 4}


def test_prepare_adatas_share_in_memory_counts():
    adata = make_adata()
    data, _ = prepared_training_data([adata], **PIANO)
    prepared = data.adatas[0]
    assert prepared.X is adata.X
    # obs and var are always copied, so edits to the caller's do not reach the datasets
    assert prepared.obs is not adata.obs and prepared.obs.equals(adata.obs)


def test_prepare_adatas_copy_counts_with_copy_adata():
    adata = make_adata()
    data, _ = prepared_training_data([adata], copy_adata=True, **PIANO)
    prepared = data.adatas[0]
    assert prepared.X is not adata.X and not np.shares_memory(prepared.X.data, adata.X.data)
    np.testing.assert_array_equal(prepared.X.toarray(), COUNTS)


def test_prepare_adatas_materialize_a_view():
    parent = make_adata()
    parent.X = COUNTS.copy()
    view = parent[:6]
    # A dense row slice reads the parent's buffer, so a shared view would show here
    assert np.shares_memory(view.X, parent.X)
    data, _ = prepared_training_data([view], **PIANO)
    prepared = data.adatas[0]
    assert not prepared.is_view and not np.shares_memory(prepared.X, parent.X)
    np.testing.assert_array_equal(prepared.X, COUNTS[:6])


def test_prepare_adatas_read_counts_from_the_layer_once():
    adata = with_counts_layer(make_adata())
    data, config = prepared_training_data([adata], layer='counts', **PIANO)
    assert data.adatas[0].X is adata.layers['counts']
    # A second call changes nothing (the prepared AnnDatas hold the counts in X and have no layer)
    prepared = data.adatas[0]
    data.prepare_adatas(config.data.layer, config.data.copy_adata, config.data.memory_mode)
    assert data.adatas[0] is prepared


def counts_share_memory(prepared_counts, layer_counts):
    """True if the prepared counts and the layer's counts use the same buffer (the nonzero values for CSR)."""
    if isinstance(layer_counts, csr_matrix):
        return np.shares_memory(prepared_counts.data, layer_counts.data)
    return np.shares_memory(prepared_counts, layer_counts)


# The memory cost of a layer: its buffer is shared, as counts in X are, unless copy_adata copies it, for dense and CSR
# layers in both in-memory CPU memory modes
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
@pytest.mark.parametrize('layer_format', ['dense', 'csr'])
@pytest.mark.parametrize('copy_adata', [False, True])
def test_prepare_adatas_share_a_layers_counts_unless_copy_adata(copy_adata, layer_format, memory_mode):
    adata = with_counts_layer(make_adata())
    if layer_format == 'dense':
        adata.layers['counts'] = COUNTS.copy()
    data, _ = prepared_training_data([adata], layer='counts', copy_adata=copy_adata, memory_mode=memory_mode, **PIANO)

    prepared_counts = data.adatas[0].X
    np.testing.assert_array_equal(np.asarray(prepared_counts.todense() if layer_format == 'csr' else prepared_counts),
                                  COUNTS)
    assert counts_share_memory(prepared_counts, adata.layers['counts']) is not copy_adata


def test_prepare_adatas_materialize_a_views_layer():
    # A view re-reads its parent, so its layer is copied, as its X is
    parent = with_counts_layer(make_adata())
    parent.layers['counts'] = COUNTS.copy()
    view = parent[:6]
    # A dense row slice reads the parent's buffer, so a shared layer would show here
    assert np.shares_memory(view.layers['counts'], parent.layers['counts'])
    data, _ = prepared_training_data([view], layer='counts', **PIANO)

    prepared = data.adatas[0]
    assert not prepared.is_view and not np.shares_memory(prepared.X, parent.layers['counts'])
    np.testing.assert_array_equal(prepared.X, COUNTS[:6])


def test_prepare_adatas_keep_a_backed_adata(tmp_path):
    adata = write_backed(make_adata(), tmp_path)  # The .h5ad file goes to tmp_path
    data, _ = prepared_training_data([adata], memory_mode='backed', **PIANO)
    assert data.adatas[0] is adata


def test_dataset_is_built_once_for_the_training_memory_mode():
    data, config = prepared_training_data([make_adata()], **PIANO)
    encodings = encode([make_adata()], **PIANO)
    assert not data.has_dataset()
    dataset = data.dataset(config, encodings)
    assert type(dataset) is AnnDataset and data.has_dataset()
    np.testing.assert_array_equal(all_rows(dataset), PIANO_ROWS)
    assert data.dataset(config, encodings) is dataset


def test_inference_dataset_in_the_training_memory_mode_is_the_kept_one():
    data, config = prepared_training_data([make_adata()], **PIANO)
    encodings = encode([make_adata()], **PIANO)
    kept = data.dataset(config, encodings)
    assert data.inference_dataset('CPU', config, encodings) is kept


def test_inference_dataset_in_another_memory_mode_is_new_and_not_kept():
    data, config = prepared_training_data([make_adata()], **PIANO)
    encodings = encode([make_adata()], **PIANO)
    kept = data.dataset(config, encodings)
    other = data.inference_dataset('SparseCPU', config, encodings)
    assert type(other) is SparseCPUAnnDataset
    np.testing.assert_array_equal(all_rows(other), PIANO_ROWS)
    # A dataset in a memory mode other than the training one's is never kept: each call builds it again
    assert data.inference_dataset('SparseCPU', config, encodings) is not other
    assert data.kept_dataset() is kept


def test_inference_dataset_before_any_dataset_keeps_none():
    # E.g. latents before prepare_data(): a dataset for this call only
    data, config = prepared_training_data([make_adata()], **PIANO)
    dataset = data.inference_dataset('CPU', config, encode([make_adata()], **PIANO))
    assert type(dataset) is AnnDataset and not data.has_dataset()
    np.testing.assert_array_equal(all_rows(dataset), PIANO_ROWS)


def test_inference_dataset_in_a_memory_mode_the_adatas_cannot_use_raises():
    data, config = prepared_training_data([make_adata()], **PIANO)
    with pytest.raises(ValueError, match="adata 0 is in memory, but backed mode keeps counts on disk"):
        data.inference_dataset('backed', config, encode([make_adata()], **PIANO))


def test_check_memory_mode_names_the_first_adata_it_cannot_read(tmp_path):
    data = TrainingData([make_adata(), write_backed(make_adata(), tmp_path)])  # The .h5ad file goes to tmp_path
    with pytest.raises(ValueError, match="adata 0 is in memory, but backed mode keeps counts on disk"):
        data.check_memory_mode('backed')
    with pytest.raises(ValueError, match="adata 1 keeps its counts on disk, which memory_mode='CPU' cannot use"):
        data.check_memory_mode('CPU')


def test_check_memory_mode_passes_a_memory_mode_that_reads_every_adata():
    TrainingData([make_adata(), make_adata()]).check_memory_mode('SparseCPU')


@pytest.mark.parametrize('stratify_column', ['cls', None])
def test_make_dataset_reads_class_labels_of_the_given_stratify_column(stratify_column):
    # Training datasets pass config's stratify_column, queries None: a query may lack the column, or hold NaN in it
    config = make_config(**PIANO)
    dataset = make_dataset(make_adata(), 'CPU', config, encode([make_adata()], **PIANO), stratify_column)
    assert dataset.stratify_column == stratify_column
    assert (dataset.labels is None) == (stratify_column is None)


@pytest.mark.parametrize('print_notes', [True, False])
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
def test_make_dataset_prints_its_count_notes_only_with_print_notes(memory_mode, print_notes, capsys):
    # The output setting print_notes decides whether the in-memory datasets print their notes on the stored counts
    adata = make_adata()
    adata.X = adata.X.astype(np.float32)
    adata.X.data += 0.5  # Non-integer counts, which the datasets store as float32, with a note
    config = make_config(**PIANO, print_notes=print_notes)
    make_dataset(adata, memory_mode, config, encode([make_adata()], **PIANO), None)
    assert ('counts are stored as float32' in capsys.readouterr().out) == print_notes


def test_backed_dataset_gives_the_training_rows(tmp_path):
    adata = write_backed(make_adata(), tmp_path)  # The .h5ad file goes to tmp_path
    data, config = prepared_training_data([adata], memory_mode='backed', **PIANO)
    dataset = data.dataset(config, encode([make_adata()], **PIANO))
    assert type(dataset) is BackedAnnDataset
    np.testing.assert_array_equal(all_rows(dataset), PIANO_ROWS)


# ---------------------------------------------------------------------------
# sampler_device: the device of the minibatch indices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'])
def test_sampler_device_is_the_cpu_without_a_gpu(memory_mode, no_gpu):
    assert sampler_device(memory_mode) == 'cpu'


@GPU
@pytest.mark.parametrize('memory_mode, expected', [('GPU', 'cuda'), ('SparseGPU', 'cuda'), ('CPU', 'cpu'),
                                                   ('SparseCPU', 'cpu'), ('backed', 'cpu')])
def test_sampler_device_with_a_gpu(memory_mode, expected):
    assert sampler_device(memory_mode) == expected


# ---------------------------------------------------------------------------
# The Composer on these units: today's attributes, sharing rule, dataset reuse and pickles
# ---------------------------------------------------------------------------
def test_model_var_names_are_the_training_genes_without_the_index_name():
    # The genes are rebuilt from the stored gene names, so the gene index's name is not kept
    adata = make_adata()
    adata.var.index.name = 'gene_ids'
    model = make_model(adata)
    assert isinstance(model.var_names, pd.Index) and model.var_names.equals(pd.Index(GENES))
    assert model.var_names.name is None


def test_composer_initialize_features_returns_none():
    composer = make_composer(make_adata(), **PIANO)
    assert composer.initialize_features() is None


@pytest.mark.parametrize('name, value', [('copy_adata', True), ('layer', None)])
def test_composer_refuses_data_setting_changes_after_initialize_features(name, value):
    composer = make_composer(with_counts_layer(make_adata()), layer='counts', **PIANO)
    # Before initialize_features() the training AnnDatas are not prepared yet, so the setting may still change
    current = getattr(composer, name)
    setattr(composer, name, value)
    setattr(composer, name, current)
    composer.initialize_features()
    # Writing the current value changes nothing and is accepted
    setattr(composer, name, getattr(composer, name))
    with pytest.raises(ValueError, match=f'{name} cannot change after initialize_features().*create a new Composer'):
        setattr(composer, name, value)


def test_composer_exact_mode_numbers_as_scvi_tools():
    composer = make_composer(make_adata(), **EXACT)
    composer.initialize_features()
    assert composer.obs_encoding_dict == EXACT_CATEGORICAL


def test_composer_initialize_features_again_needs_the_data_prepared_again():
    adata = with_counts_layer(make_adata())
    composer = make_composer(adata, layer='counts', **PIANO)
    first = composer.prepare_data()
    # The training dataset is built once and kept
    assert composer.prepare_data() is first
    composer.initialize_features()
    assert not composer.prepared_data
    # The kept dataset is dropped, so the memory mode can change again until the next prepare_data()
    assert composer.train_adataset is None
    composer.configure_training(memory_mode='SparseCPU')
    # The dataset is built again from the prepared AnnDatas, whose counts are in X
    again = composer.prepare_data()
    assert again is not first and type(again) is SparseCPUAnnDataset
    np.testing.assert_array_equal(all_rows(again), PIANO_ROWS)


def test_composer_prepares_data_in_a_memory_mode_set_after_creation():
    composer = make_composer(make_adata(), **PIANO)
    composer.configure_training(memory_mode='SparseCPU')
    assert type(composer.prepare_data()) is SparseCPUAnnDataset


def test_latents_in_another_memory_mode_leave_the_training_memory_mode():
    # The training cells read in SparseCPU give the latents of the training memory mode, which the model keeps
    model = make_model(make_adata())
    model.train(**MODEL_TRAINING)
    latents = model.get_latent_representation()
    np.testing.assert_allclose(model.get_latent_representation(memory_mode='SparseCPU'), latents, rtol=1e-6, atol=1e-6)
    assert model.settings['memory_mode'] == 'CPU'
    model.train(**MODEL_TRAINING)


def test_latents_in_another_memory_mode_before_training_leave_the_training_memory_mode():
    # No training dataset is built before training, so training afterwards still reads the cells in its own memory mode
    model = make_model(make_adata())
    model.get_latent_representation(memory_mode='SparseCPU')
    model.train(**MODEL_TRAINING)
    assert model.is_trained and model.settings['memory_mode'] == 'CPU'


def test_composer_refuses_a_memory_mode_its_training_adatas_cannot_use():
    composer = make_composer(make_adata(), **PIANO)
    with pytest.raises(ValueError, match="adata 0 is in memory, but backed mode keeps counts on disk"):
        composer.configure_training(memory_mode='backed')
    assert composer.memory_mode == 'CPU'


def test_composer_latents_reuse_the_kept_training_dataset_with_a_note(capsys):
    composer = make_composer(make_adata(), **PIANO)
    composer.prepare_data()
    composer.prepare_model()
    capsys.readouterr()
    latents = composer.get_latent_representation()
    assert 'Loading train adataset' in capsys.readouterr().out
    np.testing.assert_array_equal(latents, composer.get_latent_representation(make_adata()))


def test_composer_latents_before_prepare_data_build_a_dataset_without_a_note(capsys):
    composer = make_composer(make_adata(), **PIANO)
    composer.prepare_model()
    capsys.readouterr()
    latents = composer.get_latent_representation()
    out = capsys.readouterr().out
    # Neither the kept dataset's note nor a pipeline step: the model's features are initialized already
    assert 'Loading train adataset' not in out and 'Features not initialized' not in out
    np.testing.assert_array_equal(latents, composer.get_latent_representation(make_adata()))


def test_composer_copy_drops_the_training_data():
    composer = make_composer(make_adata(), **PIANO)
    composer.prepare_data()
    composer.prepare_model()
    copied = copy.copy(composer)
    assert copied.adata is None and copied.train_adataset is None
    assert copied.obs_encoding_dict == PIANO_CATEGORICAL
    with pytest.raises(ValueError) as error:
        copied.get_latent_representation()
    assert str(error.value) == NO_TRAINING_ADATA_MESSAGE


def test_composer_pickle_holds_encodings_but_no_data_or_dataset_classes():
    composer = make_composer(make_adata(), **PIANO)
    composer.prepare_data()
    found = pickled_globals(composer)
    assert ('piano.core.training_data', 'Encodings') in found
    assert ('piano.core.training_data', 'TrainingData') not in found
    assert ('functools', 'partial') not in found
    assert not [name for name in found if name[0].startswith(('anndata', 'piano.utils.data'))]


def test_composer_save_and_load_keep_the_encodings(tmp_path):
    composer = make_composer(make_adata(), **PIANO)
    composer.prepare_data()
    composer.prepare_model()
    path = tmp_path / 'composer.pkl'  # The pickle goes to tmp_path
    composer.save(path)
    # Loaded to the Composer's own device (the GPU on a GPU node): latents computed on another device differ (TF32)
    loaded = Composer.load(path, device=composer.device)
    assert loaded.obs_encoding_dict == PIANO_CATEGORICAL and loaded.obs_decoding_dict == PIANO_DECODING
    np.testing.assert_array_equal(loaded.counterfactual_covariates, PIANO_COUNTERFACTUAL)
    np.testing.assert_allclose(
        loaded.get_latent_representation(make_adata()), composer.get_latent_representation(), rtol=1e-6, atol=1e-6,
    )


def test_loaded_composer_accepts_a_layer_write(tmp_path):
    composer = make_composer(make_adata(), **PIANO)
    composer.prepare_model()
    path = tmp_path / 'composer.pkl'  # The pickle goes to tmp_path
    composer.save(path)
    loaded = Composer.load(path, device=composer.device)
    # A loaded Composer holds no training AnnDatas, so the layer queries read may still change
    loaded.layer = 'counts'
    np.testing.assert_allclose(
        loaded.get_latent_representation(with_counts_layer(make_adata())), composer.get_latent_representation(),
        rtol=1e-6, atol=1e-6,
    )


def test_composer_trains_one_epoch_and_embeds():
    composer = make_composer(make_adata(), **PIANO)
    with warnings.catch_warnings():
        # The tiny AnnData's training warnings (e.g. about too few cells for workers) are not under test
        warnings.simplefilter('ignore')
        composer.run_pipeline()
    assert composer.trained_model
    assert composer.get_latent_representation().shape == (8, 2)
