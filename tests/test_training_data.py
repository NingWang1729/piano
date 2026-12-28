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

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano.core.adata_checks import unseen_categorical_values, unseen_sparse_categories
from piano.core.config import build_config
from piano.core.inference import query_dataset
from piano.core.loaders import sampler_device
from piano.core.training_data import Encodings, TrainingData, encode_covariates, make_dataset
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


def make_model(adata):
    """A small PIANO model on adata in the CPU memory mode, with PIANO's covariates."""
    return piano.model.PIANO(adata, memory_mode='CPU', n_hidden=8, n_layers=1, n_latent=2, compile_model=False, **PIANO)


def encode(adatas, **changes):
    """The encodings of adatas for a Config with changes, numbered as PIANO and fast scVI modes number them."""
    return encode_covariates(adatas, make_config(**changes), encode_categorical_covariates)


def prepared_training_data(adatas, **changes):
    """A TrainingData over adatas, prepared for training in a Config with changes, and that Config."""
    config = make_config(n_cells=sum(adata.n_obs for adata in adatas), **changes)
    data = TrainingData(adatas, config.data.layer, config.data.copy_adata, config.data.memory_mode)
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
    assert unseen_sparse_categories(query.obs, config, encodings) == {'drug': {4: 1}}


# ---------------------------------------------------------------------------
# TrainingData: the caller's AnnDatas, the AnnDatas training reads and their datasets
# ---------------------------------------------------------------------------
def test_training_data_counts_cells_and_classes():
    first, second = make_adata(), make_adata()
    data = TrainingData([first, second], None, copy_adata=False, memory_mode='CPU')
    # Caller edits must not affect class sampling in an existing model.
    first.obs['batch'] = 'changed'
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
    assert 'counts' not in data.adatas[0].layers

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
    assert data.cached_datasets is None
    dataset = data.datasets(config, encodings)
    assert type(dataset[0]) is AnnDataset and data.cached_datasets is not None
    np.testing.assert_array_equal(all_rows(dataset[0]), PIANO_ROWS)
    assert data.datasets(config, encodings) is dataset


def test_inference_dataset_in_the_training_memory_mode_is_the_kept_one():
    data, config = prepared_training_data([make_adata()], **PIANO)
    encodings = encode([make_adata()], **PIANO)
    kept = data.datasets(config, encodings)
    assert data.inference_datasets('CPU', config, encodings) is kept


def test_inference_dataset_in_another_memory_mode_is_new_and_not_kept():
    data, config = prepared_training_data([make_adata()], **PIANO)
    encodings = encode([make_adata()], **PIANO)
    kept = data.datasets(config, encodings)
    other = data.inference_datasets('SparseCPU', config, encodings)
    assert type(other[0]) is SparseCPUAnnDataset
    np.testing.assert_array_equal(all_rows(other[0]), PIANO_ROWS)
    # A dataset in a memory mode other than the training one's is never kept: each call builds it again
    assert data.inference_datasets('SparseCPU', config, encodings) is not other
    assert data.cached_datasets is kept


def test_inference_dataset_before_any_dataset_keeps_none():
    # E.g. latents before any training: a dataset for this call only
    data, config = prepared_training_data([make_adata()], **PIANO)
    dataset = data.inference_datasets('CPU', config, encode([make_adata()], **PIANO))
    assert type(dataset[0]) is AnnDataset and data.cached_datasets is None
    np.testing.assert_array_equal(all_rows(dataset[0]), PIANO_ROWS)


def test_inference_dataset_in_a_memory_mode_the_adatas_cannot_use_raises():
    data, config = prepared_training_data([make_adata()], **PIANO)
    with pytest.raises(ValueError, match="adata 0 is in memory, but backed mode keeps counts on disk"):
        data.inference_datasets('backed', config, encode([make_adata()], **PIANO))


def test_check_memory_mode_names_the_first_adata_it_cannot_read(tmp_path):
    backed = write_backed(make_adata(), tmp_path)
    data = TrainingData([make_adata(), backed], None, copy_adata=False, memory_mode='backed')
    with pytest.raises(ValueError, match="adata 0 is in memory, but backed mode keeps counts on disk"):
        data.check_memory_mode('backed')
    with pytest.raises(ValueError, match="adata 1 keeps its counts on disk, which memory_mode='CPU' cannot use"):
        data.check_memory_mode('CPU')


def test_check_memory_mode_passes_a_memory_mode_that_reads_every_adata():
    data, _ = prepared_training_data([make_adata(), make_adata()], **PIANO)
    data.check_memory_mode('SparseCPU')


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
    dataset = data.datasets(config, encode([make_adata()], **PIANO))
    assert type(dataset[0]) is BackedAnnDataset
    np.testing.assert_array_equal(all_rows(dataset[0]), PIANO_ROWS)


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
# The model classes on these units: genes and per-call memory modes
# ---------------------------------------------------------------------------
def test_model_var_names_are_the_training_genes_without_the_index_name():
    # The genes are rebuilt from the stored gene names, so the gene index's name is not kept
    adata = make_adata()
    adata.var.index.name = 'gene_ids'
    model = make_model(adata)
    assert isinstance(model.var_names, pd.Index) and model.var_names.equals(pd.Index(GENES))
    assert model.var_names.name is None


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

@pytest.mark.parametrize('kind', ['piano', 'scvi', 'exact'])
def test_training_split_sizes(kind, tmp_path, monkeypatch):
    from piano.core.loaders import make_loader

    calls = []

    def batches(dataset, **options):
        loader, cells = make_loader(dataset, **options)
        calls.append((options['exact'], cells))
        return loader, cells

    monkeypatch.setattr('piano.core.training_plans.make_loader', batches)
    data = make_adata()
    if kind == 'piano':
        model = make_model(data)
    else:
        model = piano.model.SCVI(data, n_hidden=8, n_latent=2, n_layers=1, memory_mode='CPU',
                                 compile_model=False, exact=kind == 'exact', random_seed=3)
    split = {} if kind == 'piano' else dict(train_size=0.5, early_stopping=False,
                                             checkpoint_dir=str(tmp_path), checkpoint_epochs=[1])
    model.train(**MODEL_TRAINING, **split)
    if kind == 'piano':
        assert calls == [(False, 8)]
    else:
        assert calls == [(kind == 'exact', 4), (kind == 'exact', 4)]

def test_models_sharing_inputs_keep_independent_caches(tmp_path):
    adata = make_adata()
    first = make_model(adata)
    assert first.adata is adata
    first.train(**MODEL_TRAINING)
    expected = first.get_latent_representation()
    subset = adata[[3, 1, 3]].copy()
    np.testing.assert_allclose(first.get_latent_representation(subset), expected[[3, 1, 3]], atol=1e-6)

    first.save(tmp_path / 'model', save_anndata=True)
    loaded = piano.model.PIANO.load(tmp_path / 'model', adata=adata, accelerator='cpu')
    np.testing.assert_array_equal(loaded.get_latent_representation(), expected)

    adata.obs['tissue'] = adata.obs['tissue'].replace({'x': 'z'})
    second = make_model(adata)
    second.train(**MODEL_TRAINING)
    assert second._training_data.cached_datasets is not first._training_data.cached_datasets
    np.testing.assert_array_equal(second.get_latent_representation(), second.get_latent_representation(adata))
    np.testing.assert_array_equal(first.get_latent_representation(), expected)

@pytest.mark.parametrize('mode', ['CPU', 'SparseCPU', 'backed', pytest.param('GPU', marks=GPU),
                                  pytest.param('SparseGPU', marks=GPU)])
def test_panel_batches_restore_union_order_and_preserve_covariates(mode, tmp_path):
    source = make_adata(batch=['b'] * 8)[:, ['gene_3', 'gene_0']].copy()
    training = make_adata(batch=['a'] * 8)
    settings = dict(categorical_covariate_keys=['batch'], continuous_covariate_keys=['age'],
                    parameterization='mu-theta', gene_availability={'a': GENES, 'b': ['gene_3', 'gene_0']})
    config = make_config(memory_mode=mode, **settings)
    encodings = encode([training, source], **settings)
    if mode == 'backed':
        source = write_backed(source, tmp_path)
    rows = np.array([3, 0, 3])
    expected = torch.tensor([[2, 0, 0, 3, 0, 1, 3], [1, 0, 0, 3, 0, 1, 0], [2, 0, 0, 3, 0, 1, 3]],
                            dtype=torch.float32)
    try:
        data = TrainingData([source], None, False, mode)
        part, = data.datasets(config, encodings)
        indices = torch.tensor(rows, device=sampler_device(mode))
        torch.testing.assert_close(part[indices].cpu(), expected, rtol=0, atol=0)
        if mode in ('CPU', 'SparseCPU'):
            compact = part.stored_batch(torch.tensor(rows))
            torch.testing.assert_close(compact.counts.float(), expected[:, :4], rtol=0, atol=0)
        query = query_dataset(source, mode, config, encodings, rows)
        slots = torch.arange(len(rows), device=sampler_device(mode))
        torch.testing.assert_close(query[slots].cpu(), expected, rtol=0, atol=0)
    finally:
        if mode == 'backed':
            source.file.close()
