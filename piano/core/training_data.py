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

Training inputs, fitted covariate encodings and dataset construction for training and queries.
Each model prepares its own cells and owns the dataset it caches.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import anndata as ad
import numpy as np
import pandas as pd
import torch

from piano._warnings import warn
from piano.core.adata_checks import check_adata_memory_mode, class_sizes, is_indexed_source
from piano.core.multi_source import MultiSourceLoader
from piano.data import DataSource
from piano.utils.covariates import encode_sparse_continuous_covariates
from piano.utils.data import (
    AnnDataset, BackedAnnDataset, ConcatAnnDataset, SparseCPUAnnDataset, SparseGPUAnnDataset, StoredBatch,
    counts_to_tensor,
)
from piano.utils.preprocessing import _get_counts_matrix


@dataclass(frozen=True)
class Encodings:
    """
    How the training cells' covariates are encoded, from the training AnnDatas (encode_covariates). Every value is a
    builtin (str, int, float, bool, and tuples and dicts of them), so a saved Encodings holds no numpy or pandas
    objects. Frozen only shallowly: its fields cannot be reassigned, but its dicts can be changed in place, which no
    caller may do.
    """
    # The training genes, in the first training AnnData's order
    var_names: tuple
    # {key: {label: code}} per categorical covariate, in the network's order (scVI mode's batch first): labels are
    # str() of the obs values, the unlabeled value has code -1 and the others 0, 1, ...
    categorical: dict
    # {key: {code: label}}, the inverse of categorical
    decoding: dict
    # {category column: (number of categories, {category: index})} per sparse continuous covariate
    sparse: dict
    # The continuous covariate keys, one covariate column each
    continuous: tuple

    @property
    def n_categories(self):
        """The number of categories of each categorical covariate (its one-hot columns), in order."""
        return tuple(max(codes.values()) + 1 for codes in self.categorical.values())

    @property
    def n_categorical_dims(self):
        """The number of one-hot columns of all categorical covariates together."""
        return sum(self.n_categories)

    @property
    def n_continuous_dims(self):
        """The number of continuous covariate columns."""
        return len(self.continuous)

    @property
    def n_sparse_dims(self):
        """The number of sparse continuous covariate columns: one per category of each."""
        return sum(n_categories for n_categories, _ in self.sparse.values())

    @property
    def n_total_dims(self):
        """The number of covariate columns of a cell: one-hot categorical, continuous and sparse continuous."""
        return self.n_categorical_dims + self.n_continuous_dims + self.n_sparse_dims

    @property
    def marginal_counterfactual_values(self):
        """
        Marginal covariates (float32): each category of a categorical covariate 1/n (n its number
        of categories), zeros for the continuous and sparse continuous covariates.
        """
        categorical = [1 / n for n in self.n_categories for _ in range(n)]
        return np.array(categorical + [0.0] * (self.n_continuous_dims + self.n_sparse_dims), dtype=np.float32)

    @property
    def marginal_counterfactual_mask(self):
        """
        Marginal mask (float32): 0 for the categorical columns, which the counterfactual values
        replace, and 1 for the continuous and sparse continuous columns, which keep the cells' own values.
        """
        n_kept = self.n_continuous_dims + self.n_sparse_dims
        return np.concatenate([np.zeros(self.n_categorical_dims, dtype=np.float32), np.ones(n_kept, dtype=np.float32)])

    def as_dict(self):
        """The encodings as a dict of builtins, {field: value}."""
        return asdict(self)

    @staticmethod
    def from_dict(values):
        """The Encodings of as_dict()'s values (lists are stored as tuples again)."""
        sparse = {key: (n_categories, dict(indices)) for key, (n_categories, indices) in values['sparse'].items()}
        return Encodings(
            var_names=tuple(values['var_names']), categorical=values['categorical'], decoding=values['decoding'],
            sparse=sparse, continuous=tuple(values['continuous']),
        )


def _builtin(value):
    """
    value as a builtin: a numpy scalar (e.g. pd.factorize's np.int64 codes, or a numeric obs value) as its Python value,
    anything else as it is.
    """
    return value.item() if isinstance(value, np.generic) else value


def encode_covariates(adatas: Sequence[DataSource], config, encode_categorical):
    """
    The Encodings of the training AnnDatas' covariates for config. encode_categorical numbers the categories (a function
    of piano.utils.covariates, the implementation's: encode_categorical_covariates, or exact scVI mode's
    encode_categorical_covariates_as_pandas); sparse continuous covariates are numbered in sorted order.
    """
    obs_list = [adata.obs for adata in adatas]
    keys = list(config.categorical_covariate_keys)
    _, categorical, decoding = encode_categorical(obs_list, keys)
    sparse = encode_sparse_continuous_covariates(obs_list, list(config.data.sparse_continuous_covariate_keys))
    return Encodings(
        var_names=tuple(str(name) for name in adatas[0].var_names),
        categorical={
            key: {_builtin(label): int(code) for label, code in codes.items()} for key, codes in categorical.items()
        },
        decoding={
            key: {int(code): _builtin(label) for code, label in labels.items()} for key, labels in decoding.items()
        },
        sparse={
            key: (int(n_categories), {_builtin(category): int(index) for category, index in indices.items()})
            for key, (n_categories, indices) in sparse.items()
        },
        continuous=tuple(config.data.continuous_covariate_keys),
    )


def _training_adata(adata, layer, copy_adata):
    """
    The AnnData training reads for in-memory AnnData adata, with only X, obs and var. X holds adata's counts (adata.X,
    or adata.layers[layer] if layer is not None), copied on request or for a view, otherwise shared.
    """
    if is_indexed_source(adata):
        return adata
    # Each dataset stores its own copy of the counts (to_stored_dense, to_stored_csr), so training never changes them
    counts = _get_counts_matrix(adata, layer)
    # Materialize views so reads do not re-slice the parent or follow edits to it.
    X = counts.copy() if copy_adata or adata.is_view else counts
    # obs and var are always its own: SparseCPU datasets read obs on every batch, so caller edits must not reach them
    return ad.AnnData(X=X, obs=adata.obs.copy(), var=adata.var.copy())


class _IndexedDataset(AnnDataset):
    """Read uint16 counts in view coordinates, keeping only covariates and the model's column order in memory."""

    stored_counts_dtype = torch.int16  # counts_to_tensor preserves the bits of uint16 counts

    def __init__(self, source, genes, **settings):
        self.source = source
        # Map model genes to positions in this view once. A missing label maps to -1,
        # which a reader could otherwise interpret as the last gene.
        self.columns = source.var_names.get_indexer(genes)
        if (self.columns < 0).any():
            missing = np.asarray(genes)[self.columns < 0]
            raise ValueError(f"Source is missing {len(missing)} training genes, e.g. {list(missing[:5])}")
        self._initialize_cells(source.obs, **settings)

    def stored_batch(self, index):
        # The reader takes a vector of CPU positions, even for one cell. Keep a
        # one-row matrix through conversion and remove that axis only for a scalar index.
        rows = torch.as_tensor(index).cpu()
        counts = self.source.X.read(np.atleast_1d(rows.numpy()), self.columns).toarray()
        if counts.dtype != np.uint16:
            raise TypeError(f"X.read returned {counts.dtype} counts, expected uint16")
        tensor = counts_to_tensor(counts).to(self.aug_data.device)
        return StoredBatch(tensor[0] if rows.ndim == 0 else tensor, self.aug_data[index])

def indexed_datasets(dataset):
    """Return the component datasets when at least one reads indexed counts."""
    parts = dataset.datasets if isinstance(dataset, ConcatAnnDataset) else [dataset]
    return parts if any(isinstance(part, _IndexedDataset) for part in parts) else []

def _tile_sources(parts, shuffle, tile_type):
    """Ask AnnTile which inputs can be read as blocks in the requested order."""
    stores, widths = {}, set()
    for i, part in enumerate(parts):
        if not isinstance(part, _IndexedDataset):
            continue
        source = part.source
        if not isinstance(source, tile_type) or not hasattr(source, 'block_size'):
            warn(f'Using indexed reads for source {i} because it does not provide AnnTile block reads')
            continue
        # A block preserves adjacency. Ask the store whether that adjacency is
        # compatible with shuffled sampling or with the requested public row order.
        width = source.block_size(shuffle=shuffle)
        if width is None:
            order = 'random cell sampling' if shuffle else 'source order'
            warn(f'Using indexed reads for source {i} because its blocks cannot preserve {order}')
            continue
        if not np.array_equal(part.columns, np.arange(source.n_vars)):
            # The block reader bypasses the indexed column lookup. Give it the same
            # gene order through a view so both readers feed identical model columns.
            source = source[:, part.columns]
        stores[i] = source
        widths.add(width)
    return stores, widths

# Draw a nonnegative signed 32-bit seed when the user leaves the shuffle order unseeded.
_SHUFFLE_SEED_LIMIT = 2**31

def tile_loader(run, resources):
    """Build the joined loader for compatible whole stores, or leave sampling to PIANO."""
    parts = indexed_datasets(run.dataset)
    if not parts:
        return None
    try:
        from anntile import AnnTile, AnnTileDataset, AnnTileLoader
    except ModuleNotFoundError as error:
        if error.name != 'anntile':
            raise
        warn('Using indexed reads because AnnTileLoader is unavailable')
        return None

    data, training = run.config.data, run.config.training
    if data.samples_per_class is not None or data.num_workers not in (0, 'auto'):
        warn('Using indexed reads because stratified sampling or explicit workers require individual cells')
        return None
    stores, widths = _tile_sources(parts, data.shuffle, AnnTile)
    if not stores:
        return None
    mode = data.memory_mode.removeprefix('Sparse').lower()
    seed = training.random_seed if data.shuffle else None
    if data.shuffle and seed is None:
        seed = torch.randint(_SHUFFLE_SEED_LIMIT, ()).item()

    # A single native loader needs a common block width that divides the batch.
    # For shuffled multi-store runs, let PIANO interleave blocks across stores.
    if (len(stores) == len(parts) and len(widths) == 1 and not training.batch_size % next(iter(widths))
            and (len(parts) == 1 or not data.shuffle)):
        covariates = [part.aug_data for part in parts] if parts[0].aug_data.shape[1] else None
        loader = AnnTileLoader(
            list(stores.values()), batch_size=training.batch_size, mode=mode, device=run.device,
            covariates=covariates, output='joined', shuffle=data.shuffle, drop_last=data.drop_last, seed=seed,
        )
        return resources.enter_context(loader)

    tiles = {}
    for i, store in stores.items():
        cov = parts[i].aug_data
        dataset = AnnTileDataset(store, mode=mode, device=run.device, covariates=cov if cov.shape[1] else None)
        tiles[i] = resources.enter_context(dataset)
    loader = MultiSourceLoader(parts, tiles, run, seed)
    # ExitStack unwinds in reverse order. Stop outstanding reads before closing
    # the datasets that own their buffers.
    resources.callback(loader.close)
    return loader

def make_dataset(adata, memory_mode, config, encodings, stratify_column):
    """
    Return the dataset over adata in memory_mode, encoded with encodings.

    The dataset class is the memory mode's. stratify_column names the obs column of the class labels. None gives no
    class labels, which queries pass, since a query may lack the column or hold NaN in it. A backed dataset reads only
    the training genes, in their order. The in-memory datasets print their notes on the stored counts only if
    config.output.print_notes is True.
    """
    # The in-memory datasets' notes on how they store the counts (to_stored_csr); backed datasets store none
    notes = config.output.print_notes
    dataset_kwargs = dict(
        memory_mode=memory_mode,
        categorical_covariate_keys=list(config.categorical_covariate_keys),
        continuous_covariate_keys=list(config.data.continuous_covariate_keys),
        obs_encoding_dict=encodings.categorical,
        obs_decoding_dict=encodings.decoding,
        stratify_column=stratify_column,
    )
    if is_indexed_source(adata):
        return _IndexedDataset(adata, encodings.var_names, **dataset_kwargs)
    match memory_mode:
        case 'GPU' | 'CPU':
            return AnnDataset(adata, notes=notes, **dataset_kwargs)
        case 'SparseGPU':
            return SparseGPUAnnDataset(adata, notes=notes, **dataset_kwargs)
        case 'SparseCPU':
            return SparseCPUAnnDataset(
                adata, sparse_continuous_covariate_keys=list(config.data.sparse_continuous_covariate_keys),
                sparse_continuous_covariates_dict=encodings.sparse, notes=notes, **dataset_kwargs,
            )
        case 'backed':
            dataset = BackedAnnDataset(adata, **dataset_kwargs)
            dataset.set_var_subset(pd.Index(encodings.var_names))
            return dataset
    raise NotImplementedError('Only GPU, SparseGPU, SparseCPU, CPU, and backed modes are supported')


class TrainingData:
    """Prepare validated count sources for one model and cache its training dataset on first use."""

    def __init__(self, adatas, layer, copy_adata, memory_mode):
        if memory_mode == 'backed':
            self.adatas = list(adatas)
        else:
            self.adatas = [_training_adata(a, layer, copy_adata) for a in adatas]
        self.training_memory_mode = memory_mode
        self.cached_dataset = None

    @property
    def n_cells(self):
        """The number of training cells, over all training AnnDatas."""
        return int(sum(adata.n_obs for adata in self.adatas))

    def class_sizes(self, stratify_column):
        """The number of training cells of each class of stratify_column, {label: number of cells} (class_sizes)."""
        return class_sizes(self.adatas, stratify_column)

    def set_training_memory_mode(self, memory_mode):
        """
        Make memory_mode the training memory mode (piano.core.devices). Raises RuntimeError if a training dataset of
        another training memory mode is kept.
        """
        if self.cached_dataset is not None and memory_mode != self.training_memory_mode:
            raise RuntimeError(
                f"The training dataset was built in memory_mode='{self.training_memory_mode}', so the training memory "
                f"mode cannot change to '{memory_mode}'"
            )
        self.training_memory_mode = memory_mode

    def check_memory_mode(self, memory_mode):
        """
        Raise ValueError unless memory_mode (a training or inference memory mode, piano.core.devices) can read every
        training AnnData; the error names the first it cannot.
        """
        # Only the memory mode is checked: the counts were checked when the AnnDatas were given
        for index, adata in enumerate(self.adatas):
            check_adata_memory_mode(adata, index, memory_mode)

    def dataset(self, config, encodings):
        """Build the training dataset once. Only training populates this cache."""
        if self.cached_dataset is None:
            self.cached_dataset = self._build_dataset(self.training_memory_mode, config, encodings)
        return self.cached_dataset

    def inference_dataset(self, memory_mode, config, encodings):
        """Reuse a matching training dataset or read a temporary one for this prediction."""
        if self.cached_dataset is not None and memory_mode == self.training_memory_mode:
            return self.cached_dataset
        self.check_memory_mode(memory_mode)
        return self._build_dataset(memory_mode, config, encodings)

    def _build_dataset(self, memory_mode, config, encodings):
        """
        A new dataset over all training AnnDatas, in their order, in memory_mode, with the class labels of config's
        stratify_column; the caller decides whether to keep it (dataset) or not (inference_dataset).
        """
        stratify_column = config.data.stratify_column
        datasets = [make_dataset(adata, memory_mode, config, encodings, stratify_column)
                    for adata in self.adatas]
        if len(datasets) > 1:
            return ConcatAnnDataset(datasets)
        return datasets[0]
