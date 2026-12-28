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

from piano.core.adata_checks import check_adata_memory_mode, class_sizes, is_indexed_source
from piano.core.multi_source import source_rows
from piano.core.panels import panel_encoding
from piano.data import DataSource
from piano.utils.covariates import encode_sparse_continuous_covariates
from piano.utils.data import (
    AnnDataset, BackedAnnDataset, SparseCPUAnnDataset, SparseGPUAnnDataset, StoredBatch,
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
    # Training genes in first-seen order across the sources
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
    gene_availability: tuple | None = None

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
        panels = values.get("gene_availability")
        sparse = {key: (n_categories, dict(indices)) for key, (n_categories, indices) in values['sparse'].items()}
        return Encodings(
            var_names=tuple(values['var_names']), categorical=values['categorical'], decoding=values['decoding'],
            sparse=sparse, continuous=tuple(values['continuous']),
            gene_availability=None if panels is None else tuple(tuple(row) for row in panels),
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
    genes = tuple(str(name) for name in adatas[0].var_names)
    panels = None
    if config.model.gene_availability is not None:
        codes = categorical[keys[0]]
        genes, panels = panel_encoding(adatas, config.model.gene_availability, codes)
    return Encodings(
        var_names=genes, gene_availability=panels,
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

    def __init__(self, source, genes, rows=None, **settings):
        self.source = source
        # Map model genes to positions in this view once. A missing label maps to -1,
        # which a reader could otherwise interpret as the last gene.
        self.columns = source.var_names.get_indexer(genes)
        if (self.columns < 0).any():
            missing = np.asarray(genes)[self.columns < 0]
            raise ValueError(f"Source is missing {len(missing)} training genes, e.g. {list(missing[:5])}")
        self.source_rows = rows
        self._initialize_cells(source.obs if rows is None else source.obs.iloc[rows], **settings)

    def stored_batch(self, index):
        # The reader takes a vector of CPU positions, even for one cell. Keep a
        # one-row matrix through conversion and remove that axis only for a scalar index.
        rows = torch.as_tensor(index).cpu()
        cells = np.atleast_1d(rows.numpy())
        if self.source_rows is not None:
            # Covariates were selected at construction. Translate only the count
            # lookup back to the source view, leaving the covariate index local.
            cells = self.source_rows[cells]
        counts = self.source.X.read(cells, self.columns).toarray()
        if counts.dtype != np.uint16:
            raise TypeError(f"X.read returned {counts.dtype} counts, expected uint16")
        tensor = counts_to_tensor(counts).to(self.aug_data.device)
        counts = self._model_counts(tensor)
        return StoredBatch(counts[0] if rows.ndim == 0 else counts, self.aug_data[index])

def has_indexed_sources(parts):
    """Whether any source provides indexed count reads."""
    return any(isinstance(part, _IndexedDataset) for part in parts)

def make_dataset(adata, memory_mode, config, encodings, stratify_column, rows=None, *, require_integer_counts=False,
                 gene_presence_mask=None):
    """
    Return the dataset over adata in memory_mode, encoded with encodings.

    The dataset class is the memory mode's. stratify_column names the obs column of the class labels. None gives no
    class labels, which queries pass, since a query may lack the column or hold NaN in it. A backed dataset reads only
    the training genes, in their order. The in-memory datasets print their notes on the stored counts only if
    config.output.print_notes is True.

    gene_presence_mask is a Boolean vector in model gene order. True means the source view contains that gene.
    With None, infer the mask from the view if gene availability is configured, or use all model genes otherwise.
    """
    genes = pd.Index(encodings.var_names)
    # A latent query supplies its own mask. Otherwise align panel inputs against the view,
    # even when the backing file contains additional genes.
    if gene_presence_mask is None and encodings.gene_availability is not None:
        gene_presence_mask = genes.isin(adata.var_names)
    if gene_presence_mask is not None:
        genes = genes[gene_presence_mask]
        if memory_mode != 'backed' and not is_indexed_source(adata) and not adata.var_names.equals(genes):
            adata = adata[:, genes]
    dataset = _source_dataset(adata, genes, memory_mode, config, encodings, stratify_column, rows,
                              require_integer_counts)
    if gene_presence_mask is not None and not gene_presence_mask.all():
        dataset.set_panel_columns(gene_presence_mask)
    return dataset

def _source_dataset(adata, genes, memory_mode, config, encodings, stratify_column, rows, require_integer_counts):
    """Build a reader for the genes physically present in one source, in model order."""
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
        return _IndexedDataset(adata, genes, rows, **dataset_kwargs)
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
            dataset = BackedAnnDataset(adata, source_rows=rows, require_integer_counts=require_integer_counts,
                                       **dataset_kwargs)
            dataset.set_var_subset(genes)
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
        self.cached_datasets = None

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
        if self.cached_datasets is not None and memory_mode != self.training_memory_mode:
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

    def datasets(self, config, encodings):
        """Prepare each source once. Only training populates this cache."""
        if self.cached_datasets is None:
            self.cached_datasets = self._build_datasets(self.training_memory_mode, config, encodings,
                                                       require_integer_counts=config.model.count_thinning is not None)
        return self.cached_datasets

    def inference_datasets(self, memory_mode, config, encodings):
        """Reuse cached sources in the same memory mode or prepare temporary ones."""
        if self.cached_datasets is not None and memory_mode == self.training_memory_mode:
            return self.cached_datasets
        self.check_memory_mode(memory_mode)
        return self._build_datasets(memory_mode, config, encodings)

    def selected_datasets(self, rows, memory_mode, config, encodings):
        """Prepare requested cells only, returning their positions in the temporary datasets."""
        if self.cached_datasets is not None and memory_mode == self.training_memory_mode:
            return self.cached_datasets, rows
        self.check_memory_mode(memory_mode)
        boundaries = np.cumsum([0, *(a.n_obs for a in self.adatas)])
        parts = []
        # Each temporary dataset groups requests from one source. For sources A and B,
        # a request [B0, A1, A1] builds [A1, A1, B0]. Reading slots [2, 0, 1] restores
        # the request order and keeps both occurrences available for independent draws.
        positions = np.empty_like(rows)
        offset = 0
        for i, where, local in source_rows(rows, boundaries):
            # Each occurrence gets its own slot. The loader restores interleaved requests.
            positions[where] = offset + np.arange(len(local))
            source = self.adatas[i]
            if memory_mode != 'backed' and not is_indexed_source(source):
                source = source[local, :]
                local = None
            part = make_dataset(source, memory_mode, config, encodings, None, local)
            parts.append(part)
            offset += len(part)
        return parts, positions

    def _build_datasets(self, memory_mode, config, encodings, *, require_integer_counts=False):
        """Prepare each source once, preserving input order for training and prediction."""
        return [make_dataset(adata, memory_mode, config, encodings, config.data.stratify_column,
                             require_integer_counts=require_integer_counts)
                for adata in self.adatas]
