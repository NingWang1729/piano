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

Training data: the encodings of the training covariates (Encodings, from encode_covariates), the training AnnDatas
(TrainingData: the caller's, then the AnnDatas training reads), the datasets built over them or over a query for a
memory mode, and the device of the minibatch indices drawn from them (sampler_device).
Settings come from a Config passed to each call, never stored, apart from the training memory mode, which decides the
one dataset TrainingData keeps. No function here prints (the dataset classes it builds may); only query_dataset
warns (at the caller's line).
"""

from dataclasses import asdict, dataclass

import anndata as ad
import numpy as np
import pandas as pd
import torch

from piano._warnings import warn
from piano.core.adata_checks import check_adata_memory_mode, class_sizes, warn_missing_categorical_values
from piano.utils.covariates import encode_sparse_continuous_covariates
from piano.utils.data import AnnDataset, BackedAnnDataset, ConcatAnnDataset, SparseCPUAnnDataset, SparseGPUAnnDataset
from piano.utils.preprocessing import _get_counts_matrix

# Warning of query_dataset for a query whose genes differ from the training genes (other genes, or another order)
GENE_SUBSET_WARNING = (
    "adata has other genes than the model's, or another order: only the model's genes (var_names), in its order, are "
    "used"
)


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
    def counterfactual_covariates(self):
        """
        get_counterfactual's 'marginal' covariates (float32): each category of a categorical covariate 1/n (n its number
        of categories), zeros for the continuous and sparse continuous covariates.
        """
        categorical = [1 / n for n in self.n_categories for _ in range(n)]
        return np.array(categorical + [0.0] * (self.n_continuous_dims + self.n_sparse_dims), dtype=np.float32)

    @property
    def categorical_mask(self):
        """
        get_counterfactual's 'marginal' mask (float32): 0 for the categorical columns, which the counterfactual values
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


def encode_covariates(adatas, config, encode_categorical):
    """
    The Encodings of the training AnnDatas' covariates for config. encode_categorical numbers the categories (a function
    of piano.utils.covariates, the implementation's: encode_categorical_covariates, or exact scVI mode's
    encode_categorical_covariates_as_pandas); sparse continuous covariates are numbered in sorted order.
    """
    obs_list = [adata.obs for adata in adatas]
    keys = list(config.categorical_covariate_keys)
    _, categorical, decoding = encode_categorical(obs_list, keys, config.data.unlabeled)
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


def must_copy_counts(adata, copy_adata):
    """
    Whether the training AnnData built from in-memory AnnData adata must copy its counts rather than share them:
    with copy_adata, or if adata is a view.
    """
    # A view re-slices its parent on every read and follows edits to it, so it is copied (materialized)
    return copy_adata or adata.is_view


def _training_adata(adata, layer, copy_counts):
    """
    The AnnData training reads for in-memory AnnData adata, with only X, obs and var. X holds adata's counts (adata.X,
    or adata.layers[layer] if layer is not None), copied if copy_counts, else shared with adata.
    """
    # Each dataset stores its own copy of the counts (to_stored_dense, to_stored_csr), so training never changes them
    counts = _get_counts_matrix(adata, layer)
    X = counts.copy() if copy_counts else counts
    # obs and var are always its own: SparseCPU datasets read obs on every batch, so caller edits must not reach them
    return ad.AnnData(X=X, obs=adata.obs.copy(), var=adata.var.copy())


def make_dataset(adata, memory_mode, config, encodings, stratify_column):
    """
    The dataset over adata in memory_mode, encoded with encodings: the dataset class of the memory mode, with the class
    labels of the obs column stratify_column (None: no class labels; queries pass None, as a query may lack the column,
    or hold NaN in it). A backed dataset reads only the training genes, in their order.
    """
    dataset_kwargs = dict(
        memory_mode=memory_mode,
        unlabeled=config.data.unlabeled,  # The datasets otherwise default to 'Unknown'
        categorical_covariate_keys=list(config.categorical_covariate_keys),
        continuous_covariate_keys=list(config.data.continuous_covariate_keys),
        obs_encoding_dict=encodings.categorical,
        obs_decoding_dict=encodings.decoding,
        stratify_column=stratify_column,
    )
    match memory_mode:
        case 'GPU' | 'CPU':
            return AnnDataset(adata, **dataset_kwargs)
        case 'SparseGPU':
            return SparseGPUAnnDataset(adata, **dataset_kwargs)
        case 'SparseCPU':
            return SparseCPUAnnDataset(
                adata, sparse_continuous_covariate_keys=list(config.data.sparse_continuous_covariate_keys),
                sparse_continuous_covariates_dict=encodings.sparse, **dataset_kwargs,
            )
        case 'backed':
            dataset = BackedAnnDataset(adata, **dataset_kwargs)
            dataset.set_var_subset(pd.Index(encodings.var_names))
            return dataset
    raise NotImplementedError('Only GPU, SparseGPU, SparseCPU, CPU, and backed modes are supported')


def query_dataset(adata, memory_mode, config, encodings):
    """
    The dataset over query adata (already checked with check_query_adata) in memory_mode, with the training genes in
    their order. Warns about categorical covariate columns with missing values, and if adata has other genes than the
    training genes or another order (only the training genes are used).
    """
    warn_missing_categorical_values(adata, 'query', config)
    if memory_mode != 'backed':
        var_names = pd.Index(encodings.var_names)
        if config.data.layer is not None:
            # The datasets read counts from X: an AnnData whose X is the query's layer, not copied (the datasets copy
            # it). obs and var stay the caller's: the query dataset lives only for one call
            adata = ad.AnnData(X=_get_counts_matrix(adata, config.data.layer), obs=adata.obs, var=adata.var)
        if not (len(adata.var_names) == len(var_names) and (adata.var_names == var_names).all()):
            # The datasets copy X, so a view with the training genes is enough
            warn(GENE_SUBSET_WARNING)
            adata = adata[:, var_names]
    return make_dataset(adata, memory_mode, config, encodings, stratify_column=None)


def sampler_device(memory_mode):
    """Return the device of the minibatch indices: the GPU in the GPU memory modes if one is available, else the CPU."""
    return 'cuda' if memory_mode in ("GPU", "SparseGPU") and torch.cuda.is_available() else 'cpu'


class TrainingData:
    """
    The training AnnDatas: first the caller's, then (prepare_adatas) the AnnDatas training reads; and the training
    dataset over them, built once for the training memory mode and kept. Not saved: a pickled or copied Composer drops
    it.
    """

    def __init__(self, adatas):
        self.adatas = list(adatas)
        # Whether prepare_adatas ran, so a second call changes nothing
        self._adatas_prepared = False
        # The training memory mode (set_memory_mode), the only memory mode whose dataset is kept
        self._memory_mode = None
        self._dataset = None

    @property
    def n_cells(self):
        """The number of training cells, over all training AnnDatas."""
        return int(sum(adata.n_obs for adata in self.adatas))

    def class_sizes(self, stratify_column):
        """The number of training cells of each class of stratify_column, {label: number of cells} (class_sizes)."""
        return class_sizes(self.adatas, stratify_column)

    def prepare_adatas(self, layer, copy_adata, memory_mode):
        """
        Replace the caller's training AnnDatas by the AnnDatas training reads, once (a second call changes nothing, even
        with other arguments):
        - memory_mode: 'backed' AnnDatas are used as they are (their counts stay on disk); in any other memory mode each
          AnnData is replaced by one with only X, obs and var, obs and var always copied;
        - layer: the layer that holds the counts (None: X), which become the new AnnData's X;
        - copy_adata: copy the counts; otherwise they are shared with the caller's AnnData, unless it is a view, whose
          counts are always copied (must_copy_counts).
        """
        if self._adatas_prepared:
            return
        if memory_mode != 'backed':
            self.adatas = [_training_adata(adata, layer, must_copy_counts(adata, copy_adata)) for adata in self.adatas]
        self._adatas_prepared = True

    def has_prepared_adatas(self):
        """Whether prepare_adatas made the AnnDatas training reads (its settings then hold for this TrainingData)."""
        return self._adatas_prepared

    def drop_dataset(self):
        """Drop the kept training dataset (stale, e.g. after the encodings changed), so the next dataset() builds it."""
        self._dataset = None

    def set_memory_mode(self, memory_mode):
        """
        Make memory_mode the training memory mode. Raises RuntimeError if a dataset of another memory mode is kept (the
        Composer refuses a memory mode change after prepare_data first).
        """
        if self.has_dataset() and memory_mode != self._memory_mode:
            raise RuntimeError(
                f"The training dataset was built in memory_mode='{self._memory_mode}', so the training memory mode "
                f"cannot change to '{memory_mode}'"
            )
        self._memory_mode = memory_mode

    def check_memory_mode(self, memory_mode):
        """Raise ValueError unless memory_mode can read every training AnnData; the error names the first it cannot."""
        # Only the memory mode is checked: the counts were checked when the AnnDatas were given
        for index, adata in enumerate(self.adatas):
            check_adata_memory_mode(adata, index, memory_mode)

    def has_dataset(self):
        """Whether the training dataset was built and kept (dataset() in the training memory mode)."""
        return self._dataset is not None

    def kept_dataset(self):
        """The kept training dataset (call only if has_dataset()); never builds one."""
        return self._dataset

    def dataset(self, config, encodings):
        """
        The training dataset, in the training memory mode (set_memory_mode): built on the first call, then kept and
        returned by later calls. config gives the stratify column and the other settings; its memory_mode is not read.
        A caller wanting another memory mode uses inference_dataset.
        """
        if not self.has_dataset():
            self._dataset = self._build_dataset(self._memory_mode, config, encodings)
        return self.kept_dataset()

    def inference_dataset(self, memory_mode, config, encodings):
        """
        The dataset of the training cells for one inference call in memory_mode: the kept training dataset when one is
        kept in memory_mode (has_dataset() and memory_mode is the training memory mode), else a new one that is not kept
        (built after checking that memory_mode can read the training AnnDatas; ValueError otherwise).
        """
        if self.has_dataset() and memory_mode == self._memory_mode:
            return self.kept_dataset()
        self.check_memory_mode(memory_mode)
        return self._build_dataset(memory_mode, config, encodings)

    def _build_dataset(self, memory_mode, config, encodings):
        """
        A new dataset over all training AnnDatas, in their order, in memory_mode, with the class labels of config's
        stratify_column; the caller decides whether to keep it (dataset) or not (inference_dataset).
        """
        stratify_column = config.data.stratify_column
        datasets = [make_dataset(adata, memory_mode, config, encodings, stratify_column) for adata in self.adatas]
        if len(datasets) > 1:
            return ConcatAnnDataset(datasets)
        return datasets[0]
