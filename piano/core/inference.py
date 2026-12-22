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

Prepare inference over training cells or a query. Validate inputs, build the loader, encode counterfactual
covariates, and supply the torch settings used by the model classes when they call the network.
"""

from collections.abc import Iterable
from contextlib import contextmanager
from functools import partial

import anndata as ad
import numpy as np
import pandas as pd

from piano._warnings import warn
from piano.core.adata_checks import (
    categorical_argument, check_query_adata, format_unseen_values, is_indexed_source, query_obs, unseen_categorical_values,
    unseen_sparse_categories, warn_missing_categorical_values, warn_unseen_categorical_values,
    warn_unseen_sparse_categories,
)
from piano.core.config import canonical_memory_mode, is_integer
from piano.core.devices import MEMORY_MODE_FALLBACK_WARNING, available_memory_mode, is_auto, loader_num_workers
from piano.core.model_factory import model_implementation
from piano.core.torch_settings import matmul_precision
from piano.core.loaders import PredictionBatches, make_loader, map_ordered
from piano.core.training_data import parts_with_indexed_sources, make_dataset
from piano.utils.covariates import UNLABELED
from piano.utils.preprocessing import _get_counts_matrix

# Warning of query_dataset for a query whose genes differ from the training genes (other genes, or another order)
GENE_SUBSET_WARNING = (
    "adata has other genes than the model's, or another order: only the model's genes (var_names), in its order, are "
    "used"
)


# ---------------------------------------------------------------------------
# Torch settings for prediction
# ---------------------------------------------------------------------------
@contextmanager
def inference_settings(config):
    """Apply the model's matmul precision and backend settings, then restore the caller's settings."""
    with matmul_precision(config.training.matmul_precision), model_implementation(config.model).inference_context():
        yield


# ---------------------------------------------------------------------------
# A call's memory mode, dataset and loader
# ---------------------------------------------------------------------------
def inference_memory_mode(memory_mode, config):
    """
    The inference memory mode (piano.core.devices) a call of latents or counterfactuals reads its cells with: for None,
    config's memory_mode, the training memory mode (already usable on this machine); else memory_mode in its canonical
    spelling, falling back to the CPU without a CUDA GPU with a warning (available_memory_mode).
    """
    if memory_mode is None:
        return config.data.memory_mode
    return available_memory_mode(canonical_memory_mode(memory_mode), MEMORY_MODE_FALLBACK_WARNING)


def query_dataset(adata, memory_mode, config, encodings):
    """
    The dataset over query adata (already checked with check_query_adata) in memory_mode, with the training genes in
    their order. Warns about categorical covariate columns with missing values, and if adata has other genes than the
    training genes or another order (only the training genes are used).
    """
    warn_missing_categorical_values(adata, 'query', config)
    if memory_mode != 'backed' and not is_indexed_source(adata):
        var_names = pd.Index(encodings.var_names)
        if config.data.layer is not None:
            # The datasets read counts from X: an AnnData whose X is the query's layer, not copied (the datasets copy
            # it). obs and var stay the caller's: the query dataset lives only for one call
            adata = ad.AnnData(X=_get_counts_matrix(adata, config.data.layer), obs=adata.obs, var=adata.var)
        if not (len(adata.var_names) == len(var_names) and (adata.var_names == var_names).all()):
            # The datasets copy X, so a view with the training genes is enough
            warn(GENE_SUBSET_WARNING)
            adata = adata[:, var_names]
    return make_dataset(adata, memory_mode, config, encodings, None)


def _inference_num_workers(num_workers, memory_mode, device):
    """
    Return the number of DataLoader workers for an inference loader over a dataset in memory_mode (the one it actually
    uses, after any CPU fallback), for a model on device: 0 in a GPU memory mode, with a warning if num_workers > 0;
    else num_workers, with 'auto' resolved as for training (piano.core.devices.auto_num_workers).
    """
    # GPU and SparseGPU datasets hold CUDA tensors, which forked worker processes cannot use. 'auto' gives 0 there
    # without a warning, as it asks for no particular number
    if memory_mode in ('GPU', 'SparseGPU') and not is_auto(num_workers) and num_workers > 0:
        warn(
            f"memory_mode='{memory_mode}' holds the data on the GPU, which worker processes cannot use: using "
            f"num_workers=0 for this call instead of num_workers={num_workers}"
        )
        return 0
    return loader_num_workers(num_workers, memory_mode, device)


def inference_loader(dataset, batch_size, memory_mode, num_workers, device, *, indices=None):
    """Read selected cells in order, retaining the final partial batch."""
    workers = _inference_num_workers(num_workers, memory_mode, device)
    loader, _ = make_loader(dataset, batch_size=batch_size, memory_mode=memory_mode, device=device,
                            num_workers=workers, indices=indices)
    return loader

def _source_loader(parts, batch_size, memory_mode, device):
    """Ask a compatible group of stores for one joined prediction loader."""
    sources = [getattr(part, 'source', None) for part in parts]
    factory = getattr(sources[0], 'inference_loader_for_stores', None)
    if not callable(factory) or any(type(source) is not type(sources[0]) for source in sources):
        return None
    # Column numbers are local to each view. Pass the ordered gene names
    # so every store can resolve the same model inputs in its own coordinates.
    genes = sources[0].var_names[parts[0].columns]
    covariates = [part.aug_data for part in parts] if parts[0].aug_data.shape[1] else None
    return factory(sources, genes=genes, covariates=covariates, batch_size=batch_size, device=device,
                   mode=memory_mode.removeprefix('Sparse').lower())

def _map_sources(predict, *, parts, batch_size, memory_mode, device, width):
    """Write each source into its own slice. Keep only one reader open at a time."""
    result = np.empty((sum(map(len, parts)), width), dtype=np.float32)
    start = 0
    for part in parts:
        # Each reader writes positions relative to its own source. A view of the
        # final array supplies the global offset without a second copy or concatenation.
        dest = result[start:start + len(part)]
        loader = _source_loader([part], batch_size, memory_mode, device)
        if loader is None:
            batches = inference_loader(part, batch_size, memory_mode, 0, device)
            map_ordered(batches, predict, out=dest)
        else:
            with loader as active:
                active.map_batches(predict, out=dest)
        start += len(part)
    return result

def wrap_scalar_index(indices):
    """Return batchable observation indices and whether the caller should remove the row axis.

    Wrap a single position or name so the loader can process it as a one-row batch.
    For indices=8 the caller returns a vector. For indices=[8] it keeps a one-row
    matrix. Pass through None and non-scalar selections with a false flag.
    A boolean mask needs one entry per observation, so reject a lone boolean.
    """
    if indices is None or np.ndim(indices) != 0:
        return indices, False
    rows = np.atleast_1d(indices)
    if rows.dtype.kind == 'b':
        raise TypeError("pass a boolean mask with one entry per observation")
    return rows, True

def _cell_positions(dataset, indices):
    """Resolve positions, a mask, or exact observation names in input order."""
    values = np.asarray(indices)
    if values.ndim != 1:
        raise ValueError("indices must be one-dimensional")
    if values.dtype.kind == 'b':
        if len(values) != len(dataset):
            raise ValueError("boolean mask must have one entry per observation")
        return np.flatnonzero(values)
    if not len(values):
        return np.empty(0, dtype=np.int64)
    if values.dtype.kind in 'iu':
        if isinstance(indices, (list, tuple)) and any(isinstance(i, (bool, np.bool_)) for i in indices):
            raise TypeError("indices cannot mix positions and booleans")
        if np.any(values >= len(dataset)) or (values.dtype.kind == 'i' and np.any(values < -len(dataset))):
            raise IndexError("observation position out of range")
        return values.astype(np.int64) % len(dataset)

    names = np.asarray(indices, dtype=object)
    if not all(isinstance(name, str) for name in names):
        raise TypeError("indices must contain positions, observation names, or a boolean mask")
    parts = getattr(dataset, 'datasets', [dataset])
    index = parts[0].obs.index.append([part.obs.index for part in parts[1:]])
    unique = ~index.duplicated(keep=False)
    if index[~unique].isin(names).any():
        raise ValueError("ambiguous observation name, use positions or a boolean mask")
    # The lookup skips ambiguous names, so its positions refer to the filtered
    # index. Map them back to original rows only after rejecting missing names (-1).
    positions = index[unique].get_indexer(names)
    if (positions < 0).any():
        raise KeyError(names[positions < 0][0])
    return np.flatnonzero(unique)[positions]

@contextmanager
def prediction_batches(dataset, batch_size, memory_mode, config, device, traversal, width, indices=None):
    """Prefer one shared reader, then per-source readers. Exact calls keep their batch boundaries."""
    workers = config.data.num_workers
    if indices is not None:
        rows = _cell_positions(dataset, indices)
        if not len(rows):
            yield PredictionBatches(lambda predict: np.empty((0, width), dtype=np.float32))
            return
        order = None
        source = getattr(dataset, 'source', None)
        preferred = getattr(getattr(source, 'X', None), 'preferred_read_order', None)
        if traversal == 'auto' and not config.model.exact and len(rows) > batch_size and callable(preferred):
            order = np.asarray(preferred(rows))
            # The reader can group nearby cells to reuse decoded blocks. Require a
            # permutation of request slots so repeated cells still get separate outputs
            # and no uninitialized slot survives the scatter back to request order.
            if (order.shape != rows.shape or order.dtype.kind not in 'iu' or order.min() < 0
                    or order.max() >= len(rows) or not np.all(np.bincount(order.astype(np.intp, copy=False)) == 1)):
                raise ValueError("preferred_read_order must return a permutation of request positions")
            rows = rows[order]
        loader = inference_loader(dataset, batch_size, memory_mode, workers, device, indices=rows)
        yield PredictionBatches(partial(map_ordered, loader, n_cells=len(rows), order=order))
        return
    # Only a full traversal can hand the whole store to its own loader.
    # Keep the ordinary loader for exact batch boundaries or explicit workers.
    if traversal == 'auto' and not config.model.exact and workers in (0, 'auto'):
        parts = parts_with_indexed_sources(dataset)
        if parts:
            loader = _source_loader(parts, batch_size, memory_mode, device)
            if loader is not None:
                with loader as active:
                    yield PredictionBatches(active.map_batches)
                return
            if len(parts) > 1:
                yield PredictionBatches(partial(_map_sources, parts=parts, batch_size=batch_size,
                                                memory_mode=memory_mode, device=device, width=width))
                return

    loader = inference_loader(dataset, batch_size, memory_mode, workers, device)
    yield PredictionBatches(partial(map_ordered, loader, n_cells=len(dataset)))

# ---------------------------------------------------------------------------
# Checks of a call's arguments, before any data are read
# ---------------------------------------------------------------------------
def check_mc_samples(mc_samples):
    """
    Raise a ValueError unless mc_samples is 0 (use each cell's posterior mean) or a positive number of posterior draws.

    The number is an integer, numpy's included; bools and floats are refused.
    """
    if not is_integer(mc_samples) or mc_samples < 0:
        raise ValueError(
            f"mc_samples must be 0 (posterior mean) or a positive number of posterior draws, not {mc_samples!r}"
        )


def canonical_counterfactual_covariates(covariates, config):
    """
    The canonical form of covariates for get_counterfactuals, which the checks and the encoding expect: each categorical
    covariate's labels as a list (_counterfactual_label_list), read from the caller's object once, so that a one-shot
    iterable (e.g. a generator) is never read again. 'marginal', the other covariates, and covariates that are not a
    dict are kept as given. Raises ValueError for a 0-dimensional array label.
    """
    if not isinstance(covariates, dict):
        return covariates
    categorical_keys = set(config.categorical_covariate_keys)
    return {
        key: _counterfactual_label_list(key, value) if key in categorical_keys and not _is_marginal(value) else value
        for key, value in covariates.items()
    }


def check_counterfactual_covariates(covariates, config):
    """
    Raise if covariates is not 'marginal', None or a dict of config's covariates with usable values, since anything else
    would return a reconstruction silently. A dict is expected as canonical_counterfactual_covariates gives it, so
    that one-shot iterables of labels were read once already.
    """
    if isinstance(covariates, dict):
        _check_counterfactual_covariate_keys(covariates, config)
        _check_counterfactual_categorical_values_not_missing(covariates, config)
        _check_counterfactual_categorical_values_not_empty(covariates, config)
    elif not (covariates is None or _is_marginal(covariates)):
        raise ValueError(
            f"covariates must be 'marginal', None or a dict mapping covariate keys to values, got {covariates!r}"
        )


def _is_marginal(value):
    """
    Whether value, covariates or one categorical covariate's value, is 'marginal' (averaged over every category).
    """
    # The type is tested first: == on an array of labels compares elementwise, and its truth value is ambiguous
    return isinstance(value, str) and value == 'marginal'


def _check_counterfactual_covariate_keys(covariates, config):
    """
    Raise if a key of covariates is not a covariate of config, since unknown keys would be ignored silently. Sparse
    continuous covariates are keyed by their category column; their value column is not a valid key.
    """
    sparse_keys = config.data.sparse_continuous_covariate_keys
    category_columns = [category_column for (category_column, _) in sparse_keys]
    continuous_keys = list(config.data.continuous_covariate_keys)
    valid_keys = list(config.categorical_covariate_keys) + continuous_keys + category_columns
    for (category_column, value_column) in sparse_keys:
        if value_column in covariates and value_column not in valid_keys:
            raise ValueError(
                f"'{value_column}' is the value column of sparse continuous covariate '{category_column}'; "
                f"give counterfactual values as {{'{category_column}': {{category: value}}}}"
            )
    unknown_keys = [key for key in covariates if key not in valid_keys]
    if unknown_keys:
        raise ValueError(f"Unknown covariate keys {unknown_keys} in covariates; valid keys are {valid_keys}")


def _check_counterfactual_categorical_values_not_missing(covariates, config):
    """
    Raise if a categorical covariate in covariates is given a missing value (NaN, None, pd.NA), alone or in a list.
    Missing values are not labels: they would be matched as the strings 'nan' or 'None' (or fail with a bare
    TypeError for pd.NA), so the user is told to pass the unlabeled value to mean 'no label'.
    """
    for key in config.categorical_covariate_keys:
        if key not in covariates:
            continue
        value = covariates[key]
        # pd.isna is only asked about scalars, since it is elementwise for arrays
        if any(pd.api.types.is_scalar(v) and pd.isna(v) for v in _counterfactual_label_list(key, value)):
            raise ValueError(
                f"Missing value in covariates for categorical covariate '{key}' (got {value!r}): missing values are "
                f"not labels; pass the unlabeled value '{UNLABELED}' to mean 'no label'"
            )


def _check_counterfactual_categorical_values_not_empty(covariates, config):
    """
    Raise if a categorical covariate in covariates is given no values (an empty list, tuple or array), which name no
    label to decode the cells with.
    """
    for key in config.categorical_covariate_keys:
        if key in covariates and not _counterfactual_label_list(key, covariates[key]):
            raise ValueError(
                f"No values in covariates for categorical covariate '{key}' (got {covariates[key]!r}): give a training "
                f"label, a list of them, or 'marginal'"
            )


def _counterfactual_label_list(key, value):
    """
    The labels given for the categorical covariate key of a counterfactual, as a list: a single label (a string too)
    becomes a list of one; a list, tuple, array, pandas Series or other iterable is read once. Raises ValueError for a
    0-dimensional numpy array, which holds one label but cannot be iterated.
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        raise ValueError(
            f"Categorical covariate '{key}' got a 0-dimensional array ({value!r}): pass the label itself, e.g. "
            f"value.item(), or a list of labels"
        )
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return list(value)
    return [value]


def check_unseen_values_not_used(unseen_categorical, unseen_sparse, covariates, config):
    """
    Raise if get_counterfactuals would decode query cells with a covariate value not seen in training: covariates keeps
    the cells' own value of a column listed in unseen_sparse (unseen_sparse_categories) or unseen_categorical
    (unseen_categorical_values). The sparse continuous covariates are checked first.
    """
    _check_unseen_sparse_categories_not_used(unseen_sparse, covariates)
    _check_unseen_categorical_values_not_used(unseen_categorical, covariates, config)


def _check_unseen_sparse_categories_not_used(unseen, covariates):
    """
    Raise if a column of unseen (from unseen_sparse_categories) keeps the cells' original covariate: covariates is None,
    'marginal' (which averages categorical covariates only) or a dict without that column. Those cells would be decoded
    as untreated.
    """
    # Only a dict naming the category column replaces it; None and 'marginal' keep every sparse covariate
    replaced = _replaced_columns(covariates, marginal_columns=())
    problems = []
    for column, unseen_values in unseen.items():
        if column in replaced:
            continue
        problems.append(
            f"adata.obs {format_unseen_values(column, unseen_values)}, and covariates does not replace this "
            f"covariate, so those cells would be encoded as zeros in every column of it, i.e. as untreated; pass "
            f"covariates={{'{column}': {{category: value}}}} or {{'{column}': {{}}}} to replace it, or drop or "
            f"relabel those cells"
        )
    if problems:
        raise ValueError('; '.join(problems))


def _check_unseen_categorical_values_not_used(unseen, covariates, config):
    """
    Raise if the counterfactual would decode cells with a categorical value not seen in training (unseen, from
    unseen_categorical_values). The decoder would see those cells as unlabeled, not as their own category.

    This happens for each column that covariates leaves as it is: covariates=None, or a dict without that column.
    It does not happen with covariates='marginal' (which replaces every categorical covariate) or a dict that sets
    the column, since the cells' own values are then not used.
    """
    replaced = _replaced_columns(covariates, marginal_columns=config.categorical_covariate_keys)
    problems = []
    for column, unseen_values in unseen.items():
        if column in replaced:
            continue
        problems.append(
            f"adata.obs {format_unseen_values(column, unseen_values, categorical_argument(config, column))}, "
            f"and covariates does not replace this covariate, so those cells would be decoded as unlabeled "
            f"('{UNLABELED}'), not as their own category; pass covariates='marginal' or "
            f"{{'{column}': <a training label, or 'marginal'>}} to replace it, or relabel those cells"
        )
    if problems:
        raise ValueError('; '.join(problems))


def _replaced_columns(covariates, marginal_columns):
    """
    The covariate columns covariates replaces, so the cells' own values of them are not decoded: marginal_columns for
    'marginal', a dict's keys, none for None.
    """
    if _is_marginal(covariates):
        return set(marginal_columns)
    return set(covariates) if isinstance(covariates, dict) else set()


# ---------------------------------------------------------------------------
# Checks of a query AnnData, before its dataset is built
# ---------------------------------------------------------------------------
def validate_latent_query(adata, memory_mode, config, encodings):
    """
    Raise if query adata cannot be embedded in memory_mode, then warn about its new covariate values.

    The checks cover the type, the genes and the covariate columns. All of them run before any warning, so a query that
    raises does not also warn. The latent representation does not use covariates, so new values are fine. For example,
    the batch of a new dataset can be mapped onto a trained reference. Each column warns once.
    """
    check_query_adata(adata, config, pd.Index(encodings.var_names), memory_mode)
    warn_unseen_sparse_categories(
        unseen_sparse_categories(adata, config, encodings),
        "their cells are encoded as zeros in every column of this covariate, i.e. as untreated; the latent "
        "representation does not use covariates, so it is not affected",
    )
    warn_unseen_categorical_values(
        unseen_categorical_values(query_obs(adata, memory_mode), config, encodings), config,
        f"their cells are encoded as unlabeled ('{UNLABELED}': zeros in every column of this covariate); "
        "the latent representation does not use covariates, so it is not affected",
    )


def validate_counterfactual_query(adata, covariates, memory_mode, config, encodings):
    """
    Raise if query adata cannot be decoded in memory_mode with covariates, then warn about values covariates replaces.

    The checks cover the type, the genes and the covariate columns. A covariate value not seen in training also raises
    if covariates leaves it in place, since the decoder has no encoding for it. A value not seen in training that
    covariates replaces is not used, and gets a warning instead. Each column warns once. All checks run before any
    warning, and before the query dataset is built (for example, copied to the GPU).
    """
    check_query_adata(adata, config, pd.Index(encodings.var_names), memory_mode)
    unseen_sparse = unseen_sparse_categories(adata, config, encodings)
    unseen_categorical = unseen_categorical_values(query_obs(adata, memory_mode), config, encodings)
    check_unseen_values_not_used(unseen_categorical, unseen_sparse, covariates, config)
    warn_unseen_sparse_categories(
        unseen_sparse,
        "their original category is replaced by the counterfactual values in covariates, so it is not used",
    )
    warn_unseen_categorical_values(
        unseen_categorical, config,
        "their original value is replaced by the counterfactual values in covariates, so it is not used",
    )


# ---------------------------------------------------------------------------
# The counterfactual covariates as the decoder's mask and values
# ---------------------------------------------------------------------------
def counterfactual_mask_and_values(covariates, encodings):
    """
    The mask and values for decoding counterfactual covariates 'marginal' or a dict (as
    canonical_counterfactual_covariates gives it, checked with check_counterfactual_covariates; covariates=None needs
    neither, as the cells' own covariates are decoded):
    for 'marginal', the Encodings' marginal mask and values (each categorical covariate averaged over its categories,
    the others kept); for a dict, _encode_counterfactual_covariates. Both are float32 arrays with one entry per
    covariate column of encodings, in the network's order.
    """
    if _is_marginal(covariates):
        return encodings.marginal_counterfactual_mask, encodings.marginal_counterfactual_values
    return _encode_counterfactual_covariates(covariates, encodings)


def _encode_counterfactual_covariates(covariates, encodings):
    """
    The mask and values the decoder uses in place of the cells' covariates for covariates (a dict, checked with
    check_counterfactual_covariates, so no categorical covariate has an empty list of values): the columns of each
    covariate covariates names get mask 0 and the given values; the others keep the cells' own values (mask 1, value
    0). Both are float32 arrays over the covariate columns of encodings, in the network's order (categorical,
    continuous, sparse continuous). A categorical covariate takes a label, a list of labels or 'marginal'
    (_categorical_values), a continuous one a number, and a sparse continuous one {category: value} or None
    (_sparse_values).
    """
    blocks = [
        *_categorical_blocks(covariates, encodings),
        *_continuous_blocks(covariates, encodings),
        *_sparse_blocks(covariates, encodings),
    ]
    # A network without covariates has no blocks: an empty mask and values, as covariates='marginal' gives it
    # (np.concatenate refuses an empty list)
    empty = np.zeros(0, dtype=np.float32)
    mask = np.concatenate([empty, *(block_mask for block_mask, _ in blocks)])
    values = np.concatenate([empty, *(block_values for _, block_values in blocks)])
    return mask, values


def _kept_block(n_columns):
    """The (mask, values) block of a covariate covariates leaves as it is: the cells' own values, nothing added."""
    return np.ones(n_columns, dtype=np.float32), np.zeros(n_columns, dtype=np.float32)


def _replaced_block(values):
    """The (mask, values) block of a covariate covariates replaces by values (float32): none of the cells' values."""
    return np.zeros(len(values), dtype=np.float32), values


def _categorical_blocks(covariates, encodings):
    """The (mask, values) block of each categorical covariate, one column per category, in the network's order."""
    blocks = []
    for (key, codes), n_categories in zip(encodings.categorical.items(), encodings.n_categories):
        if key in covariates:
            blocks.append(_replaced_block(_categorical_values(key, covariates[key], codes, n_categories)))
        else:
            blocks.append(_kept_block(n_categories))
    return blocks


def _categorical_values(key, value, codes, n_categories):
    """
    The values of the categorical covariate key (its codes {label: code}, n_categories columns) for the counterfactual
    value(s) value (not empty: check_counterfactual_covariates): one value is one-hot; k values are each 1/k;
    'marginal' sets all n values to 1/n. The unlabeled value (e.g. 'Unknown') is all zeros, as unlabeled cells are in
    training. Values are matched to the training labels by str(value), as the labels were built, so 1, 1.0 or True
    match the labels '1', '1.0' or 'True'.
    """
    if _is_marginal(value):
        return np.full(n_categories, 1.0 / n_categories, dtype=np.float32)  # Marginalize over all n possible values

    # Training labels are stored as str(value) (encode_categorical_covariates), so match values by the same string;
    # remove duplicates after the conversion (e.g. 1 and '1'), preserving order
    labels = list(dict.fromkeys(str(v) for v in _counterfactual_label_list(key, value)))
    k = len(labels)

    values = np.zeros(n_categories, dtype=np.float32)
    for label in labels:
        if label not in codes:
            valid_labels = sorted(name for name, code in codes.items() if code >= 0)
            raise ValueError(
                f"Invalid value '{label}' for covariate '{key}': use one of the training labels {valid_labels}, "
                f"a list of them, or 'marginal'"
            )
        if codes[label] < 0:
            continue  # The unlabeled value (encoded -1) is all zeros, as for unlabeled cells in training
        values[codes[label]] = 1.0 / k  # Marginalize over k specified values (one-hot if k = 1)
    return values


def _continuous_blocks(covariates, encodings):
    """The (mask, values) block of each continuous covariate, one column each, in the network's order."""
    blocks = []
    for key in encodings.continuous:
        if key in covariates:
            values = np.zeros(1, dtype=np.float32)
            values[0] = covariates[key]  # numpy's conversion to float32
            blocks.append(_replaced_block(values))
        else:
            blocks.append(_kept_block(1))
    return blocks


def _sparse_blocks(covariates, encodings):
    """
    The (mask, values) block of each sparse continuous covariate, keyed by its category column, one column per
    category, in the network's order.
    """
    blocks = []
    for category_column, (n_categories, indices) in encodings.sparse.items():
        if category_column in covariates:
            values = _sparse_values(category_column, covariates[category_column], n_categories, indices)
            blocks.append(_replaced_block(values))
        else:
            blocks.append(_kept_block(n_categories))
    return blocks


def _sparse_values(category_column, values_by_category, n_categories, indices):
    """
    The values of the sparse continuous covariate category_column (indices {category: column}) for the counterfactual
    {category: value}: each given category gets its value, every other category 0; None or {} sets all to 0.
    """
    if values_by_category is None:
        values_by_category = {}
    values = np.zeros(n_categories, dtype=np.float32)
    for category in values_by_category:
        if category not in indices:
            raise ValueError(
                f"Unknown category '{category}' for sparse continuous covariate '{category_column}': use a category "
                f"seen in training"
            )
        try:
            value = float(values_by_category[category])
        except (TypeError, ValueError):
            raise ValueError(
                f"Value for category '{category}' in '{category_column}' must be numeric, got "
                f"{values_by_category[category]}"
            )
        values[indices[category]] = value
    return values
