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

AnnData checks: an AnnData's own contents (an AnnData with cells, counts that are finite and non-negative, the same
genes in every training AnnData) and its fit with the settings of a Config (the layer, the covariate columns and their
values, labels, the stratify column, the memory mode, and the settings against the number of cells). Checks of setting
values alone are piano.core.config's.

Plain functions of AnnDatas, a Config and plain values. index labels an AnnData in messages: its position among the
training AnnDatas, or 'query'. Warnings point at the caller's line (piano._warnings.warn). An implementation's own
checks (exact scVI mode's) are passed in by the caller as extra_checks, callables check(adatas, config), so this module
never asks which implementation it checks for.
"""

import numbers

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from piano._warnings import warn
from piano.core.config import check_layer_fits_memory_mode
from piano.core.panels import validate_panel_source
from piano.core.scvi_mode import SCVI_TRAIN_FRACTION, scvi_split_sizes
from piano.utils.covariates import UNLABELED, get_unseen_values
from piano.utils.data import (
    _check_backed_view_keeps_cells, _read_stored_obs, backed_h5ad_path, count_batches, count_cells_per_epoch,
    is_indexed_source, validate_thinning_counts,
)
from piano.utils.preprocessing import _check_adata_has_layer, _get_counts_matrix


# ---------------------------------------------------------------------------
# Training AnnDatas, at creation
# ---------------------------------------------------------------------------
def check_training_adatas(adatas, config, extra_checks):
    """
    Raise if the training AnnDatas adatas cannot be trained on with config, and warn about values that are used but
    may not be meant. In this order: each AnnData's contents and memory mode (_check_adata), each AnnData's covariate
    columns, every categorical covariate has labels, the extra checks (callables check(adatas, config)), the missing
    categorical values warning, matching genes or panel labels, the stratify column, the unapplied HVG mask warning.
    """
    data = config.data
    for index, adata in enumerate(adatas):
        _check_adata(adata, index, data.memory_mode, data.layer, require_integer_counts=config.model.count_thinning is not None)
    for index, adata in enumerate(adatas):
        _validate_covariates(adata, adata.obs, index, config)
    _check_categorical_covariates_have_labels(adatas, config)
    for check in extra_checks:
        check(adatas, config)
    # After the checks, so a column that raises does not also warn
    for index, adata in enumerate(adatas):
        warn_missing_categorical_values(adata, index, config)
    if config.model.gene_availability is None:
        _check_same_training_genes(adatas)
    elif data.memory_mode == 'backed':
        _validate_stored_panel_labels(adatas, config.categorical_covariate_keys[0])
    # The training datasets read class labels from the stratify column even when samples_per_class is None, so a
    # missing column or missing labels are reported now, naming the AnnData, instead of as a bare KeyError or TypeError
    if data.stratify_column is not None:
        for index, adata in enumerate(adatas):
            _check_stratify_column(adata, index, data.stratify_column)
    _warn_unapplied_hvg_mask(adatas)


def check_one_adata(adatas, config):
    """Raise unless there is one training AnnData: exact scVI mode's extra check (scvi-tools trains on one)."""
    if len(adatas) != 1:
        raise ValueError("exact=True needs one AnnData, as scvi-tools trains on one (its categories in that AnnData's "
                         "order): concatenate the training AnnDatas first")


def check_exact_categorical_labels(adatas, config):
    """
    Raise if a categorical covariate (batch_key included) of an AnnData of adatas has missing values or the unlabeled
    value: exact scVI mode's extra check. PIANO encodes them as zeros, scvi-tools as a category of their own (or fails),
    so exact training cannot match. The unlabeled value is also refused as an unused category of a pandas Categorical,
    which would get a code of its own.
    """
    for adata in adatas:
        for column in config.categorical_covariate_keys:
            values = adata.obs[column]
            categories = values.cat.categories.astype(str) if isinstance(values.dtype, pd.CategoricalDtype) else []
            if values.isna().any() or (values.astype(str) == UNLABELED).any() or UNLABELED in categories:
                raise ValueError(
                    f"exact=True needs a label for every cell, but obs column '{column}' has missing values or the "
                    f"unlabeled value '{UNLABELED}' (as a value or a category), which scvi-tools treats differently: "
                    f"fill them with a category of their own, or rename a real category named '{UNLABELED}'"
                )


# ---------------------------------------------------------------------------
# An AnnData's contents and memory mode
# ---------------------------------------------------------------------------
def _check_adata(adata, index, memory_mode, layer, *, require_integer_counts=False):
    """
    Check one dataset for memory_mode, so unsupported inputs fail here rather than during training or inference.

    Pass open sources. Indexed readers keep view-local coordinates and read X in every memory mode.
    The following file and view restrictions apply only to AnnData.
    Backed mode keeps counts on disk, so it takes AnnDatas read with read_h5ad(path, backed='r'), whose obs and var
    are in memory, and views of them that keep every cell in order (e.g. adata[:, genes]); a view that drops,
    reorders or renames cells is refused, since cells are read by their position in the file. The other memory
    modes need the counts in memory, so backed AnnDatas are refused rather than silently loaded whole.

    An AnnData with zero cells is refused in every memory mode.

    In-memory counts (adata.X, or layer) are checked for NaN, infinite and negative values, after checking that the
    layer exists. Thinning also requires integers. Backed counts are checked as each batch is read for thinning.
    """
    validate_source(adata, index)
    _check_adata_has_cells(adata, index)
    check_adata_memory_mode(adata, index, memory_mode)
    if is_indexed_source(adata):
        if layer is not None:
            raise ValueError(f"adata {index} reads counts from X only, so pass layer=None instead of {layer!r}")
        return
    _check_adata_has_layer(adata, f'adata {index}', layer)
    if adata.isbacked:
        _check_backed_view_keeps_cells(adata, f'adata {index}')
    else:
        counts = _get_counts_matrix(adata, layer)
        _check_count_values(counts, index, layer)
        if require_integer_counts:
            validate_thinning_counts(counts)


def checked_adata_list(adata):
    """
    Return the count sources passed to a model as a list.

    A single source becomes a one-element list. A list or tuple is copied into a new list.

    :raises ValueError: if adata is an empty list or tuple.
    :raises TypeError: if an item has no supported count reader.
    """
    adatas = list(adata) if isinstance(adata, (list, tuple)) else [adata]
    if not adatas:
        raise ValueError("adata is empty: pass an AnnData or a non-empty list of AnnDatas")
    for index, one in enumerate(adatas):
        validate_source(one, index)
    return adatas


def validate_source(adata, index):
    """Check the metadata used to align an indexed count matrix without reading any rows."""
    if isinstance(adata, ad.AnnData):
        return
    if not is_indexed_source(adata):
        raise TypeError(
            f"adata {index} is a {type(adata).__name__}, but piano takes AnnData objects: read the file first, "
            "e.g. ad.read_h5ad(path), or ad.read_h5ad(path, backed='r') for memory_mode='backed'"
        )
    for axis, size in [('obs', 'n_obs'), ('var', 'n_vars')]:
        table = getattr(adata, axis, None)
        if not isinstance(table, pd.DataFrame) or len(table) != getattr(adata, size, None):
            raise ValueError(f"adata {index}.{axis} must be a DataFrame with {size} rows")
    if getattr(adata.X, 'shape', None) != (adata.n_obs, adata.n_vars):
        raise ValueError(f"adata {index}.X.shape must match (n_obs, n_vars)")
    if not adata.var.index.equals(getattr(adata, 'var_names', None)) or not adata.var.index.is_unique:
        raise ValueError(f"adata {index}.var_names must match the unique index of var")

def _check_adata_has_cells(adata, index):
    """
    Raise an error if adata has no cells. Without this check, a zero-cell training AnnData fails later with a message
    about batches (when it is the only one) or with a RuntimeError from torch's one_hot during training, and a
    zero-cell query fails with the same RuntimeError. Reads only n_obs, which backed AnnDatas also provide.
    """
    if adata.n_obs == 0:
        raise ValueError(
            f"adata {index} has no cells (n_obs is 0): remove it, or pass AnnDatas with at least one cell "
            "(e.g. check the filter or subset that produced it)"
        )


def check_adata_memory_mode(adata, index, memory_mode):
    """
    Raise an error if memory_mode cannot use adata: backed mode needs a backed AnnData, the other modes an in-memory
    one. Reads no counts, so it is cheap enough to check the training AnnDatas again for another memory mode.
    """
    if is_indexed_source(adata):
        return
    if memory_mode == 'backed' and not adata.isbacked:
        raise ValueError(
            f"adata {index} is in memory, but backed mode keeps counts on disk: read it with ad.read_h5ad(path, backed='r'), "
            "or use memory_mode 'GPU', 'SparseGPU', 'CPU' or 'SparseCPU'"
        )
    if memory_mode != 'backed' and adata.isbacked:
        raise ValueError(
            f"adata {index} keeps its counts on disk, which memory_mode='{memory_mode}' cannot use: "
            "use memory_mode='backed', or load it into memory first (e.g. adata.to_memory())"
        )


def _check_count_values(counts, index, layer):
    """
    Raise an error if counts (adata.X of adata index, or its layers[layer]) hold NaN, infinite or negative values,
    which the count likelihood cannot model.

    Without this check they fail at the first batch with an error from torch about the encoder's Normal distribution,
    or, where sparse memory modes store counts as uint16, are silently turned into other counts (NaN to 0, -1 to 65535).
    """
    values = counts.data if issparse(counts) else np.asarray(counts)  # Sparse matrices: only the stored values; zeros are valid
    if values.size == 0:
        return

    # NaN propagates through min and max, so two passes over the values find all three cases without copying them
    lowest, highest = values.min(), values.max()
    if np.isnan(lowest) or lowest < 0 or np.isinf(highest):
        n_nan, n_inf, n_negative = np.isnan(values).sum(), np.isinf(values).sum(), (values < 0).sum()
        source = 'X' if layer is None else f'layers[{layer!r}]'
        raise ValueError(
            f"adata {index}.{source} has {n_nan} NaN, {n_inf} infinite and {n_negative} negative values, but piano models counts, "
            f"which must be finite and non-negative: check that adata.{source} holds raw counts, not normalized, log-transformed or scaled data"
        )


def _validate_covariates(adata, obs, index, config):
    """Check the metadata that the dataset will encode, including column types on empty selections."""
    _check_categorical_covariates(obs, index, config)
    _check_continuous_covariates(obs, index, config.data.continuous_covariate_keys)
    if config.data.sparse_continuous_covariate_keys and is_indexed_source(adata):
        raise NotImplementedError("Indexed sources do not yet support sparse_continuous_covariate_keys")
    _check_sparse_continuous_covariates(obs, index, config.data.sparse_continuous_covariate_keys)

def _check_obs_has_column(obs, index, column, argument):
    """
    Raise an error if adata.obs has no column named column, which the argument names.

    Without this check a missing column fails later with a bare KeyError from pandas, naming neither the AnnData nor
    the argument.
    """
    if column not in obs.columns:
        raise ValueError(
            f"adata {index}.obs has no column '{column}', which {argument} names: add the column or remove it from {argument}"
        )


# ---------------------------------------------------------------------------
# Categorical covariates
# ---------------------------------------------------------------------------
def _check_categorical_covariates(obs, index, config):
    """
    Raise an error if a categorical covariate column of config is missing from adata.obs or mixes kinds of values, and
    warn about columns that mix int and float values or whose float values are not whole numbers.

    Without this check a missing column fails only later: training data in the encoding with a ValueError,
    query data with a bare KeyError from pandas. A column must hold one kind of value (number, str, bool, or one other
    Python type such as bytes); missing values (NaN, None, pd.NA, NaT) and the unlabeled value (compared by str(), as
    the encoding drops it) do not count as a kind, so [1, 2, 'Unknown'] is accepted.
    """
    for column in config.categorical_covariate_keys:
        _check_obs_has_column(obs, index, column, 'categorical_covariate_keys')
        values = obs[column]
        value_types = _get_categorical_covariate_value_types(values)
        _check_categorical_covariate_kinds(value_types, index, column)
        _warn_mixed_int_float_categorical_covariate(value_types, index, column)
        _warn_non_whole_float_categorical_covariate(values, index, column)


def _check_categorical_covariates_have_labels(adatas, config):
    """
    Raise an error if a categorical covariate column has no labeled values across all training AnnDatas: only missing
    values (NaN, None, pd.NA) or the unlabeled value (compared by str(), as the encoding drops it).

    Such a column has no categories to encode (missing values are encoded as unlabeled). Without this check, it
    would fail in the encoding with a ValueError from encode_categorical_covariates. Query data needs no
    such check: its labels are those of the training data.
    """
    for column in config.categorical_covariate_keys:
        # unique() of a pd.Categorical gives only the categories the cells use, so unused categories are no labels
        has_labels = any(
            str(value) != UNLABELED for adata in adatas for value in adata.obs[column].dropna().unique()
        )
        if not has_labels:
            raise ValueError(
                f"Categorical covariate '{column}' has no labeled values in any training adata, only missing values "
                f"or the unlabeled value '{UNLABELED}': label its cells, or remove it from categorical_covariate_keys"
            )


def warn_missing_categorical_values(adata, index, config):
    """
    Warn once per categorical covariate column of adata.obs that has missing values (NaN, None, pd.NA), with their
    number of cells.

    Missing values are encoded as the unlabeled value; cells holding the unlabeled value itself do not warn.
    """
    for column in config.categorical_covariate_keys:
        n_missing = int(adata.obs[column].isna().sum())
        if n_missing > 0:
            warn(
                f"adata {index}.obs['{column}'] has {n_missing} missing values, encoded as "
                f"'{UNLABELED}' (no label): fill them with '{UNLABELED}' to silence this"
            )


def _get_categorical_covariate_value_types(values):
    """
    The Python types of the values of a categorical covariate column, each with one example value, in order of first
    appearance. Missing values and values whose str() is the unlabeled value are left out. For a pd.Categorical,
    only the categories the cells use are looked at, since unused categories do not reach the encoding.

    Columns whose dtype (or categories' dtype) is not object hold one kind of value, and give no types.
    """
    if isinstance(values.dtype, pd.CategoricalDtype):
        codes = values.cat.codes.to_numpy()
        values = values.cat.categories[np.unique(codes[codes >= 0])]  # Codes of missing values are -1
    if values.dtype != object:
        return {}

    # The type of every cell, not of unique() values: unique() hides True and 1.0 behind an equal 1
    cells = values.dropna().to_numpy()
    type_codes, unique_types = pd.factorize(np.array([type(value) for value in cells], dtype=object))
    value_types = {}
    for code, value_type in enumerate(unique_types):
        # Only the distinct values of one type are converted with str(), to leave out the unlabeled value
        labeled = [value for value in pd.unique(cells[type_codes == code]) if str(value) != UNLABELED]
        if labeled:
            value_types[value_type] = labeled[0]
    return value_types


def _get_categorical_covariate_kind(value_type):
    """
    The kind of value a Python type holds in a categorical covariate: 'bool', 'number', 'str', or the type's name.

    bool is tested first, since Python's bool is also a number.
    """
    if issubclass(value_type, (bool, np.bool_)):
        return 'bool'
    if issubclass(value_type, numbers.Number):
        return 'number'
    if issubclass(value_type, str):  # np.str_ is a subclass of str
        return 'str'
    return value_type.__name__


def _check_categorical_covariate_kinds(value_types, index, column):
    """
    Raise an error if a categorical covariate column holds more than one kind of value (see
    _get_categorical_covariate_kind), given its value types from _get_categorical_covariate_value_types.

    Without this check such a column is used silently, but its categories depend on the types: values that look
    alike share a label (1 and '1' are both '1') and equal values merge into one category (True into 1).
    """
    examples = {}
    for value_type, example in value_types.items():
        examples.setdefault(_get_categorical_covariate_kind(value_type), example)
    if len(examples) > 1:
        found = ', '.join(f"{kind} (e.g. {example!r})" for kind, example in examples.items())
        raise ValueError(
            f"adata {index}.obs['{column}'] mixes value types in a categorical covariate: {found}. Values of different "
            "types can share a category when they look alike (1 and '1') or are equal (1 and True), so the column must "
            "hold one kind of value: relabel the values, or convert the column to one type, e.g. to str with "
            f"adata.obs['{column}'].map(str, na_action='ignore'), which keeps missing values missing, "
            "if values that look alike, such as 1 and '1', should be one category"
        )


def _warn_mixed_int_float_categorical_covariate(value_types, index, column):
    """
    Warn if a categorical covariate column holds both int and float values, given its value types from
    _get_categorical_covariate_value_types.

    Both are numbers, so the column is accepted, but equal values such as 1 and 1.0 share one category, labelled as
    the value seen first. Runs after _check_categorical_covariate_kinds, so a bool here is never mixed with numbers.
    """
    # One example of each, if any: ints (np.int64 included) are Integral, floats (np.float32 included) Real only
    int_examples = [example for value_type, example in value_types.items() if issubclass(value_type, numbers.Integral)]
    float_examples = [
        example for value_type, example in value_types.items()
        if issubclass(value_type, numbers.Real) and not issubclass(value_type, numbers.Integral)
    ]
    if int_examples and float_examples:
        warn(
            f"adata {index}.obs['{column}'] is a categorical covariate that mixes int and float values (e.g. "
            f"{int_examples[0]!r} and {float_examples[0]!r}): equal values such as 1 and 1.0 share one category, "
            "labelled as the value seen first; convert the column to one type (e.g. all int, or all str) to make the "
            "labels explicit"
        )


def _warn_non_whole_float_categorical_covariate(values, index, column):
    """
    Warn if a float categorical covariate column (or a categorical with float categories) holds values that are not
    whole numbers.

    Such a column usually measures a quantity, but each distinct value is still used as its own category. Whole-number
    floats (e.g. 1.0, 2.0) are often integer labels stored as floats and give no warning, nor do missing values.
    """
    dtype = values.cat.categories.dtype if isinstance(values.dtype, pd.CategoricalDtype) else values.dtype
    if not pd.api.types.is_float_dtype(dtype):
        return
    distinct = np.unique(values.dropna().to_numpy(dtype=np.float64))
    if (distinct != np.floor(distinct)).any():
        warn(
            f"adata {index}.obs['{column}'] is used as a categorical covariate but holds {len(distinct)} distinct float "
            "values that are not all whole numbers, each used as its own category: if it measures a quantity, pass it "
            "in continuous_covariate_keys instead"
        )


# ---------------------------------------------------------------------------
# Continuous and sparse continuous covariates
# ---------------------------------------------------------------------------
def _check_continuous_covariates(obs, index, continuous_covariate_keys):
    """
    Raise an error if a continuous covariate column of adata.obs cannot be used by the model.

    Sparse continuous covariates are a separate covariate type and are not checked here.
    """
    for column in continuous_covariate_keys:
        _check_obs_has_column(obs, index, column, 'continuous_covariate_keys')
        values = obs[column]
        _check_continuous_covariate_dtype(values, index, column)
        _check_continuous_covariate_values(values, index, column)


def _check_continuous_covariate_dtype(values, index, column, categorical_alternative=True):
    """
    Raise an error if a continuous covariate column does not hold real numbers: float or int, nullable included.

    Bool and categorical columns hold categories, not measured numbers, and object and string columns fail in torch
    when the dataset is built, even when their values look like numbers.

    By default the error suggests using the column as a categorical covariate instead. Pass
    categorical_alternative=False for a column that cannot become one, such as the value column of a sparse
    continuous covariate, so the error only suggests converting it to numbers.
    """
    dtype = values.dtype
    is_bool = pd.api.types.is_bool_dtype(dtype)
    if pd.api.types.is_numeric_dtype(dtype) and not is_bool and not pd.api.types.is_complex_dtype(dtype):
        return
    if not categorical_alternative:
        fix = "convert the column to numbers (e.g. with pd.to_numeric, or .astype(float) for bool)"
    elif is_bool:
        fix = "use it as a categorical covariate (categorical_covariate_keys)"
    else:
        fix = "convert the column (e.g. with pd.to_numeric) or use it as a categorical covariate (categorical_covariate_keys)"
    raise ValueError(f"adata {index}.obs['{column}'] has dtype {dtype}, but continuous covariates must be numbers (float or int): {fix}")


def _check_continuous_covariate_values(values, index, column):
    """
    Raise an error if a continuous covariate column holds NaN or infinite values, which the model cannot use.

    Without this check one NaN makes every loss NaN from the first epoch, and training fails with an error from torch
    about the encoder's Normal distribution, or with no best model to save.
    """
    # Covariates are used as float32, so values beyond its range count as infinite too (reported below rather than as
    # numpy's overflow warning); missing values (pd.NA) count as NaN
    with np.errstate(over='ignore'):
        float_values = values.to_numpy(dtype=np.float32, na_value=np.nan)
    n_nan, n_inf = np.isnan(float_values).sum(), np.isinf(float_values).sum()
    if n_nan > 0 or n_inf > 0:
        raise ValueError(
            f"adata {index}.obs['{column}'] has {n_nan} NaN and {n_inf} infinite values, but continuous covariates "
            "must be finite: fill or remove the cells with missing values, or drop the column from the covariate keys"
        )


def _check_sparse_continuous_covariates(obs, index, sparse_continuous_covariate_keys):
    """
    Raise an error if a sparse continuous covariate pair (category column, value column) of adata.obs cannot be used
    by the model.

    Both the category and the value column must exist, and the value column must hold real numbers (float or int,
    nullable included) that are finite in every cell, whatever its category. The category column may hold any labels:
    its values (NaN or unseen categories) are not checked here; they are handled separately.
    """
    for category_column, value_column in sparse_continuous_covariate_keys:
        _check_obs_has_column(obs, index, category_column, 'sparse_continuous_covariate_keys')
        _check_obs_has_column(obs, index, value_column, 'sparse_continuous_covariate_keys')
        # The values are used as float32 like continuous covariates, so they share the dtype and the NaN and infinity
        # checks, dtype first as for continuous covariates. The value column cannot become a categorical covariate, so
        # the dtype error does not suggest it
        values = obs[value_column]
        _check_continuous_covariate_dtype(values, index, value_column, categorical_alternative=False)
        _check_continuous_covariate_values(values, index, value_column)


# ---------------------------------------------------------------------------
# Genes
# ---------------------------------------------------------------------------
def _validate_stored_panel_labels(adatas, key):
    """Require the labels used to fit panel masks to match the labels read at training time."""
    for index, adata in enumerate(adatas):
        if is_indexed_source(adata):
            continue
        stored = query_obs(adata, 'backed')
        if key not in stored or not stored[key].equals(adata.obs[key]):
            raise ValueError(f"adata {index} panel labels in obs[{key!r}] differ from the backed file. "
                             "Write the updated labels to the file before training.")

def _check_same_training_genes(adatas):
    """
    Raise a ValueError if the training AnnDatas do not all have the same genes in the same order, which training on
    all their genes needs: no gene would be left out silently, and every AnnData is read in the same gene order.
    """
    for index, adata in enumerate(adatas[1:], start=1):
        if not adata.var_names.equals(adatas[0].var_names):
            raise ValueError(
                f"adata {index} has other genes than adata 0, or the same genes in another order, but piano trains "
                "on all genes of the training AnnDatas: subset every AnnData to the same genes in the same "
                "order, e.g. adata = adata[:, genes].copy() (for a backed AnnData, the view adata[:, genes])"
            )


def _warn_unapplied_hvg_mask(adatas):
    """
    Warn once if a training AnnData marks some genes as not highly variable (a boolean var['highly_variable'] column
    with at least one False): piano trains on all its genes, not only those marked. A column of another dtype
    (e.g. strings) is not read as a mask and gives no warning.
    """
    masked = [index for index, adata in enumerate(adatas) if _has_unapplied_hvg_mask(adata)]
    if not masked:
        return
    which = f'AnnData {masked[0]} has' if len(masked) == 1 else f'AnnDatas {masked} have'
    n_genes = len(set().union(*(adata.var_names for adata in adatas)))
    warn(
        f"Training {which} a boolean var['highly_variable'] column with False values, but piano trains on all "
        f"{n_genes} genes of the AnnDatas it is given: to train on the highly variable genes only, subset "
        "first, e.g. adata = adata[:, adata.var['highly_variable']].copy() (for a backed AnnData, the view "
        "adata[:, adata.var['highly_variable']])"
    )


def _has_unapplied_hvg_mask(adata):
    """Return True if adata.var has a boolean 'highly_variable' column with some False values."""
    if 'highly_variable' not in adata.var:
        return False
    mask = adata.var['highly_variable']
    return pd.api.types.is_bool_dtype(mask) and not mask.all()


def _check_query_has_model_genes(adata, var_names):
    """Raise a ValueError if query AnnData adata is missing some of the model's genes (var_names)."""
    missing = var_names.difference(adata.var_names)
    if len(missing) > 0:
        raise ValueError(
            f"adata query is missing {len(missing)} of the {len(var_names)} selected genes, e.g. "
            f"{list(missing[:5])}: a query must have all of the model's genes (model.var_names)"
        )


def check_same_genes_as_model(adata, var_names, index):
    """
    Raise a ValueError unless adata (the index-th given to a loaded model) has the model's genes var_names in the same
    order, naming the difference.
    """
    if adata.var_names.equals(var_names):
        return
    missing = var_names[~var_names.isin(adata.var_names)]
    extra = adata.var_names[~adata.var_names.isin(var_names)]
    if len(missing) > 0:
        raise ValueError(f"adata {index} lacks {len(missing)} of the model's {len(var_names)} genes, e.g. "
                         f"{list(missing[:5])}: load needs the genes the model was trained on, in the same order")
    if len(extra) > 0:
        raise ValueError(f"adata {index} has {len(extra)} genes the model was not trained on, e.g. "
                         f"{list(extra[:5])}: subset it to the model's genes, in the model's order, first")
    raise ValueError(f"adata {index} has the model's genes in another order (or some twice): reorder them to the "
                     "model's order first")


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------
def _check_stratify_column(adata, index, column):
    """Raise an error if the stratify column of adata.obs cannot give every cell a class label."""
    _check_obs_has_column(adata.obs, index, column, 'stratify_column')
    # Missing labels can break sorting or silently receive their own sampling quota.
    n_nan = int(adata.obs[column].isna().sum())
    if n_nan > 0:
        raise ValueError(
            f"adata {index}.obs['{column}'] has {n_nan} NaN values, but stratified sampling needs a class for every cell: "
            "fill them (e.g. with an 'unknown' class) or drop those cells"
        )


def class_sizes(adatas, stratify_column):
    """
    The number of cells of each class of stratify_column, {label: number of cells}, labels sorted. Classes are matched
    by name across the AnnDatas, as in the concatenated training dataset.
    """
    labels = np.concatenate([adata.obs[stratify_column].to_numpy() for adata in adatas])
    names, counts = np.unique(labels, return_counts=True)
    return dict(zip(names.tolist(), counts.tolist()))


# ---------------------------------------------------------------------------
# The training settings against the number of training cells
# ---------------------------------------------------------------------------
def check_settings_fit_cells(config, n_cells, sizes):
    """
    Raise if the training settings of config do not fit n_cells training cells: an epoch without minibatches, a
    training minibatch of 1 cell, or, in scVI mode, no validation cells for early_stopping and checkpoint_epochs to
    score. sizes, the class sizes ({label: number of cells}, from class_sizes), is read only with stratified sampling
    (samples_per_class), so it may be None otherwise.
    """
    if config.training.batch_size == 1:
        raise ValueError("batch_size=1 gives only single-cell batches, which batch normalization cannot train on. "
                         "Set batch_size to at least 2.")

    data, training = config.data, config.training
    if config.model.mode == 'scvi':
        n_train, n_validation = scvi_split_sizes(n_cells, training.train_size, training.batch_size, data.drop_last)
        _check_epoch_has_batches(config, n_train)
        _check_last_training_batch(config, n_cells, n_train)
        _check_validation_cells(config, n_cells, n_validation)
    else:
        class_counts = None if sizes is None else sizes.values()
        n_cells_per_epoch = count_cells_per_epoch(n_cells, class_counts, data.samples_per_class)
        _check_epoch_has_batches(config, n_cells_per_epoch)
        _check_last_piano_batch(config, n_cells_per_epoch)


def _check_epoch_has_batches(config, n_cells_per_epoch):
    """Raise if the sampler would yield no batches, leaving the annealing schedule to divide by zero."""
    data, batch_size = config.data, config.training.batch_size
    # In scVI mode, a larger training fraction also gives more cells
    fixes = ('lower batch_size, raise train_size or set drop_last=False' if config.model.mode == 'scvi'
             else 'lower batch_size or set drop_last=False')
    if count_batches(n_cells_per_epoch, batch_size, data.drop_last) == 0:
        raise ValueError(
            f"Training would have no batches: an epoch draws {n_cells_per_epoch} cells, fewer than batch_size={batch_size} "
            f"with drop_last={data.drop_last}: {fixes} (or raise samples_per_class with stratified sampling)"
        )


def _check_last_piano_batch(config, n_cells_per_epoch):
    """Raise if PIANO would keep a final batch of one cell, which batch normalization cannot train on."""
    data, batch_size = config.data, config.training.batch_size
    if not data.drop_last and n_cells_per_epoch % batch_size == 1:
        raise ValueError(
            f"An epoch draws {n_cells_per_epoch} cells, whose last minibatch of batch_size={batch_size} holds 1 cell, "
            "which batch normalization cannot train on: change batch_size, or leave drop_last at None or True"
        )


def _check_last_training_batch(config, n_cells, n_train):
    """
    Raise if, without drop_last, the last training minibatch of scVI's split holds 1 cell, which batch normalization
    cannot train on (scvi-tools fails in its first training step there). Only an explicit train_size can leave one:
    the default split moves such a minibatch to the validation cells.
    """
    train_size, batch_size, drop_last = config.training.train_size, config.training.batch_size, config.data.drop_last
    if not drop_last and n_train % batch_size == 1:
        raise ValueError(
            f"{_describe_train_size(train_size)} of {n_cells} cells gives {n_train} training "
            f"cells, whose last minibatch of batch_size={batch_size} holds 1 cell, which batch normalization "
            "cannot train on: change train_size or batch_size (or set drop_last=True)"
        )


def _check_validation_cells(config, n_cells, n_validation):
    """Raise if early stopping or checkpoint_epochs in scVI mode would have no validation cells to score."""
    training = config.training
    split = f"scVI's split of {n_cells} cells with {_describe_train_size(training.train_size)}"
    if training.early_stopping and n_validation == 0:
        raise ValueError(
            f"early_stopping in scVI mode scores the validation cells, but {split} leaves none: set "
            "early_stopping=False, lower train_size or train on more cells"
        )
    if config.output.checkpoint_epochs is not None and n_validation == 0:
        raise ValueError(
            f"checkpoint_epochs in scVI mode scores the validation cells every epoch to find the best epoch "
            f"(model_best.pt), but {split} leaves none: set checkpoint_epochs=None, lower train_size or train on "
            "more cells"
        )


def _describe_train_size(train_size):
    """train_size as error messages show it: 'train_size=0.8', or 'train_size=None (90%)' for the default split."""
    if train_size is None:
        return f"train_size=None ({SCVI_TRAIN_FRACTION:.0%})"
    return f"train_size={train_size}"


# ---------------------------------------------------------------------------
# Query AnnDatas, and AnnDatas given to a loaded model
# ---------------------------------------------------------------------------
def _validate_latent_query(adata, var_names, memory_mode, layer):
    """Check the count source and unambiguous gene names without reading decoder covariates."""
    check_layer_fits_memory_mode(layer, memory_mode)
    _check_adata(adata, 'query', memory_mode, layer)
    if not var_names.is_unique or not adata.var_names.is_unique or not all(isinstance(g, str) for g in adata.var_names):
        raise ValueError('PIANO latent queries require unique string gene names in both the query and the model')

def latent_query_gene_mask(adata, var_names, memory_mode, layer):
    """Return the query's gene presence mask in model order. Warn once before reading minibatches."""
    _validate_latent_query(adata, var_names, memory_mode, layer)
    # Never infer a panel from batch labels. A query can combine genes from different training panels.
    gene_presence_mask = var_names.isin(adata.var_names)
    shared = int(gene_presence_mask.sum())
    if not shared:
        raise ValueError('The query and model have no genes in common. Check the gene names in adata.var_names.')
    missing = len(var_names) - shared
    extra = len(adata.var_names) - shared
    if missing or extra:
        warn(f"Model gene coverage in the query is {shared} of {len(var_names)}. "
             f"PIANO will fill {missing} with zeros and ignore {extra} from the query.")
    return gene_presence_mask

def check_query_adata(adata, config, var_names, memory_mode, rows=None, *, require_integer_counts=False):
    """
    Check a query adata for a model trained on the genes var_names with the same checks as training data, for
    memory_mode (already resolved), before any dataset is built or any state changes. Warns as the training checks do
    about a categorical covariate's values, naming the query. Return the checked observation table.
    """
    layer = config.data.layer
    # First: a backed query cannot read the layer, whatever adata is
    check_layer_fits_memory_mode(layer, memory_mode)
    _check_adata(adata, 'query', memory_mode, layer, require_integer_counts=require_integer_counts)
    if config.model.gene_availability is None:
        _check_query_has_model_genes(adata, var_names)
    # Backed datasets reopen the file. Validate the same values even after edits to adata.obs.
    reads_covariates = config.categorical_covariate_keys or config.data.continuous_covariate_keys
    obs = query_obs(adata, memory_mode) if reads_covariates else adata.obs
    if rows is not None:
        obs = obs.iloc[rows]
    _validate_covariates(adata, obs, 'query', config)
    if config.model.gene_availability is not None:
        validate_panel_source(adata, config, obs=obs)
    return obs


def query_obs(adata, memory_mode):
    """
    The obs a query dataset for adata will encode, without building the dataset: in backed mode the obs stored in
    adata's file (BackedAnnDataset reopens the file, so in-memory changes to adata.obs are not used), else adata.obs.
    """
    if memory_mode != 'backed' or is_indexed_source(adata):
        return adata.obs
    return _read_stored_obs(backed_h5ad_path(adata))


def check_adatas_for_trained_model(adatas, config, var_names):
    """
    Raise a ValueError unless adatas can be the training AnnDatas of a loaded model with settings config and genes
    var_names (for the model classes' load()): the memory mode the model was saved in, then the query checks (counts,
    layer, the model's genes, covariate columns). The encodings stay the saved ones, so the creation checks that build
    them (every categorical covariate has labels) are not run; check_training_labels checks the labels before training.
    """
    memory_mode = config.data.memory_mode
    for index, adata in enumerate(adatas):
        if isinstance(adata, ad.AnnData):
            _check_adata_memory_mode_for_trained_model(adata, index, memory_mode)
        check_query_adata(adata, config, var_names, memory_mode, require_integer_counts=config.model.count_thinning is not None)


def _check_adata_memory_mode_for_trained_model(adata, index, memory_mode):
    """
    Raise a ValueError if the memory mode a model was saved in cannot use adata, with the fix for loading: backed mode
    needs a backed AnnData, the other modes an in-memory one.
    """
    if memory_mode == 'backed' and not adata.isbacked:
        raise ValueError(f"adata {index} is in memory, but the model was saved in memory_mode='backed', which "
                         "reads the counts from the file: read it with ad.read_h5ad(path, backed='r')")
    if memory_mode != 'backed' and adata.isbacked:
        raise ValueError(f"adata {index} keeps its counts on disk, but the model was saved in "
                         f"memory_mode='{memory_mode}': load it into memory first (adata.to_memory())")


def check_training_labels(adatas, config, encodings, extra_checks):
    """
    Raise a ValueError if a categorical covariate column of the training AnnDatas holds labels the model was not
    trained on (encodings.categorical; possible after the model classes' load() sets new training AnnDatas: the saved
    encoding would train them as unlabeled), or if an extra check (callables check(adatas, config), e.g. exact scVI
    mode's labels) refuses one. Cheap, so the model classes run it before every train().
    """
    for index, adata in enumerate(adatas):
        for column, n_cells in unseen_categorical_values(adata.obs, config, encodings).items():
            raise ValueError(f"adata {index}.obs['{column}'] has labels the model was not trained on (cells per "
                             f"label: {n_cells}). The model keeps the categories it was trained on, so training "
                             "cannot learn new ones: train a new model on all cells, or leave those cells out")
        # One AnnData at a time, so an AnnData's own problem is reported before a later AnnData's
        for check in extra_checks:
            check([adata], config)


# ---------------------------------------------------------------------------
# Values not seen in training
# ---------------------------------------------------------------------------
def categorical_argument(config, column):
    """The argument a categorical covariate column comes from: batch_key in scVI mode for the batch."""
    is_batch = config.model.mode == 'scvi' and column == config.data.batch_key
    return 'batch_key' if is_batch else 'categorical_covariate_keys'


def unseen_categorical_values(obs, config, encodings):
    """
    Return {column: {unseen value: number of cells}} for the categorical covariate columns of obs (in scVI mode also
    batch_key) holding values not seen in training (encodings.categorical), which the dataset encodes as the unlabeled
    value (zeros in every column of the covariate). Missing values are not counted: they are unlabeled anyway, and
    warn_missing_categorical_values reports them.

    obs is what the query dataset will encode (from query_obs, after check_query_adata): in backed mode the obs
    stored in the file, not the in-memory adata.obs.

    :raises ValueError: If obs has no such column, which the query checks miss only when a backed query's column was
        added in memory but not written to its file.
    """
    unseen = {}
    for column in config.categorical_covariate_keys:
        if column not in obs.columns:
            raise ValueError(
                f"The query's file has no column '{column}' in obs (which {categorical_argument(config, column)} "
                f"names): backed mode reads obs from the file, so write the column to the file first"
            )
        values = obs[column]
        # Each distinct value is matched by its str(), as the encoding's labels are (categorical_labels); the
        # unlabeled value itself is a training label
        unseen_uniques = [value for value in values.dropna().unique() if str(value) not in encodings.categorical[column]]
        if unseen_uniques:
            n_cells = values.value_counts()
            unseen[column] = {value: int(n_cells[value]) for value in unseen_uniques}
    return unseen


def unseen_sparse_categories(obs, config, encodings):
    """
    Return {category column: {unseen value: number of cells}} for the sparse continuous covariate category columns
    of adata.obs that have values not seen in training (encodings.sparse), which the SparseCPU dataset encodes as
    zeros (untreated).

    :raises ValueError: If adata.obs has no category column of sparse_continuous_covariate_keys.
    """
    unseen = {}
    for (category_column, _) in config.data.sparse_continuous_covariate_keys:
        # This runs before the query dataset is built, so it raises the query checks' missing-column error itself
        _check_obs_has_column(obs, 'query', category_column, 'sparse_continuous_covariate_keys')
        _, encoding_dict = encodings.sparse[category_column]
        unseen_values = get_unseen_values(obs[category_column], list(encoding_dict))
        if unseen_values:
            unseen[category_column] = unseen_values
    return unseen


def format_unseen_values(column, unseen_values, argument='sparse_continuous_covariate_keys'):
    """
    Describe the unseen values of one column with their numbers of cells, values sorted by str(); argument names the
    argument the column comes from.
    """
    descriptions = []
    for value, n_cells in sorted(unseen_values.items(), key=lambda item: str(item[0])):
        if pd.isna(value):
            value_text = 'NaN (missing)'
        else:
            # Numpy scalars are shown as Python values, e.g. 3 rather than np.int64(3)
            value_text = repr(value.item() if isinstance(value, np.generic) else value)
        descriptions.append(f"{value_text}: {n_cells} cells")
    return f"column '{column}' of {argument} has values not seen in training ({', '.join(descriptions)})"


def warn_unseen_sparse_categories(unseen, consequence):
    """Warn once per column of unseen (from unseen_sparse_categories); consequence says what this means for the caller."""
    for column, unseen_values in unseen.items():
        warn(f"adata.obs {format_unseen_values(column, unseen_values)}: {consequence}")


def warn_unseen_categorical_values(unseen, config, consequence):
    """Warn once per column of unseen (from unseen_categorical_values); consequence says what this means."""
    for column, unseen_values in unseen.items():
        warn(
            f"adata.obs {format_unseen_values(column, unseen_values, categorical_argument(config, column))}: "
            f"{consequence}"
        )
