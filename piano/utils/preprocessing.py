from __future__ import annotations

import contextlib
import numbers
from collections.abc import MutableMapping
from functools import singledispatch
from typing import TYPE_CHECKING, List, Literal, Sequence

import anndata as ad
import numba
import numpy as np
import pandas as pd
from fast_array_utils import stats
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, csc_matrix, csr_array, csc_array
from skmisc.loess import loess

from piano._warnings import warn
from piano.utils.data import _check_backed_view_keeps_cells, is_indexed_source

if TYPE_CHECKING:
    from piano.data import DataSource

# From ScanPy: https://github.com/scverse/scanpy/blob/main/src/scanpy/_compat.py#L47
CSRBase = csr_matrix | csr_array
CSCBase = csc_matrix | csc_array
CSBase = CSRBase | CSCBase

# skmisc's loess crashes the process (segmentation fault) instead of raising when given fewer points than this
MIN_LOESS_GENES = 4

# Gene-set warnings and errors name this many example genes, enough to spot a naming mismatch without a long message
N_EXAMPLE_GENES = 5

# The flavors of scanpy.pp.highly_variable_genes piano computes (on raw counts), and those for log-normalized data it does not
COUNT_FLAVORS = ('seurat_v3', 'seurat_v3_paper')
LOG_NORMALIZED_FLAVORS = ('seurat', 'cell_ranger')

# piano's default number of highly variable genes, used when n_top_genes is None and no gene set is given
DEFAULT_N_TOP_GENES = 4096


@singledispatch
def clip_square_sum(
    data_batch: np.ndarray, clip_val: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Clip data_batch by clip_val.

    Parameters
    ----------
    data_batch
        The data to be clipped
    clip_val
        Clip by these values (must be broadcastable to the input data)

    Returns
    -------
        The clipeed data
    """
    batch_counts = data_batch.astype(np.float64).copy()
    clip_val_broad = np.broadcast_to(clip_val, batch_counts.shape)
    np.putmask(
        batch_counts,
        batch_counts > clip_val_broad,
        clip_val_broad,
    )

    squared_batch_counts_sum = np.square(batch_counts).sum(axis=0)
    batch_counts_sum = batch_counts.sum(axis=0)
    return squared_batch_counts_sum, batch_counts_sum


@clip_square_sum.register(CSBase)
def _(data_batch: CSBase, clip_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    batch_counts = data_batch if isinstance(data_batch, CSRBase) else data_batch.tocsr()

    return _sum_and_sum_squares_clipped(
        batch_counts.indices,
        batch_counts.data,
        n_cols=batch_counts.shape[1],
        clip_val=clip_val,
        nnz=batch_counts.nnz,
    )

# parallel=False needed for accuracy
@numba.njit(cache=True, parallel=False)
def _sum_and_sum_squares_clipped(
    indices: NDArray[np.integer],
    data: NDArray[np.floating],
    *,
    n_cols: int,
    clip_val: NDArray[np.float64],
    nnz: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    squared_batch_counts_sum = np.zeros(n_cols, dtype=np.float64)
    batch_counts_sum = np.zeros(n_cols, dtype=np.float64)
    for i in numba.prange(nnz):
        idx = indices[i]
        element = min(np.float64(data[i]), clip_val[idx])
        squared_batch_counts_sum[idx] += element**2
        batch_counts_sum[idx] += element

    return squared_batch_counts_sum, batch_counts_sum


def _check_same_var_names(adata_list: List[ad.AnnData]) -> None:
    """Raise if the AnnDatas do not have the same genes in the same order, since their statistics are combined by position."""
    for index, adata in enumerate(adata_list[1:], start=1):
        if not adata.var_names.equals(adata_list[0].var_names):
            raise ValueError(
                f"adata {index} has different var_names (or a different gene order) than adata 0. "
                f"Highly variable genes combine gene statistics across AnnDatas by position, so all must have the same genes "
                f"in the same order: subset each to the same list of genes, e.g. adata = adata[:, genes].copy()"
            )


def _check_batch_labels_present(adata_list: List[ad.AnnData], batch_key: str) -> None:
    """Raise if a cell has no batch label (NaN or None), since cells are grouped by sorted batch labels."""
    for index, adata in enumerate(adata_list):
        n_missing = adata.obs[batch_key].isna().sum()
        if n_missing > 0:
            raise ValueError(
                f"adata {index}.obs['{batch_key}'] has {n_missing} missing (NaN) batch labels: "
                f"fill them with a batch label or remove those cells before selecting highly variable genes"
            )


def _check_batches_have_two_cells(adata_list: List[ad.AnnData], batch_key: str) -> None:
    """Raise if a batch has fewer than two cells, since its sample variance is undefined."""
    labels = np.concatenate([adata.obs[batch_key].to_numpy() for adata in adata_list])
    n_cells = pd.Series(labels).value_counts()
    too_small = n_cells[n_cells < 2]
    if len(too_small) > 0:
        raise ValueError(
            f"Batch {too_small.index[0]!r} of batch_key '{batch_key}' has only {too_small.iloc[0]} cell, but highly variable "
            f"genes need at least 2 cells per batch: remove that batch's cells or merge it into another batch"
        )


def _check_genes_in_var_names(genes: pd.Index, var_names: pd.Index) -> None:
    """Raise if some of the genes given to rank are not in var_names, since they have no counts to rank."""
    unknown = genes[~genes.isin(var_names)]
    if len(unknown) > 0:
        raise ValueError(
            f"{len(unknown)} of the {len(genes)} genes given in genes are not in the data's var_names, e.g. "
            f"{list(unknown[:N_EXAMPLE_GENES])}: give only genes of adata.var_names, e.g. with "
            "piano.utils.read_gene_set_genes"
        )


def _check_enough_variable_genes(non_zero: np.ndarray, cells: str) -> None:
    """Raise if too few genes vary across cells (described by cells) to fit the LOESS mean-variance trend."""
    n_variable = np.count_nonzero(non_zero)
    if n_variable < MIN_LOESS_GENES:
        raise ValueError(
            f"Only {n_variable} genes have nonzero variance in {cells}, but fitting the mean-variance trend for highly "
            f"variable genes needs at least {MIN_LOESS_GENES}: remove or merge that batch, or select genes another way"
        )


def _canonicalize_adata_list(adata) -> list[DataSource]:
    """Normalize a single source or a nonempty sequence without accessing AnnData counts."""
    sources = list(adata) if isinstance(adata, (list, tuple)) else [adata]
    if sources and all(isinstance(source, ad.AnnData) or is_indexed_source(source) for source in sources):
        return sources
    raise ValueError(
        f"adata must be an AnnData or a non-empty list or tuple of AnnDatas (indexed sources such as AnnTile also work), not {type(adata).__name__}: "
        f"pass e.g. adata or [adata_1, adata_2]"
    )


def _canonicalize_flavor(flavor: str) -> str:
    """Return flavor in lower case, raising for flavors piano does not compute."""
    canonical = flavor.lower() if isinstance(flavor, str) else flavor
    if canonical in LOG_NORMALIZED_FLAVORS:
        raise NotImplementedError(
            f"flavor={flavor!r} selects genes from log-normalized data, which piano does not compute: use "
            f"scanpy.pp.highly_variable_genes for it, or flavor 'seurat_v3' or 'seurat_v3_paper' on raw counts"
        )
    if canonical not in COUNT_FLAVORS:
        raise ValueError(f"flavor must be 'seurat_v3' or 'seurat_v3_paper' (in any case), not {flavor!r}")
    return canonical


def _check_n_top_genes(n_top_genes: int) -> None:
    """Raise unless n_top_genes is a positive integer (numpy integers included; booleans and floats, even integer-valued
    ones, excluded, as a count of genes is an integer)."""
    is_bool = isinstance(n_top_genes, (bool, np.bool_))
    if is_bool or not isinstance(n_top_genes, numbers.Integral) or n_top_genes <= 0:
        raise ValueError(
            f"n_top_genes must be a positive integer, not {n_top_genes!r}: give the number of highly variable genes to "
            f"select, e.g. 2000"
        )


def _check_layer_present(adata_list: List[ad.AnnData], layer: str | None) -> None:
    """Raise if an AnnData has no layer named layer (None means X, which every AnnData has)."""
    for index, adata in enumerate(adata_list):
        _check_adata_has_layer(adata, f'adata {index}', layer)


def _check_adata_has_layer(adata: ad.AnnData, label: str, layer: str | None) -> None:
    """Raise if adata, named label in the message (e.g. 'adata 0'), has no layer named layer (None means X)."""
    if layer is not None and layer not in adata.layers:
        raise ValueError(
            f"{label} has no layer {layer!r} (its layers: {list(adata.layers.keys())}): give the layer that holds the "
            f"raw counts, or layer=None to use X"
        )


def _get_counts_matrix(adata: ad.AnnData, layer: str | None):
    """Return adata's count matrix, not copied: adata.X, or adata.layers[layer]."""
    return adata.X if layer is None else adata.layers[layer]


def _check_batch_key_present(adata_list: List[ad.AnnData], batch_key: str) -> None:
    """Raise if an AnnData's obs has no batch_key column."""
    for index, adata in enumerate(adata_list):
        if batch_key not in adata.obs:
            raise ValueError(
                f"adata {index}.obs has no column {batch_key!r}: give a column of obs that every AnnData has, or "
                f"batch_key=None to select genes across all cells"
            )


def _has_non_integer_counts(counts) -> bool:
    """Whether a count matrix (dense or sparse) holds a value that is not a whole number."""
    values = counts.data if isinstance(counts, CSBase) else np.asarray(counts)
    if np.issubdtype(values.dtype, np.integer):
        return False  # Integer storage (e.g. uint16 counts) needs no check, and the check below copies the values twice
    # As in scanpy, an in-memory float matrix is checked whole, so the temporaries are its size (backed X: chunk size)
    return bool(np.any(values % 1 != 0))


class _NonIntegerCountCheck:
    """Notes whether any of the count chunks passing through watch() holds non-integer values.

    The chunks are checked as they are read for the means and variances, so backed counts are not read again.
    """
    def __init__(self):
        self.found = False

    def watch(self, chunks):
        for chunk in chunks:
            # Once a non-integer is found, the remaining chunks need no check
            self.found = self.found or _has_non_integer_counts(chunk)
            yield chunk


def _add_genes_outside_gene_set(df: pd.DataFrame, cols: np.ndarray, var_names: pd.Index) -> pd.DataFrame:
    """The results df of a gene set (genes=, at positions cols), extended to every gene of var_names for the AnnDatas'
    var: the genes outside the gene set are not highly variable, are highly variable in 0 batches, and get NaN
    statistics."""
    # By position rather than by label, so duplicate gene names work as without genes; each column keeps its dtype
    fills = {"highly_variable": False, "highly_variable_nbatches": 0}
    expanded = pd.DataFrame(index=var_names)
    for column in df.columns.drop("gene_name"):
        values = np.full(len(var_names), fills.get(column, np.nan), dtype=df[column].dtype)
        values[cols] = df[column].to_numpy()
        expanded[column] = values
    return expanded


def _hvg_sort_order(flavor: str) -> tuple[list[str], list[bool]]:
    """The columns, and whether each is sorted ascending, that order genes from most to least highly variable for flavor
    (the order in which the n_top_genes highly variable genes are picked)."""
    if flavor == 'seurat_v3':
        # Median rank across batches first; ties go to genes highly variable in more batches
        return ["highly_variable_rank", "highly_variable_nbatches"], [True, False]
    # seurat_v3_paper (Seurat's SelectIntegrationFeatures): genes highly variable in more batches first, then median rank
    return ["highly_variable_nbatches", "highly_variable_rank"], [False, True]


def highly_variable_genes(
    adata: DataSource | list[DataSource] | tuple[DataSource, ...],
    *,
    layer: str | None = None,
    n_top_genes: int = 2000,
    span: float = 0.3,
    flavor: Literal['seurat_v3', 'seurat_v3_paper'] = 'seurat_v3',
    subset: bool = False,
    inplace: bool = True,
    batch_key: str | None = None,
    check_values: bool = True,
    genes: Sequence[str] | None = None,
    chunk_size: int = 10_000,
) -> pd.DataFrame | None:
    """Annotate highly variable genes of raw counts, jointly across AnnData and indexed sources.

    A drop-in for scanpy.pp.highly_variable_genes with flavor 'seurat_v3' or 'seurat_v3_paper': same argument names,
    results, ``var`` columns and ``uns['hvg']``. Several AnnDatas (with the same genes in the same order) give the same
    result as one concatenated AnnData, without concatenating them: the gene means and variances are pooled across
    them. AnnDatas read with ``anndata.read_h5ad(path, backed='r')`` keep their counts on disk and are read in chunks
    of chunk_size cells. Rounding at different chunk boundaries can affect the LOESS fit near tied means.

    Parameters
    ----------
    adata
        An AnnData, an AnnTile, or a list or tuple mixing them in the same gene order. Indexed sources
        read X in chunks even in memory. Annotation requires writable var and uns. Use inplace=False
        to return a table without writing metadata. Slice by the highly_variable mask to subset.
    layer
        The layer holding the raw counts, in every AnnData; None uses X. A backed AnnData's layer is read into memory
        (only X is read from disk in chunks).
    n_top_genes
        The number of highly variable genes to select.
    span
        The fraction of genes used to fit each LOESS mean-variance trend.
    flavor
        'seurat_v3' orders genes by their median rank across batches, then by the number of batches in which they
        are highly variable; 'seurat_v3_paper' orders them by that number first, then by median rank (as Seurat's
        SelectIntegrationFeatures). Any case is accepted. The flavors for log-normalized data ('seurat',
        'cell_ranger') are not computed: use scanpy.pp.highly_variable_genes for them.
    subset
        Keep only the highly variable genes: in each AnnData if inplace, else in the returned DataFrame.
    inplace
        Write the results to each AnnData's var and uns['hvg'], instead of returning them.
    batch_key
        A column of obs in every AnnData: genes are ranked within each batch and the ranks combined, which avoids
        selecting batch-specific genes. None ranks across all cells.
    check_values
        Warn (once) if the counts hold non-integer values, which suggests normalized data was given. With genes, only
        those genes' counts are checked.
    genes
        piano extension: rank only these genes, e.g. those of a gene set. The statistics, the mean-variance trends
        and the ranks use only their counts, as if each AnnData held only those genes (adata[:, genes]), and
        n_top_genes of them are selected. This can select different genes than ranking all genes and keeping those
        in the set. Every gene must be in var_names (piano.utils.read_gene_set_genes gives the genes of a gene set file
        that are). The returned DataFrame holds only these genes, in var_names order. With inplace, the other genes
        are not highly variable and get NaN statistics (and highly_variable_nbatches 0 with batch_key); with subset
        they are removed.
    chunk_size
        piano extension: the number of cells of a backed AnnData read from disk at a time.

    Returns
    -------
    With inplace=False, a DataFrame indexed by gene with the columns below, and gene_name; otherwise None, and each
    AnnData's var gets these columns and uns['hvg'] = {'flavor': flavor}:

    highly_variable
        Whether the gene is one of the n_top_genes highly variable genes.
    means, variances
        The gene's mean and sample variance across all cells of all AnnDatas.
    variances_norm
        The gene's variance after standardizing by the mean-variance trend, averaged across batches.
    highly_variable_rank
        The gene's median rank across the batches in which it is among the n_top_genes (NaN in none).
    highly_variable_nbatches
        With batch_key, the number of batches in which the gene is among the n_top_genes.

    A backed AnnData's var and uns are annotated in memory (not written to its file); it cannot be subset in place,
    so inplace=True needs subset=False for it. For a gene-subset view of a backed AnnData, annotate the full backed
    AnnData (inplace=True) before taking the view, or use inplace=False.
    """
    # Check every argument before reading any counts
    adata_list = _canonicalize_adata_list(adata)
    flavor = _canonicalize_flavor(flavor)
    _check_n_top_genes(n_top_genes)
    for source in adata_list:
        if not is_indexed_source(source):
            continue
        if inplace and not isinstance(getattr(source, 'uns', None), MutableMapping):
            # Check every destination before writing to any source. A later failure
            # would otherwise leave only some inputs annotated.
            raise ValueError("Annotating an indexed source requires writable uns metadata. Use inplace=False.")
        if layer is not None:
            raise ValueError("Indexed sources read raw counts from X. Use layer=None.")
        if inplace and subset:
            raise ValueError("Indexed sources cannot be subset in place. Use subset=False and slice by highly_variable.")
    if inplace and subset and any(one_adata.isbacked for one_adata in adata_list):
        raise ValueError(
            "Backed AnnDatas cannot be subset in place: use subset=False, which annotates their var, and then subset, "
            "e.g. adata = adata[:, adata.var['highly_variable']], a view the model classes read in backed mode "
            "(or .to_memory() it)"
        )
    for index, one_adata in enumerate(adata_list):
        if isinstance(one_adata, ad.AnnData) and one_adata.isbacked:
            _check_backed_view_keeps_cells(one_adata, f'adata {index}')
    _check_same_var_names(adata_list)
    _check_layer_present(adata_list, layer)
    if batch_key is not None:
        _check_batch_key_present(adata_list, batch_key)
        _check_batch_labels_present(adata_list, batch_key)
        _check_batches_have_two_cells(adata_list, batch_key)

    # The columns of the genes to rank, in var_names order (None for all genes)
    var_names = adata_list[0].var_names
    cols = None
    if genes is not None:
        _check_genes_in_var_names(pd.Index(genes), var_names)
        cols = np.flatnonzero(var_names.isin(genes))

    # Where each AnnData's counts are read: the AnnData, or for a backed view its file, opened once here and closed
    # when all counts are read (also on an error)
    with contextlib.ExitStack() as opened_files:
        sources = [_counts_source(one_adata, cols, layer, opened_files) for one_adata in adata_list]

        # Means and variances across all cells; the counts are checked for non-integers as they are read
        df = pd.DataFrame(index=var_names if cols is None else var_names[cols])
        non_integer_check = _NonIntegerCountCheck()
        chunks = _iter_counts([_counts(source, None, source_cols, chunk_size, layer)
                               for source, source_cols in sources])
        df["means"], df["variances"], obs = mean_var_across_datas(non_integer_check.watch(chunks) if check_values
                                                                  else chunks)
        if non_integer_check.found:
            warn(
                f"flavor={flavor!r} expects raw counts, but non-integer values were found: give the raw counts in X or "
                f"in a layer (layer=...), or check_values=False to skip this check"
            )

        # Determine all batch labels across all adatas
        if batch_key is None:
            all_batches = np.array([0])
        else:
            all_batches = np.unique(
                np.concatenate(
                    [one_adata.obs[batch_key].to_numpy() for one_adata in adata_list]
                )
            )

        norm_gene_vars = []
        for batch in all_batches:
            # Retrieve data for corresponding batch
            datas = []
            for adata_i, (source, source_cols) in zip(adata_list, sources):
                if batch_key is None:
                    mask = slice(None)
                else:
                    mask = adata_i.obs[batch_key].to_numpy() == batch
                if np.any(mask):
                    datas.append(_counts(source, mask, source_cols, chunk_size, layer))
            if len(datas) == 0:
                continue

            # === distributed mean / var ===
            mean, var, n_obs = mean_var_across_datas(_iter_counts(datas))
            non_zero = var > 0
            _check_enough_variable_genes(non_zero, "all cells" if batch_key is None else f"batch {batch!r} of batch_key '{batch_key}'")
            estimat_var = np.zeros_like(var, dtype=np.float64)

            # Run LOESS smoothing
            log_mean, log_var = np.log10(mean[non_zero]), np.log10(var[non_zero])
            model = loess(log_mean, log_var, span=span, degree=2)
            model.fit()
            estimat_var[non_zero] = model.outputs.fitted_values
            reg_std = np.sqrt(10 ** estimat_var)

            # Clip larger gene counts to mu + std * sqrt(num_cells) (as in Seurat V3)
            clip_val = mean + reg_std * np.sqrt(n_obs)
            squared_batch_counts_sum, batch_counts_sum = np.zeros_like(mean, dtype=np.float64), np.zeros_like(mean, dtype=np.float64)
            for data in _iter_counts(datas):
                squared_batch_counts_sum_addend, batch_counts_sum_addend = clip_square_sum(data, clip_val)
                squared_batch_counts_sum += squared_batch_counts_sum_addend
                batch_counts_sum += batch_counts_sum_addend
            norm_gene_var = (
                (n_obs * mean ** 2 + squared_batch_counts_sum - 2 * batch_counts_sum * mean)
                / ((n_obs - 1) * reg_std ** 2)
            )
            norm_gene_vars.append(norm_gene_var[None, :])

    norm_gene_vars = np.concatenate(norm_gene_vars, axis=0)
    # Argsort twice gives ranks, small rank means most variable
    ranked_norm_gene_vars = np.argsort(np.argsort(-norm_gene_vars, axis=1), axis=1)

    # This is done in SelectIntegrationFeatures() in Seurat V3
    ranked_norm_gene_vars = ranked_norm_gene_vars.astype(np.float32)
    num_batches_high_var = np.sum(
        (ranked_norm_gene_vars < n_top_genes).astype(int), axis=0
    )
    ranked_norm_gene_vars[ranked_norm_gene_vars >= n_top_genes] = np.nan
    ma_ranked = np.ma.masked_invalid(ranked_norm_gene_vars)
    median_ranked = np.ma.median(ma_ranked, axis=0).filled(np.nan)

    df = df.assign(
        gene_name=df.index,
        highly_variable_nbatches=num_batches_high_var,
        highly_variable_rank=median_ranked,
        variances_norm=np.mean(norm_gene_vars, axis=0),
    )
    sort_cols, sort_ascending = _hvg_sort_order(flavor)
    sorted_index = df[sort_cols].sort_values(sort_cols, ascending=sort_ascending, na_position="last").index
    df["highly_variable"] = False
    df.loc[sorted_index[: int(n_top_genes)], "highly_variable"] = True

    if inplace:
        # With a gene set (genes=), the genes outside it are annotated too, so every var column covers all genes
        if cols is not None:
            df = _add_genes_outside_gene_set(df, cols, var_names)
        for one_adata in adata_list:
            one_adata.uns["hvg"] = {"flavor": flavor}
            for _ in ["highly_variable", "highly_variable_rank", "means", "variances"]:
                one_adata.var[_] = df[_].to_numpy()
            one_adata.var["variances_norm"] = (df["variances_norm"].to_numpy().astype("float64", copy=False))
            if batch_key is not None:
                one_adata.var["highly_variable_nbatches"] = df["highly_variable_nbatches"].to_numpy()
            if subset:
                one_adata._inplace_subset_var(df["highly_variable"].to_numpy())
    else:
        if batch_key is None:
            df = df.drop(["highly_variable_nbatches"], axis=1)
        if subset:
            df = df.iloc[df["highly_variable"].to_numpy(), :]

        return df
    return None


def read_gene_set_genes(var_names: pd.Index, geneset_path: str) -> pd.Index:
    """Return the genes of var_names that are listed in the gene set file at geneset_path.

    The command line (python -m piano) reads its --geneset_path with it. Subset the AnnDatas to these genes
    (adata[:, genes].copy()) before creating the model, which trains on all genes given.

    Parameters
    ----------
    var_names
        The genes of the data, e.g. adata.var_names.
    geneset_path
        Path to a file with one gene name per line and no header. Gene names are read as strings, so numeric
        gene IDs match string var_names.

    Returns
    -------
    The genes of var_names that are in the gene set, as a :class:`~pd.Index` in the order of var_names (not the
    file's order); a gene listed more than once in the file is returned once. Genes of the gene set that are not
    in var_names are left out, with a warning giving their number and a few examples.

    Raises
    ------
    ValueError
        If the file lists no genes, or none of its genes are in var_names.
    """
    gene_set = _read_gene_set(geneset_path)
    # Selecting from var_names keeps their order and returns a pandas Index, which saving a model needs
    genes = var_names[var_names.isin(gene_set)]
    _check_gene_set_genes_found(genes, gene_set, geneset_path)
    _warn_missing_gene_set_genes(var_names, gene_set, geneset_path)
    return genes


def _read_gene_set(geneset_path: str) -> pd.Index:
    """Return the genes listed in the gene set file at geneset_path, as strings, each once, in the file's order."""
    try:
        gene_set = pd.read_csv(geneset_path, header=None, dtype=str).values.ravel()
    except pd.errors.EmptyDataError:  # An empty file; reported by _check_gene_set_genes_found with the file's name
        return pd.Index([], dtype=str)
    return pd.Index(pd.unique(gene_set))


def _check_gene_set_genes_found(genes: pd.Index, gene_set: pd.Index, geneset_path: str):
    """Raise a ValueError if no genes of the gene set file were found in the data (genes is empty)."""
    if len(genes) > 0:
        return
    if len(gene_set) == 0:
        raise ValueError(f"The gene set file '{geneset_path}' lists no genes: give a file with one gene name per line and no header")
    raise ValueError(
        f"None of the {len(gene_set)} genes in the gene set file '{geneset_path}' are in the data's var_names "
        f"(e.g. {list(gene_set[:N_EXAMPLE_GENES])}): use the same gene names as adata.var_names, one per line with no header"
    )


def _warn_missing_gene_set_genes(var_names: pd.Index, gene_set: pd.Index, geneset_path: str):
    """Warn if some genes of the gene set file are not in var_names, as they are left out."""
    missing = gene_set[~gene_set.isin(var_names)]  # In the file's order
    if len(missing) > 0:
        warn(
            f"{len(missing)} of the {len(gene_set)} genes in the gene set file '{geneset_path}' are not in the data's "
            f"var_names and are left out, e.g. {list(missing[:N_EXAMPLE_GENES])}"
        )


def _select_hvgs_within_gene_set(
    adata_list: List[ad.AnnData] | ad.AnnData,
    gene_set_genes: pd.Index,
    n_top_genes: int,
    batch_key: str | None = None,
) -> pd.Index:
    """Return the n_top_genes Seurat v3 highly variable genes ranked within a gene set, in var_names order.

    The command line ranks genes only when it needs a subset of the gene set. Seurat v3 fits the mean-variance
    trend using only the genes in gene_set_genes that were found in the data. Ranking all genes first can give
    a different result.
    """
    hvg = highly_variable_genes(adata_list, n_top_genes=n_top_genes, batch_key=batch_key, inplace=False, genes=gene_set_genes)
    return hvg.index[hvg['highly_variable'].to_numpy()]


def _uses_hvg_selection(n_top_genes: int | None, n_gene_set_genes: int | None = None) -> bool:
    """
    Whether n_top_genes selects highly variable genes, which needs the counts, rather than the whole gene set of
    n_gene_set_genes genes (with a gene set) or all genes (without one, n_gene_set_genes=None). Without a gene set,
    n_top_genes must already be an integer, and > 0 selects HVGs: the command line (_get_cli_genes) resolves
    None to DEFAULT_N_TOP_GENES.
    """
    if n_gene_set_genes is not None:
        return n_top_genes is not None and 0 < n_top_genes < n_gene_set_genes
    return n_top_genes > 0


def _warn_n_top_genes_above_gene_set(n_top_genes: int | None, n_gene_set_genes: int):
    """Warn if n_top_genes asks for more genes than the n_gene_set_genes genes of the gene set found in the data."""
    if n_top_genes is not None and n_top_genes > n_gene_set_genes:
        warn(
            f"n_top_genes={n_top_genes} is more than the {n_gene_set_genes} genes of the gene set found in the data, so all "
            f"{n_gene_set_genes} are used: lower n_top_genes, or leave it as None to use the whole gene set"
        )


def _get_cli_genes(
    adata_list: List[ad.AnnData],
    n_top_genes: int | None,
    batch_key: str | None,
    gene_set_genes: pd.Index | None,
) -> pd.Index:
    """Return the genes the command line (python -m piano) trains on, by its --n_top_genes and --geneset_path rules.

    Without a gene set (gene_set_genes None): n_top_genes highly variable genes (None: DEFAULT_N_TOP_GENES), or all
    genes of the first AnnData for n_top_genes <= 0. With one (read_gene_set_genes): the whole set, unless
    0 < n_top_genes < its size selects that many highly variable genes ranked within it (warning if n_top_genes is
    above its size). Highly variable genes are Seurat v3, jointly across the AnnDatas with batch_key as batches; the
    AnnDatas are left unchanged (inplace=False). The genes are in the first AnnData's gene order (a gene set's genes too,
    as read_gene_set_genes returns them in that order).
    """
    # The same rule as _print_cli_gene_selection, which reports it: change both together
    if gene_set_genes is not None:
        _warn_n_top_genes_above_gene_set(n_top_genes, len(gene_set_genes))
        if _uses_hvg_selection(n_top_genes, len(gene_set_genes)):
            return _select_hvgs_within_gene_set(adata_list, gene_set_genes, n_top_genes, batch_key=batch_key)
        return gene_set_genes
    n_top_genes = DEFAULT_N_TOP_GENES if n_top_genes is None else n_top_genes
    if not _uses_hvg_selection(n_top_genes):
        return adata_list[0].var_names
    hvg = highly_variable_genes(adata_list, n_top_genes=n_top_genes, batch_key=batch_key, inplace=False)
    return hvg.index[hvg['highly_variable'].to_numpy()]


def _check_cli_files_have_genes(adata_list: List[ad.AnnData], genes: pd.Index):
    """
    Raise a ValueError if a training file of the command line (python -m piano) lacks some of the genes it selected
    (_get_cli_genes, from the first file's genes), since every file is subset to these genes before training.
    """
    for index, adata in enumerate(adata_list):
        missing = genes[~genes.isin(adata.var_names)]
        if len(missing) > 0:
            raise ValueError(
                f"Training file {index} lacks {len(missing)} of the {len(genes)} selected genes (e.g. "
                f"{list(missing[:5])}): give training files with the same genes, or a --geneset_path of genes present "
                f"in every file"
            )


def _print_cli_gene_selection(n_top_genes: int | None, gene_set_genes: pd.Index | None):
    """Print the step _get_cli_genes takes with these arguments, as the command line (python -m piano) reports it."""
    # The same rule as _get_cli_genes: change both together
    if gene_set_genes is None:
        n_top_genes = DEFAULT_N_TOP_GENES if n_top_genes is None else n_top_genes
        print("  - Finding highly variables genes across all training data!" if _uses_hvg_selection(n_top_genes) else "  - Using all genes!")
    elif _uses_hvg_selection(n_top_genes, len(gene_set_genes)):
        print(f"  - Finding {n_top_genes} highly variable genes within the gene set across all training data!")


class _ChunkedCounts:
    """Read selected rows and columns of backed AnnData or an indexed count source in bounded chunks."""
    def __init__(self, adata: DataSource, mask: np.ndarray, cols: np.ndarray | None, chunk_size: int):
        self.adata = adata
        self.mask = mask  # Boolean, one value per cell
        self.cols = cols  # Column indices of the genes to keep, or None for all
        self.chunk_size = chunk_size

    def __iter__(self):
        indexed = is_indexed_source(self.adata)
        for start in range(0, self.adata.n_obs, self.chunk_size):
            keep = self.mask[start:start + self.chunk_size]
            if not keep.any():
                continue
            if indexed:
                # Positions are relative to this view, including any reordered genes.
                # flatnonzero counts from the start of this chunk. Add its offset
                # to read only selected cells without first decoding the other rows.
                yield self.adata.X.read(start + np.flatnonzero(keep), self.cols)
            else:
                # Read H5AD rows contiguously before filtering to avoid materializing a backed view.
                yield _select_columns(self.adata.X[start:start + self.chunk_size][keep], self.cols)


def _counts_source(
    adata: ad.AnnData,
    cols: np.ndarray | None,
    layer: str | None,
    opened_files: contextlib.ExitStack,
) -> tuple[ad.AnnData, np.ndarray | None]:
    """
    The AnnData that _counts reads adata's counts from, and the columns of the genes cols there (None for all): adata
    itself, except for X of a backed view, whose file is opened read-only instead (closed with opened_files), since
    anndata would load the view's whole X into memory each time a chunk is read. The view keeps every cell of its file
    in order (checked by _check_backed_view_keeps_cells), so its cells are the file's rows; its genes are found among
    the file's by name.
    Possible optimization: open only the file's X (read_h5ad also reads its obs, var and layers into memory).
    """
    if not (isinstance(adata, ad.AnnData) and adata.isbacked and adata.is_view and layer is None):
        return adata, cols
    stored = ad.read_h5ad(adata.filename, backed='r')
    opened_files.callback(stored.file.close)
    view_cols = stored.var_names.get_indexer(adata.var_names)
    return stored, view_cols if cols is None else view_cols[cols]


def _select_columns(counts, cols):
    """The columns cols of a count matrix (None for all of them, without a copy)."""
    return counts if cols is None else counts[:, cols]


def _counts(adata, mask, cols, chunk_size, layer):
    """Counts of the cells in mask (None for all, a slice or a boolean array) and the genes in cols (None for all),
    from X or from layer: the in-memory matrix, or for X of a backed AnnData, chunks read from disk. anndata reads a
    backed AnnData's layers into memory, so those are used as in-memory matrices."""
    if layer is None and (is_indexed_source(adata) or adata.isbacked):
        keep = np.zeros(adata.n_obs, dtype=bool)
        keep[slice(None) if mask is None else mask] = True
        return _ChunkedCounts(adata, keep, cols, chunk_size)
    counts = _get_counts_matrix(adata, layer)
    return _select_columns(counts if mask is None else counts[mask], cols)


def _iter_counts(datas):
    """Each in-memory matrix as is, and each backed selection chunk by chunk."""
    for data in datas:
        if isinstance(data, _ChunkedCounts):
            yield from data
        else:
            yield data


def mean_var_across_datas(
    datas: list[ad.AnnData.X],
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Compute per-gene mean and sample variance across multiple AnnData objects
    without concatenation.
    """
    means = []
    variances = []
    n_cells = []
    for data in datas:
        # A batch or the final chunk can contribute one cell. Its within-group sum of squares is zero.
        mean_k, var_k = stats.mean_var(data, axis=0, correction=int(data.shape[0] > 1))
        means.append(mean_k)
        variances.append(var_k)
        n_cells.append(data.shape[0])

    means = np.stack(means)          # (K, G)
    variances = np.stack(variances)  # (K, G)
    n_cells = np.asarray(n_cells)    # (K,)
    global_n_cells = n_cells.sum()

    # Law of iterated expectations
    # E[X] = E[E[X|Y]]
    # E[X] = Sum_y(pmf_x(Y=y) * mean_x(Y=y))
    global_mean = (n_cells[:, None] * means).sum(axis=0) / global_n_cells

    """
    Since we are using sample variances, we use ANOVA (sum-of-squares) identity
        sigma^2 = 1/(n - 1) * Sum_i((X_i - mu)^2)
        = 1/(n - 1) * Sum_k(Sum_i_in_k((X_i - mu)^2))  # Partition over k datasets
    Observe:
        Sum_i_in_k((X_i - mu)^2)
        = Sum_i_in_k(((X_i - mu_k) + (mu_k - mu))^2)
        = Sum_i_in_k((X_i - mu_k)^2 + (mu_k - mu)^2 + 2 * (X_i - mu_k) * (mu_k - mu))
            where Sum_i_in_k(X_i - mu_k) = Sum_i_in_k(X_i) - n_k * mu_k = 0
        = Sum_i_in_k((X_i - mu_k)^2 + (mu_k - mu)^2)
    Rearranging terms:
        sigma_k^2 = 1/(n_k - 1) * Sum_i_in_k((X_i - mu_k)^2)
        Sum_i_in_k((X_i - mu_k)^2) = (n_k - 1) * sigma_k^2
    Therefore:
        sigma^2
        = 1/(n - 1) * Sum_k(Sum_i_in_k((X_i - mu_k)^2 + (mu_k - mu)^2))
        = 1/(n - 1) * Sum_k((n_k - 1) * sigma_k^2 + n_k * (mu_k - mu)^2))
    """
    if global_n_cells <= 1:
        raise ValueError(f"A sample variance needs at least 2 cells, but only {global_n_cells} were found across all datasets")
    within = ((n_cells - 1)[:, None] * variances).sum(axis=0)  # Shape (G,)
    between = (n_cells[:, None] * (means - global_mean) ** 2).sum(axis=0)  # Shape (G,)
    global_var = 1 / (global_n_cells - 1) * (within + between)  # Shape (G,)

    return global_mean, global_var, global_n_cells
