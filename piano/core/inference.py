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

Prepare inference batches and restore predictions to the requested cell order.
"""

from contextlib import contextmanager
from functools import partial

import anndata as ad
import numpy as np
import pandas as pd

from piano._warnings import warn
from piano.core.adata_checks import is_indexed_source, query_obs, warn_missing_categorical_values
from piano.core.config import canonical_memory_mode, is_integer
from piano.core.devices import MEMORY_MODE_FALLBACK_WARNING, available_memory_mode, is_auto, loader_num_workers
from piano.core.model_factory import model_implementation
from piano.core.torch_settings import matmul_precision
from piano.core.loaders import PredictionBatches, make_loader, map_ordered
from piano.core.training_data import has_indexed_sources, make_dataset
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


def query_dataset(adata, memory_mode, config, encodings, rows=None, *, gene_presence_mask=None):
    """
    Build a validated query in model gene order. Explicit PIANO latent queries supply the gene presence
    mask computed during validation, which already warned about missing or extra genes.
    """
    if memory_mode != 'backed' and not is_indexed_source(adata):
        if rows is not None:
            # Slice before the in-memory dataset copies counts. Reset the selection
            # because positions in the new view already follow the requested order.
            adata = adata[rows, :]
            rows = None
        var_names = pd.Index(encodings.var_names)
        if config.data.layer is not None:
            # The datasets read counts from X: an AnnData whose X is the query's layer, not copied (the datasets copy
            # it). obs and var stay the caller's: the query dataset lives only for one call
            adata = ad.AnnData(X=_get_counts_matrix(adata, config.data.layer), obs=adata.obs, var=adata.var)
        if gene_presence_mask is None and encodings.gene_availability is None and not adata.var_names.equals(var_names):
            # The datasets copy X, so a view with the training genes is enough
            warn(GENE_SUBSET_WARNING)
            adata = adata[:, var_names]
    dataset = make_dataset(adata, memory_mode, config, encodings, None, rows, gene_presence_mask=gene_presence_mask)
    warn_missing_categorical_values(dataset, 'query', config)
    return dataset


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
    # Native loaders bypass the dataset's padding for missing genes.
    if any(part.model_columns is not None for part in parts):
        return None
    sources = [getattr(part, 'source', None) for part in parts]
    factory = getattr(sources[0], 'inference_loader_for_stores', None)
    if not callable(factory) or any(source is None for source in sources):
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

def cell_positions(parts, indices, memory_mode):
    """Resolve positions, a mask, or exact observation names in input order."""
    n_cells = sum(part.n_obs for part in parts)
    values = np.asarray(indices)
    if values.ndim != 1:
        raise ValueError("indices must be one-dimensional")
    if values.dtype.kind == 'b':
        if len(values) != n_cells:
            raise ValueError("boolean mask must have one entry per observation")
        return np.flatnonzero(values)
    if not len(values):
        return np.empty(0, dtype=np.int64)
    if values.dtype.kind in 'iu':
        if isinstance(indices, (list, tuple)) and any(isinstance(i, (bool, np.bool_)) for i in indices):
            raise TypeError("indices cannot mix positions and booleans")
        if np.any(values >= n_cells) or (values.dtype.kind == 'i' and np.any(values < -n_cells)):
            raise IndexError("observation position out of range")
        return values.astype(np.int64) % n_cells

    names = np.asarray(indices, dtype=object)
    if not all(isinstance(name, str) for name in names):
        raise TypeError("indices must contain positions, observation names, or a boolean mask")
    # Backed H5AD readers reopen the file, so names must follow the same stored rows.
    indexes = [query_obs(part, memory_mode).index for part in parts]
    index = indexes[0].append(indexes[1:])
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
def prediction_batches(parts, batch_size, memory_mode, config, device, traversal, width, rows=None):
    """Prefer one shared reader, then per-source readers. Exact calls keep their batch boundaries."""
    workers = config.data.num_workers
    if rows is not None:
        if not len(rows):
            yield PredictionBatches(lambda predict: np.empty((0, width), dtype=np.float32))
            return
        order = None
        source = getattr(parts[0], "source", None) if len(parts) == 1 else None
        preferred = getattr(getattr(source, 'X', None), 'preferred_read_order', None)
        if traversal == 'auto' and not config.model.exact and len(rows) > batch_size and callable(preferred):
            # A selected dataset indexes its own metadata, while the store plans reads by source row.
            original = parts[0].source_rows
            order = np.asarray(preferred(rows if original is None else original[rows]))
            # The reader can group nearby cells to reuse decoded blocks. Require a
            # permutation of request slots so repeated cells still get separate outputs
            # and no uninitialized slot survives the scatter back to request order.
            if (order.shape != rows.shape or order.dtype.kind not in 'iu' or order.min() < 0
                    or order.max() >= len(rows) or not np.all(np.bincount(order.astype(np.intp, copy=False)) == 1)):
                raise ValueError("preferred_read_order must return a permutation of request positions")
            rows = rows[order]
        loader = inference_loader(parts, batch_size, memory_mode, workers, device, indices=rows)
        yield PredictionBatches(partial(map_ordered, loader, n_cells=len(rows), order=order))
        return
    # Only a full traversal can hand the whole store to its own loader.
    # Keep the ordinary loader for exact batch boundaries or explicit workers.
    if traversal == 'auto' and not config.model.exact and workers in (0, 'auto'):
        if has_indexed_sources(parts):
            loader = _source_loader(parts, batch_size, memory_mode, device)
            if loader is not None:
                with loader as active:
                    yield PredictionBatches(active.map_batches)
                return
            if len(parts) > 1:
                yield PredictionBatches(partial(_map_sources, parts=parts, batch_size=batch_size,
                                                memory_mode=memory_mode, device=device, width=width))
                return

    loader = inference_loader(parts, batch_size, memory_mode, workers, device)
    yield PredictionBatches(partial(map_ordered, loader, n_cells=sum(map(len, parts))))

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
