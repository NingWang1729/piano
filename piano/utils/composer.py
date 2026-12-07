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
import inspect
import io
import math
import numbers
import os
import pickle
import random
import time
import warnings
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Callable, Iterable, Literal, NamedTuple, Union, List

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.sparse import issparse
from torch.cuda import nvtx
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm

from piano.models.base_models import Etude, EtudeMuTheta
from piano.models.scvi_models import EtudeSCVI
from piano.utils.covariates import encode_categorical_covariates, encode_categorical_covariates_as_pandas, encode_sparse_continuous_covariates, get_unseen_values
from piano.utils.data import AnnDataset, SparseGPUAnnDataset, SparseCPUAnnDataset, BackedAnnDataset, ConcatAnnDataset, SubsetAnnDataset, TensorBatchSampler, backed_h5ad_path, count_batches, count_cells_per_epoch, _read_stored_obs, _check_backed_view_keeps_cells
from piano.utils.scvi_mode import SCVI_INFERENCE_BATCH_SIZE, ScviEpochMetrics, scvi_max_epochs
# Re-exported for the command-line scripts and users, who import PIANO_DEFAULTS from here
from piano.utils.training_plans import PIANO_DEFAULTS  # noqa: F401
from piano.utils.training_plans import PianoTrainingPlan, ScviTrainingPlan
from piano.utils.preprocessing import _check_adata_has_layer, _get_counts_matrix

# Modes a Composer trains in (mode=..., any case): PIANO's model, or scVI's (see Composer.__init__)
MODES = ('piano', 'scvi')

# Gene selection arguments the Composer had until piano 0.2: it now trains on all genes given, and passing any of them
# raises a ValueError (_check_no_removed_gene_arguments)
REMOVED_GENE_ARGUMENTS = ('n_top_genes', 'geneset_path', 'hvg_batch_key', 'flavor')


# Cells per minibatch of get_latent_representation, unless given (exact scVI mode: scvi_mode.SCVI_INFERENCE_BATCH_SIZE)
DEFAULT_INFERENCE_BATCH_SIZE = 4096

# Memory mode used instead of each GPU memory mode when no CUDA GPU is available: the CPU mode with the same data layout
CPU_FALLBACK_MEMORY_MODES = {'GPU': 'CPU', 'SparseGPU': 'SparseCPU'}
# Warnings for that fallback, filled in with the memory mode asked for and the one used instead: the default one, for a
# memory_mode argument, and the one of Composer.load, which has no memory_mode argument
MEMORY_MODE_FALLBACK_WARNING = (
    "memory_mode='{memory_mode}' needs a CUDA GPU, but none is available: using memory_mode='{fallback_memory_mode}' "
    "on the CPU instead. Pass memory_mode='{fallback_memory_mode}' to use the CPU without this warning."
)
LOAD_MEMORY_MODE_FALLBACK_WARNING = (
    "This Composer was saved with memory_mode='{memory_mode}', which needs a CUDA GPU, but none is available: using "
    "memory_mode='{fallback_memory_mode}' on the CPU instead."
)
# Float32 matmul precisions a Composer accepts (torch.set_float32_matmul_precision): 'highest' is full FP32, 'high' allows
# TF32 on Ampere and newer GPUs. 'medium' (bf16, which changes results also on the CPU) is not offered
MATMUL_PRECISIONS = ('highest', 'high')
# torch.compile mode of the training step, by device type: 'max-autotune' benchmarks GPU kernels to pick the fastest;
# on the CPU it was measured to give no faster epochs than 'default', only a longer compilation. A Composer only uses
# these two device types
TORCH_COMPILE_MODES = {'cuda': 'max-autotune', 'cpu': 'default'}

# Error of Composer.load for pickled tensor bytes that hold more than tensor data
TENSOR_BYTES_REFUSED_MESSAGE = (
    "Composer.load refuses to load the tensors in this file: their bytes hold objects other than tensor data, which a "
    "Composer saved by Composer.save does not hold, so this file was changed or written by another program. Only load "
    "files you trust: unpickling a file can run code."
)

# Every global (module, name) a Composer pickle holds, so the only ones Composer.load unpickles. Recorded from Composers
# saved on master in every memory mode and model configuration, by both CLI entry points, and before #89 (tensors on a
# GPU), and for scVI mode (EtudeSCVI) in every memory mode and distribution. A new type stored in a Composer (or a new layer class of its model) must be added here, else load refuses it
_COMPOSER_PICKLE_GLOBALS = frozenset({
    # Python: getattr rebuilds the model's bound methods (see _get_pickled_model_method)
    ('builtins', 'getattr'), ('collections', 'OrderedDict'), ('functools', 'partial'),
    # numpy arrays and scalars
    ('numpy', 'dtype'), ('numpy', 'ndarray'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy._core.multiarray', 'scalar'),
    # pandas indexes
    ('pandas.core.indexes.base', 'Index'), ('pandas.core.indexes.base', '_new_Index'),
    # piano
    ('piano.models.base_models', 'Etude'), ('piano.models.base_models', 'EtudeMuTheta'),
    ('piano.models.scvi_models', 'EtudeSCVI'),
    ('piano.utils.composer', 'Composer'),
    ('piano.utils.data', 'AnnDataset'), ('piano.utils.data', 'SparseGPUAnnDataset'),
    ('piano.utils.data', 'SparseCPUAnnDataset'), ('piano.utils.data', 'BackedAnnDataset'),
    # torch tensors (torch.storage._load_from_bytes is replaced by _ComposerUnpickler._load_tensor_bytes)
    ('torch._utils', '_rebuild_tensor_v2'), ('torch._utils', '_rebuild_parameter'),
    ('torch.storage', '_load_from_bytes'),
    # torch layer classes of the model (any number of each)
    ('torch.nn.modules.linear', 'Linear'), ('torch.nn.modules.batchnorm', 'BatchNorm1d'),
    ('torch.nn.modules.dropout', 'Dropout'), ('torch.nn.modules.activation', 'ReLU'),
    ('torch.nn.modules.activation', 'Softmax'), ('torch.nn.modules.container', 'Sequential'),
    ('torch.nn.modules.container', 'ModuleList'),  # EtudeSCVI's encoder and decoder layers
})
# The methods an Etude stores as bound-method attributes (_decode_latent, _nll_loss and forward, set in Etude.__init__
# by distribution and adversarial), which a pickle rebuilds as getattr(model, name)
_PICKLED_MODEL_METHODS = frozenset({
    '_decode_latent_nb', '_decode_latent_zinb', '_nll_loss_nb', '_nll_loss_zinb', '_forward_adv', '_forward_no_adv',
})
# Error of Composer.load for a global outside _COMPOSER_PICKLE_GLOBALS, filled in with its module and name
GLOBAL_REFUSED_MESSAGE = (
    "Composer.load refuses to unpickle {module}.{name}: a Composer saved by Composer.save holds only piano, torch, "
    "numpy and pandas objects, so this file was changed or written by another program. Only load files you trust: "
    "unpickling a file can run code."
)
# Error of Composer.load for a pickled getattr other than a model method, filled in with the type and attribute name
GETATTR_REFUSED_MESSAGE = (
    "Composer.load refuses to unpickle getattr({type_name}, {name!r}): a Composer saved by Composer.save only gets "
    "the methods {methods} of its model, so this file was changed or written by another program. Only load files you "
    "trust: unpickling a file can run code."
)


def _get_pickled_model_method(obj, name):
    """
    The getattr of Composer.load's unpickler: returns the bound method name of an Etude if it is one the model stores
    (_PICKLED_MODEL_METHODS), else raises pickle.UnpicklingError. Plain getattr would let a pickle reach any object,
    e.g. os.system through Composer.__init__.__globals__.
    """
    if isinstance(obj, Etude) and name in _PICKLED_MODEL_METHODS:
        return getattr(obj, name)
    raise pickle.UnpicklingError(GETATTR_REFUSED_MESSAGE.format(
        type_name=type(obj).__name__, name=name, methods=', '.join(sorted(_PICKLED_MODEL_METHODS)),
    ))


class _ComposerUnpickler(pickle.Unpickler):
    """
    Unpickler of Composer.load. It only unpickles the globals a Composer pickle holds (_COMPOSER_PICKLE_GLOBALS) and
    raises pickle.UnpicklingError for any other, before the pickle can call it; pickled getattr only gets the model's
    methods (_get_pickled_model_method). It loads the pickled torch tensors to a given device: a pickled tensor is
    rebuilt by torch.storage._load_from_bytes, which calls torch.load without map_location, so a model pickled on a GPU
    fails to unpickle on a machine without one ("Attempting to deserialize object on a CUDA device"). This unpickler
    swaps that function for _load_tensor_bytes, which passes map_location=device and loads the tensor bytes
    weights-only, so they cannot run code.
    """
    def __init__(self, file, device):
        super().__init__(file)
        self.device = device

    def find_class(self, module, name):
        if (module, name) not in _COMPOSER_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(GLOBAL_REFUSED_MESSAGE.format(module=module, name=name))
        if (module, name) == ('torch.storage', '_load_from_bytes'):
            return self._load_tensor_bytes
        if (module, name) == ('builtins', 'getattr'):
            return _get_pickled_model_method
        return super().find_class(module, name)

    def _load_tensor_bytes(self, data):
        # The bytes of a pickled tensor hold only tensor data, so torch.load unpickles them weights-only: other objects
        # raise instead of running code (weights_only=False would let these bytes run any code)
        try:
            return torch.load(io.BytesIO(data), map_location=self.device, weights_only=True)
        except pickle.UnpicklingError as err:
            # torch's message suggests weights_only=False, which Composer.load does not take and which is unsafe
            raise pickle.UnpicklingError(TENSOR_BYTES_REFUSED_MESSAGE) from err


def _check_exact_needs_scvi_mode(mode, exact):
    """Raise for exact=True outside scVI mode (mode in canonical spelling); also used by the command-line scripts."""
    if exact and mode != 'scvi':
        raise ValueError("exact=True reproduces scvi-tools' training, so it needs mode='scvi': set mode='scvi', or "
                         "leave exact=False")


def _join_as_prose_list(names):
    """Return names as English prose for a message: 'a', 'a and b', 'a, b and c'."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


class _RemovedArgument:
    """Type of _REMOVED, the default of the removed gene arguments, so a value passed (even None) differs from none."""

    def __repr__(self):
        # Shown by help(Composer) and inspect.signature
        return '<removed>'


_REMOVED = _RemovedArgument()


class _NotGiven:
    """Type of _NOT_GIVEN, configure_training's default, so a setting passed (even None) differs from one left out."""

    def __repr__(self):
        return '<not given>'


_NOT_GIVEN = _NotGiven()

# The training settings configure_training sets, each a Composer attribute of the same name
CONFIGURABLE_TRAINING_SETTINGS = (
    'max_epochs', 'batch_size', 'lr', 'weight_decay', 'min_kld_weight', 'max_kld_weight', 'n_annealing_epochs',
    'n_adv_annealing_epochs', 'early_stopping', 'patience', 'min_delta', 'memory_mode', 'device', 'outdir',
    'checkpoint_epochs', 'train_size',
)
# Those for which None is a value: outdir=None writes no files, checkpoint_epochs=None saves no epoch checkpoints,
# train_size=None is scVI's default split
NONE_ACCEPTING_TRAINING_SETTINGS = ('outdir', 'checkpoint_epochs', 'train_size')
# Those checked against the training AnnDatas: the batches and validation cells of an epoch (train_size: of scVI's
# split), and the AnnDatas' memory mode
DATA_CHECKED_TRAINING_SETTINGS = ('batch_size', 'early_stopping', 'checkpoint_epochs', 'memory_mode', 'train_size')


def _check_no_removed_gene_arguments(arguments):
    """
    Raise one ValueError naming every removed gene argument passed (any value but _REMOVED, even None), with the steps
    that replace them. arguments maps each name of REMOVED_GENE_ARGUMENTS to the value the Composer received.
    """
    passed = [name for name in REMOVED_GENE_ARGUMENTS if arguments[name] is not _REMOVED]
    if not passed:
        return
    verb, pronoun = ('was', 'it') if len(passed) == 1 else ('were', 'them')
    raise ValueError(
        f"{_join_as_prose_list(passed)} {verb} removed from the Composer in piano 0.3.0: it trains on all genes of the "
        "AnnDatas it is given. Select genes first with piano.highly_variable_genes(adatas, n_top_genes=4096, "
        "batch_key='batch', subset=True), or subset every AnnData to a gene list with adata = adata[:, genes].copy() "
        "(for a gene set file, genes = piano.read_gene_set_genes(adata.var_names, path); for a backed AnnData, the view "
        f"adata[:, genes]), then create the Composer without {pronoun}"
    )


@dataclass(frozen=True)
class ModelSpec:
    """
    What a model factory needs to build a Composer's model: the sizes known only from the data, and the model settings.
    A mode gives a factory rather than a model instance, as the genes, batches and covariates are known only from the
    data, and exact scVI mode draws the initial weights at a fixed point after seeding. The Composer fills the spec in
    prepare_model, after initialize_features, without drawing random numbers, so the factory draws the initial weights
    at the same point of the seeded generator as before.
    """
    # Number of genes
    input_size: int
    # Number of encoded categories of each categorical covariate, in categorical_covariate_keys order (in scVI mode the
    # batch first, as _init_data_config puts it there)
    n_categories: tuple[int, ...]
    n_continuous_covariate_dims: int
    n_sparse_continuous_covariate_dims: int
    # The Composer's model kwargs, updated by prepare_model's keyword arguments
    model_kwargs: dict
    # PIANO mode's NB parameterization ('ksi-psi' or 'mu-theta'), used only by build_etude
    parameterization: str
    # scVI mode's inverse dispersion: per gene and batch ('gene-batch') or per gene ('gene'), used only by
    # build_etude_scvi
    dispersion: str
    # scVI mode: whether the first categorical covariate is the batch (False with batch_key=None: one batch for all
    # cells), used only by build_etude_scvi
    has_batch_column: bool
    # Exact scVI mode: build the model as scvi-tools does, used only by build_etude_scvi
    exact: bool

    # The two sizes below must match the Composer's attributes of the same names, set by initialize_features

    @property
    def n_categorical_covariate_dims(self):
        """Number of one-hot columns of all categorical covariates together."""
        return sum(self.n_categories)

    @property
    def n_total_covariate_dims(self):
        """Number of covariate columns of a cell: one-hot categorical, continuous and sparse continuous."""
        return self.n_categorical_covariate_dims + self.n_continuous_covariate_dims + self.n_sparse_continuous_covariate_dims


def build_etude(spec):
    """PIANO's model for the spec: Etude, or EtudeMuTheta for the mu-theta parameterization."""
    model_kwargs = {
        **spec.model_kwargs,
        'n_categorical_covariate_dims': spec.n_categorical_covariate_dims,
        'n_total_covariate_dims': spec.n_total_covariate_dims,
        'input_size': spec.input_size,
    }
    match spec.parameterization:
        case 'ksi-psi':
            return Etude(**model_kwargs)
        case 'mu-theta':
            return EtudeMuTheta(**model_kwargs)
        case _:  # Checked at Composer creation; reachable for a Composer pickled before that check
            Composer._canonical_parameterization(spec.parameterization)


def build_etude_scvi(spec):
    """
    EtudeSCVI for the encoded categorical covariates (the batch first, then the others; without a batch column one batch
    for all cells and the others alone), the continuous covariates (raw values, as scvi-tools), the distribution and the
    dispersion.
    """
    model_kwargs = spec.model_kwargs
    if spec.has_batch_column:
        n_batch, n_cats_per_cov = spec.n_categories[0], spec.n_categories[1:]
    else:
        n_batch, n_cats_per_cov = 1, spec.n_categories
    return EtudeSCVI(
        spec.input_size, n_batch, n_cats_per_cov, n_hidden=model_kwargs['n_hidden'],
        latent_size=model_kwargs['latent_size'], n_layers=model_kwargs['n_layers'], dropout_rate=model_kwargs['dropout_rate'],
        distribution=model_kwargs['distribution'], n_continuous_cov=spec.n_continuous_covariate_dims, exact=spec.exact,
        dispersion=spec.dispersion, has_batch_column=spec.has_batch_column,
    )


class ModePreset(NamedTuple):
    """
    What a mode trains: build_model(spec) returns a new model, its initial weights drawn from torch's current RNG, and
    training_plan trains it (a class of piano.utils.training_plans, which holds no state).
    """
    build_model: Callable[[ModelSpec], torch.nn.Module]
    training_plan: type


# Each mode's preset, by the canonical mode name. A Composer stores only that name (Composer.mode) and looks its preset up
# when it builds or trains the model, so a Composer pickle holds no factory or plan (see _COMPOSER_PICKLE_GLOBALS) and
# pickles of earlier versions load as before
MODE_PRESETS = {
    'piano': ModePreset(build_model=build_etude, training_plan=PianoTrainingPlan),
    'scvi': ModePreset(build_model=build_etude_scvi, training_plan=ScviTrainingPlan),
}


# Defaults of the Composer attributes added since piano 0.2.x, which __setstate__ fills in for Composers pickled before
# they existed. This is the mechanism for new attributes: add each with the value that keeps an older Composer's behaviour.
# An attribute whose old behaviour depends on other attributes (n_adv_annealing_epochs) is derived in __setstate__ instead
NEW_ATTRIBUTE_DEFAULTS = {
    'layer': None,  # Counts from X
    '_holds_own_training_adatas': False,  # Pickled Composers hold no training AnnDatas
    'dispersion': 'gene-batch',  # scVI mode's only inverse dispersion before the setting existed
    'checkpoint_epochs': None,  # No epoch checkpoints: Composers pickled by piano 0.2.0 predate the setting
    'train_size': None,  # scVI's default split, the only one before the setting existed (PIANO mode has none)
}


class Composer():
    # Composers pickled before exact scVI mode existed were not exact
    exact = False
    # Composers pickled before history existed have none
    history = None
    # Private output settings of the model classes (piano.model): the folder under outdir that training writes its
    # files to (None: outdir itself, their checkpoint_dir), whether each epoch shows a progress bar over its minibatches
    # (their show_minibatch_progress), and the file each epoch's line goes to in the model classes' form,
    # "Epoch n/N: <losses>, Time: <seconds> s" (_write_epoch_line). With None, a plain Composer's default, no such line
    # is written and the progress bars count epochs from 0, as before; the model classes set a file only during
    # train() and remove it afterwards, so it never reaches a pickle
    _checkpoint_subfolder = 'checkpoints'
    _show_progress_bar = True
    _epoch_line_file = None

    # ======================
    # Construction & I/O
    # ======================
    def __init__(
        self,

        # Training data: AnnData objects (read with read_h5ad(path, backed='r') for memory_mode='backed'). adata.X (or the
        # layer given by layer) holds raw counts, which must be finite and non-negative: in-memory counts are checked here,
        # backed counts are not (see _check_adata)
        adata: Union[ad.AnnData | List[ad.AnnData]],

        # Composer arguments
        # Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' with a warning
        memory_mode: Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] = 'GPU',
        # Compile the training step with torch.compile, on a CUDA GPU or the CPU. On the CPU, compilation needs a C++
        # compiler (as torch finds it: $CXX, else g++, or clang++ on macOS), else a RuntimeError at creation. None (default)
        # compiles, except with exact=True, whose training is bit-identical to scvi-tools' only uncompiled
        compile_model: bool | None = None,
        # Each column must hold one kind of value (number, str, bool, or one other type), else a ValueError at creation;
        # missing values and the unlabeled value are not a kind, so e.g. [1, 2, 'Unknown'] is accepted; int mixed with
        # float warns, since equal values such as 1 and 1.0 share one category; a column with no labeled values (only
        # missing values or the unlabeled value) across all training AnnDatas is a ValueError at creation
        categorical_covariate_keys=None,
        continuous_covariate_keys=None,
        sparse_continuous_covariate_keys=None,
        # Cells with this value, or a missing value (NaN, None, pd.NA), in a categorical covariate have no label: their
        # covariate values are all zeros
        unlabeled: str = 'Unknown',

        # Mode: 'piano' (default) trains PIANO's model; 'scvi' trains EtudeSCVI, the model of scvi-tools 1.4.2's SCVI
        # (NB or ZINB likelihood, from distribution; inverse dispersion from dispersion), with scVI's training (Adam,
        # mean loss, per-epoch KL warmup, 90/10 training/validation split (train_size), optional early stopping on the
        # validation ELBO, last epoch's weights) and, for the settings left as None below, scVI's defaults
        # (piano.utils.scvi_mode.SCVI_DEFAULTS), which users may override. They differ from scvi-tools' in the
        # architecture (3 hidden layers of 256 units and 32 latent dimensions instead of 1 x 128 and 10), the batch size
        # (512 instead of 128) and the matmul precision (TF32 instead of FP32). Settings without a counterpart in scVI
        # raise at creation unless left at their default. batch_key (scVI mode only) is the batch column: one-hot in the
        # decoder and, with dispersion='gene-batch', choosing each cell's dispersion; None (the default) puts all cells
        # in one batch, as scvi-tools without a batch_key, and adds no column to obs. categorical_covariate_keys are the
        # other categorical covariates
        mode: Literal['piano', 'scvi'] = 'piano',
        batch_key: str = None,
        # scVI mode only: train bit-identically to scvi-tools 1.4.2 (README, "Exact scVI mode"): the same weights,
        # per-epoch metrics (history), early-stopping epoch and latent representation as scvi.model.SCVI with the same
        # AnnData, settings and seed (random_seed as scvi.settings.seed), on the same device type. Slower: uncompiled,
        # FP32. Needs one training AnnData with no missing or unlabeled categorical values, a random_seed and shuffle=True;
        # compile_model=True and matmul_precision='high' raise. Encodes categories in pandas' category order, as scvi-tools;
        # trains with scvi-tools' cuDNN settings, so deterministic has no effect on training
        exact: bool = False,

        # The Composer trains on all genes of the training AnnDatas, in both modes, and several training AnnDatas must have
        # the same genes in the same order (else a ValueError at creation): select genes first, e.g. with
        # piano.highly_variable_genes(adatas, n_top_genes=4096, batch_key='batch', subset=True). Its gene selection
        # arguments were removed in piano 0.3.0 (see REMOVED_GENE_ARGUMENTS at the end of this signature).
        # The Composer keeps its own AnnData per training AnnData, with only X, obs and var (layers, obsm, obsp, varm and
        # uns are dropped). An in-memory AnnData (not a view) shares its counts (adata.X) with the Composer, to save
        # memory: do not change adata.X in place while using the Composer. copy_adata=True copies the counts too, so
        # nothing is shared. Views are always copied.
        copy_adata: bool = False,
        # The layer of every training and query AnnData that holds the raw counts (adata.layers[layer]), checked as adata.X
        # would be; None (default) uses adata.X. The Composer's own AnnData takes the layer as its X, shared or copied as
        # adata.X would be (when shared, do not change the layer in place). A missing layer is a ValueError at creation
        # (for a query, at the call). Backed mode reads counts from X on disk, so a layer there is a ValueError
        layer: str | None = None,

        # Model kwargs
        # Settings left as None take their mode's default (PIANO's, then scVI's)
        ## Architecture: 3 x 256 with 32 latent dimensions in both modes; for larger datasets such as whole-brain
        ## integrations, n_layers=4, n_hidden=512 is recommended
        n_hidden: int = None,  # 256; scVI mode: 256 too (scvi-tools: 128)
        n_layers: int = None,  # 3; scVI mode: 3 too (scvi-tools: 1)
        latent_size: int = None,  # 32; scVI mode: 32 too (scvi-tools: 10)
        ## Training mode
        adversarial: bool = None,  # True; scVI: False (scVI mode has no adversary)
        ## Hyperparameters
        dropout_rate: float = 0.1,         # Encoder layers only (the adversary has no dropout), as scvi-tools' dropout_rate
        decoder_dropout_rate: float | None = 0.0,  # Decoder layers; None: same as dropout_rate
        batchnorm_eps: float = 1e-5,       # Torch default is 1e-5
        batchnorm_momentum: float = 1e-1,  # Torch default is 1e-1
        epsilon: float = 1e-5,             # Torch default is 1e-5
        ## Distribution
        distribution: Literal['nb', 'zinb'] = 'nb',
        parameterization: Literal['ksi-psi', 'mu-theta'] = 'ksi-psi',
        # scVI mode's inverse dispersion (any case): one per gene and batch ('gene-batch', the default, as in earlier
        # versions) or one per gene shared by all batches ('gene', scvi-tools' SCVI default). PIANO mode has its own, so
        # another value raises there
        dispersion: Literal['gene-batch', 'gene'] = 'gene-batch',

        # Training
        stratify_column = None,
        samples_per_class: int = None,
        max_epochs: int = None,  # 50, which ends at KL weight 0.125 (README); scVI: 400 up to 20,000 cells, then fewer in proportion (scvi_mode.scvi_max_epochs)
        ## Beta annealing
        batch_size: int = None,  # 512 cells per training mini-batch, also in scVI mode (with fewer cells per epoch, lower it or set drop_last=False)
        min_kld_weight: float = 0.00,
        max_kld_weight: float = None,  # 1.0, annealed linearly from min_kld_weight over n_annealing_epochs, then held; scVI: 1.0 too
        min_adv_weight: float = 0.50,  # Equal to max_adv_weight: a constant adversary weight, no warm-up
        max_adv_weight: float = 0.50,
        n_annealing_epochs: int = None,  # 400 (KL weight only), fixed so training longer or shorter keeps the schedule; scVI: 400 too
        # The adversary weight's warm-up from min_adv_weight to max_adv_weight (PIANO mode only); scVI mode has no adversary,
        # so a value other than None raises there
        n_adv_annealing_epochs: int = None,  # 200, fixed as n_annealing_epochs
        ## Hyperparameters
        lr: float = None,  # 2e-4 (the README says when to try 1e-3); scVI: 1e-3
        weight_decay: float = None,  # 0.0; scVI: 1e-6
        shuffle: bool = True,
        drop_last: bool = None,  # True; scVI: False
        # scVI mode only: the fraction of the cells scVI's split trains on, as scvi-tools' train_size. None (default) is
        # scVI's default split: 90% of the cells and, without drop_last, a last training minibatch of 1 or 2 cells moved
        # to the validation cells; a number in (0, 1] trains on ceil(train_size * n_cells) cells and moves none, as
        # scvi-tools with an explicit train_size. PIANO mode trains on all cells, so only None (else a ValueError)
        train_size: float | None = None,
        num_workers: int = 0,
        ## Early stopping
        early_stopping: bool = None,  # False: train all max_epochs, as the CLIs do (True stops after patience epochs without min_delta gain); scVI: False
        min_delta: float = None,  # 1.0; scVI: 0.0
        patience: int = None,  # 5; scVI: 45
        ## Checkpoints
        save_initial_weights: bool = False,
        checkpoint_every_n_epochs = None,
        # Save the weights after exactly these numbers of trained epochs (integers from 1 to max_epochs, each once) to
        # checkpoints/model_epochs=<N>.pt, and the best epoch's to model_best.pt (PIANO mode: by the early stopping metric, as
        # the final model; scVI mode: the lowest validation ELBO, scored every epoch). Whether or not it is set, the last
        # trained epoch's weights are saved to model_last.pt (with an outdir). These hold weights only (see load_model)
        checkpoint_epochs: list[int] | None = None,
        ## Precision
        # Float32 matmul precision of train, get_latent_representation and get_counterfactual (any case): 'high' (TF32 on
        # Ampere and newer GPUs; the same as 'highest' on the CPU) or 'highest' (FP32). Set only while these run, then the
        # caller's setting is restored; it is process-wide, so other threads see it during a call
        matmul_precision: Literal['highest', 'high'] | None = None,  # 'high' in both modes ('highest' in exact scVI mode)

        # Reproducibility
        deterministic: bool | None = True,
        random_seed: int | None = 0,

        # Output
        run_name: str = 'piano_integration',
        # Training writes its weights and var_names.csv to outdir/checkpoints. None writes no files at all: the trained
        # weights and var_names stay in the Composer only (save them with Composer.save), and the options that save
        # checkpoints (save_initial_weights, checkpoint_every_n_epochs, checkpoint_epochs) raise a ValueError
        outdir: str | None = './results/',

        # Removed in piano 0.3.0 (REMOVED_GENE_ARGUMENTS): passing any of them, even None, raises a ValueError saying how
        # to select genes before creating the Composer. Keyword-only, after every other parameter
        *,
        n_top_genes=_REMOVED,
        geneset_path=_REMOVED,
        hvg_batch_key=_REMOVED,
        flavor=_REMOVED,
    ):
        _check_no_removed_gene_arguments(
            {'n_top_genes': n_top_genes, 'geneset_path': geneset_path, 'hvg_batch_key': hvg_batch_key, 'flavor': flavor}
        )
        self._init_params = self._inspect_init_params(locals())
        self._init_mode(self._init_params)
        self._init_exact(self._init_params)
        self._init_pipeline_flags()
        self._init_hardware(self._init_params)
        self._init_layer(self._init_params)  # Before _init_data_config: backed mode's layer error comes before the data checks
        self._init_data_config(self._init_params)
        self._fill_mode_defaults(self._init_params)
        self._init_training_genes(self._init_params)
        self._warn_unapplied_hvg_mask()
        self._init_model_config(self._init_params)
        self._disable_adversarial_without_categorical_covariates()
        self._init_training_config(self._init_params)
        self._init_output_config(self._init_params)
        self._init_random_seed(self._init_params)
        self._init_deterministic(self._init_params)
        self.set_determinism(deterministic=deterministic, random_seed=random_seed)

    def _inspect_init_params(self, locals_):
        # Uses reflection to capture the input parameters to the constructor
        sig = inspect.signature(self.__init__)

        # The removed gene arguments are left out: they only hold _REMOVED here, and pickles need not carry it
        return {
            name: locals_.get(name, p.default)
            for name, p in sig.parameters.items()
            if name != "self" and name not in REMOVED_GENE_ARGUMENTS
        }

    def _init_mode(self, params):
        """Set the mode and batch_key, raising for settings the mode's training plan cannot apply and warning for those without effect."""
        self.mode = self._canonical_mode(params['mode'])
        self.batch_key = params['batch_key']
        self._get_training_plan().check_settings(params)

    def _get_training_plan(self):
        """The training plan of the Composer's mode (MODE_PRESETS), looked up rather than stored, so pickles hold none."""
        return MODE_PRESETS[self.mode].training_plan

    @staticmethod
    def _canonical_mode(mode):
        """Return the canonical (lowercase) spelling of mode given in any case ('scVI' gives 'scvi'), raising for others."""
        if not isinstance(mode, str) or mode.lower() not in MODES:
            raise ValueError(f"mode must be 'piano' or 'scvi' (in any case), not {mode!r}")
        return mode.lower()

    def _init_exact(self, params):
        """Set exact, raising at creation for settings that exact scVI mode cannot honour."""
        self.exact = params['exact']
        _check_exact_needs_scvi_mode(self.mode, self.exact)
        if not self.exact:
            return
        if params['compile_model']:
            raise ValueError("exact=True trains uncompiled, as compiled training is not bit-identical to scvi-tools': "
                             "pass compile_model=False or leave it as None")
        if str(params['matmul_precision']).lower() == 'high':
            raise ValueError("exact=True trains with FP32 matmuls, as scvi-tools does (TF32 changes the results): pass "
                             "matmul_precision='highest' or leave it as None")
        self._check_exact_random_seed(params['random_seed'])
        if not params['shuffle']:
            raise ValueError("exact=True shuffles the training cells as scvi-tools does: leave shuffle=True")
        if isinstance(params['adata'], (list, tuple)) and len(params['adata']) != 1:
            raise ValueError("exact=True needs one AnnData, as scvi-tools trains on one (its categories in that AnnData's "
                             "order): concatenate the training AnnDatas first")

    @staticmethod
    def _check_exact_random_seed(random_seed):
        """Raise unless random_seed is a seed scvi-tools accepts (scvi.settings.seed): an integer from 0 to 2**32 - 1."""
        if not isinstance(random_seed, numbers.Integral) or isinstance(random_seed, bool) or not 0 <= random_seed < 2**32:
            raise ValueError(f"exact=True reproduces a seeded scvi-tools run, so random_seed must be an integer from 0 to "
                             f"2**32 - 1 (scvi.settings.seed), not {random_seed!r}")

    def _fill_mode_defaults(self, params):
        """
        Replace the settings left as None by the mode's defaults: PIANO_DEFAULTS, or scVI's (SCVI_DEFAULTS, and scVI's
        number of epochs for the training cells). Needs the training AnnDatas, for the number of cells.
        """
        defaults = self._get_training_plan().defaults(self.exact)
        for key, value in defaults.items():
            if params[key] is None:
                params[key] = value

        # scVI's epochs heuristic only when max_epochs is not given, since it warns about a 1-epoch default. Called here
        # rather than in the training plan's defaults, so it is looked up in this module: patching
        # piano.utils.composer.scvi_max_epochs replaces it
        if self.mode == 'scvi' and params['max_epochs'] is None:
            params['max_epochs'] = scvi_max_epochs(sum(adata.n_obs for adata in self.adata))

    def _init_pipeline_flags(self):
        self.initialized_features = False
        self.prepared_data = False
        self.prepared_model = False
        self.trained_model = False

    def _init_hardware(self, params):
        self.memory_mode = self._canonical_memory_mode(params['memory_mode'])
        # None compiles, except in exact scVI mode (checked in _init_exact)
        self.compile_model = (not self.exact) if params['compile_model'] is None else params['compile_model']
        if torch.cuda.is_available():
            self.device = 'cuda'
        else:
            self.device = 'cpu'
            if self.memory_mode in CPU_FALLBACK_MEMORY_MODES:
                # stacklevel=5 points the warning at the user's Composer(...):
                # user -> __init__ -> _init_hardware -> _fall_back_to_cpu_memory_mode -> helper
                self._fall_back_to_cpu_memory_mode(stacklevel=5)
            # Training runs on the CPU here, so compiling it needs a C++ compiler
            if self.compile_model:
                self._check_cpp_compiler()

    def _init_layer(self, params):
        """Set the counts layer, raising before any data check if it is not a layer name or the memory mode cannot read it."""
        self.layer = params['layer']
        if self.layer is not None and not isinstance(self.layer, str):
            raise ValueError(
                f"layer must be the name of the layer that holds the raw counts (a str), or None to use X, not {self.layer!r}"
            )
        self._check_layer_memory_mode(self.memory_mode)

    def _check_layer_memory_mode(self, memory_mode):
        """Raise if memory_mode cannot read counts from the Composer's layer: backed mode reads them from X on disk."""
        if self.layer is not None and memory_mode == 'backed':
            raise ValueError(
                f"layer={self.layer!r} cannot be used with memory_mode='backed': backed mode reads counts from X on disk: "
                "write the counts layer to X, or use an in-memory memory mode"
            )

    def _fall_back_to_cpu_memory_mode(self, stacklevel, warning=MEMORY_MODE_FALLBACK_WARNING):
        """
        Without a CUDA GPU, switch a GPU memory mode to the CPU memory mode with the same data layout ('GPU' to 'CPU',
        'SparseGPU' to 'SparseCPU'), with a warning. compile_model is kept: the training step is compiled on the CPU too.
        stacklevel is passed to warnings.warn, so the warning points at the user's call; warning is the text of the
        warning (see _get_usable_memory_mode).
        """
        self.memory_mode = self._get_usable_memory_mode(self.memory_mode, stacklevel=stacklevel, warning=warning)

    @staticmethod
    def _check_cpp_compiler():
        """
        Raise if torch finds no C++ compiler, which torch.compile needs to build the training step's CPU kernels. Uses
        torch's own search (torch._inductor.config.cpp.cxx: $CXX, else g++, or clang++ on macOS; $CXX or cl on Windows),
        which caches its result.
        """
        # Imported here: torch._inductor is slow to import and only needed when compiling on the CPU. The same search
        # moved from codecache.cpp_compiler (torch 2.2 to 2.4) to cpp_builder.get_cpp_compiler (torch 2.5 and later)
        try:
            from torch._inductor.cpp_builder import get_cpp_compiler
        except ImportError:
            from torch._inductor.codecache import cpp_compiler as get_cpp_compiler
        try:
            get_cpp_compiler()
        except RuntimeError as error:  # InvalidCxxCompiler, or a plain RuntimeError on Windows
            raise RuntimeError(
                f"compile_model=True compiles the training step on the CPU, which needs a C++ compiler, but torch found "
                f"none ({error}). Install one (e.g. g++) or point the CXX environment variable to it, or pass "
                f"compile_model=False (--compile_model False on the command line) to train without compiling."
            ) from error

    @staticmethod
    def _canonical_memory_mode(memory_mode):
        """
        Return the canonical spelling of a memory mode given in any case ('cpu' gives 'CPU'), which the rest of the code
        compares against. An unknown memory mode raises here, as it would otherwise only fail when the data is prepared.
        """
        memory_modes = ('GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed')
        canonical_names = {mode.lower(): mode for mode in memory_modes}
        if not isinstance(memory_mode, str) or memory_mode.lower() not in canonical_names:
            raise ValueError(f"memory_mode must be one of {memory_modes} (in any case), not '{memory_mode}'")
        return canonical_names[memory_mode.lower()]

    @staticmethod
    def _get_usable_memory_mode(memory_mode, stacklevel, warning=MEMORY_MODE_FALLBACK_WARNING):
        """
        Return the memory mode to use on this machine for a canonical memory mode. Without a CUDA GPU, a GPU memory mode
        falls back to the CPU memory mode with the same data layout ('GPU' to 'CPU', 'SparseGPU' to 'SparseCPU'), with a
        warning; otherwise the memory mode is returned unchanged. stacklevel is passed to warnings.warn, so the warning
        points at the user's call. warning is the text of the warning, with {memory_mode} and {fallback_memory_mode} filled
        in; the default suits a memory_mode argument the user passed.
        """
        if torch.cuda.is_available() or memory_mode not in CPU_FALLBACK_MEMORY_MODES:
            return memory_mode
        fallback_memory_mode = CPU_FALLBACK_MEMORY_MODES[memory_mode]
        warnings.warn(
            warning.format(memory_mode=memory_mode, fallback_memory_mode=fallback_memory_mode), stacklevel=stacklevel)
        return fallback_memory_mode

    @staticmethod
    def _get_usable_device(device, stacklevel):
        """
        Return the device to use on this machine, as a string such as 'cpu', 'cuda' or 'cuda:1' (str(torch.device(device))).
        None gives 'cuda' when a CUDA GPU is available and 'cpu' otherwise. Without a CUDA GPU, a CUDA device falls back to
        the CPU with a warning. stacklevel is passed to warnings.warn, so the warning points at the user's call.
        """
        if device is None:
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        device = torch.device(device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            warnings.warn(
                f"device='{device}' needs a CUDA GPU, but none is available: using device='cpu' instead.",
                stacklevel=stacklevel)
            return 'cpu'
        return str(device)

    @staticmethod
    def _canonicalize_device(device):
        """
        Return the device as a torch.device that compares equal to the same device given another way: a CUDA device
        without an index ('cuda') is the current CUDA device, so 'cuda' and 'cuda:0' are the same device on most machines.
        """
        device = torch.device(device)
        if device.type == 'cuda' and device.index is None and torch.cuda.is_available():
            return torch.device('cuda', torch.cuda.current_device())
        return device

    def _init_data_config(self, params):
        if isinstance(params['adata'], (list, tuple)):
            assert len(params['adata']) > 0, 'adata must be an AnnData or non-empty list of AnnDatas'
            self.adata = list(params['adata'])
        else:
            self.adata = [params['adata']]
        # The caller's AnnDatas, until initialize_features replaces them by the Composer's own (counts in X)
        self._holds_own_training_adatas = False
        for index, adata in enumerate(self.adata):
            self._check_adata(adata, index)
        # In scVI mode the batch comes first among the categorical covariates: first block of the augmented matrix.
        # Without batch_key there is no batch block; the model puts every cell in its one batch
        self.categorical_covariate_keys = params['categorical_covariate_keys'] or []
        if self.mode == 'scvi' and self.batch_key is not None:
            self.categorical_covariate_keys = [self.batch_key, *self.categorical_covariate_keys]
        self.continuous_covariate_keys = params['continuous_covariate_keys'] or []
        self.sparse_continuous_covariate_keys = params['sparse_continuous_covariate_keys'] or []
        self.unlabeled = params['unlabeled']  # Set before the checks below, so the categorical checks can use it
        self._check_sparse_continuous_covariate_keys(self.memory_mode)
        for index, adata in enumerate(self.adata):
            self._check_categorical_covariates(adata, index)
            self._check_continuous_covariates(adata, index)
            self._check_sparse_continuous_covariates(adata, index)
        self._check_categorical_covariates_have_labels()
        if self.exact:
            self._check_exact_categorical_labels(self.adata[0])
        # After the checks, so a column that raises does not also warn
        for index, adata in enumerate(self.adata):
            self._warn_missing_categorical_covariate_values(adata, index)

        # Encodings
        self.obs_encoding_dict = {}
        self.obs_decoding_dict = {}
        self.sparse_continuous_covariates_dict = {}

        # Objects
        self.counterfactual_categorical_covariates = None
        self.counterfactual_covariates = None
        self.categorical_mask = None
        self.train_adataset = None
        self.train_adata_loader = None

    def _check_exact_categorical_labels(self, adata):
        """
        Raise if a categorical covariate (batch_key included) has missing values or the unlabeled value: PIANO encodes
        them as zeros, scvi-tools as a category of their own (or fails), so exact training cannot match. The unlabeled
        value is also refused as an unused category of a pandas Categorical, which would get a code of its own.
        """
        for column in self.categorical_covariate_keys:
            values = adata.obs[column]
            categories = values.cat.categories.astype(str) if isinstance(values.dtype, pd.CategoricalDtype) else []
            if values.isna().any() or (values.astype(str) == self.unlabeled).any() or self.unlabeled in categories:
                raise ValueError(
                    f"exact=True needs a label for every cell, but obs column '{column}' has missing values or the "
                    f"unlabeled value '{self.unlabeled}' (as a value or a category), which scvi-tools treats differently: "
                    f"fill them with a category of their own (or, if '{self.unlabeled}' is a real category, pass another "
                    f"unlabeled)"
                )

    def _check_sparse_continuous_covariate_keys(self, memory_mode):
        """
        Raise an error if sparse continuous covariates are used in a memory mode other than SparseCPU.

        The model counts them toward its covariate size in every memory mode, but only SparseCPU datasets supply them, so
        other modes would fail at the first batch with a shape error ("mat1 and mat2 shapes cannot be multiplied").
        """
        if self.sparse_continuous_covariate_keys and memory_mode != 'SparseCPU':
            raise ValueError(
                f"sparse_continuous_covariate_keys is only supported in SparseCPU memory mode, not in {memory_mode} mode: "
                "use memory_mode='SparseCPU', or leave sparse_continuous_covariate_keys empty"
            )

    def _check_adata(self, adata, index, memory_mode=None):
        """
        Check one dataset for the memory mode (default: the Composer's), so unsupported inputs fail here rather than
        during training or inference. index labels the dataset in error messages.

        Composer takes AnnData objects only; reading files is left to the caller (e.g. the command line interface).
        Backed mode keeps counts on disk, so it takes AnnDatas read with read_h5ad(path, backed='r'), whose obs and var
        are in memory, and views of them that keep every cell in order (e.g. adata[:, genes]); a view that drops,
        reorders or renames cells is refused, since cells are read by their position in the file. The other memory
        modes need the counts in memory, so backed AnnDatas are refused rather than silently loaded whole.

        An AnnData with zero cells is refused in every memory mode.

        In-memory counts (adata.X, or the Composer's layer) are checked for NaN, infinite and negative values, after
        checking that the layer exists. Backed counts are not checked, as that would read the whole file; invalid backed
        counts fail at the first batch that holds them, with an error from torch.
        """
        if not isinstance(adata, ad.AnnData):
            raise TypeError(
                f"adata {index} is a {type(adata).__name__}, but Composer takes AnnData objects: read the file first, "
                "e.g. ad.read_h5ad(path), or ad.read_h5ad(path, backed='r') for memory_mode='backed'"
            )
        self._check_adata_has_cells(adata, index)
        if memory_mode is None:
            memory_mode = self.memory_mode
        self._check_adata_memory_mode(adata, index, memory_mode)
        _check_adata_has_layer(adata, f'adata {index}', self.layer)
        if adata.isbacked:
            _check_backed_view_keeps_cells(adata, f'adata {index}')
        else:
            self._check_count_values(_get_counts_matrix(adata, self.layer), index, self.layer)

    @staticmethod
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

    @staticmethod
    def _check_adata_memory_mode(adata, index, memory_mode):
        """
        Raise an error if memory_mode cannot use adata: backed mode needs a backed AnnData, the other modes an in-memory
        one. Reads no counts, so it is cheap enough to check the training AnnDatas again for another memory mode.
        """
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

    @staticmethod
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

    def _check_categorical_covariates(self, adata, index):
        """
        Raise an error if a categorical_covariate_keys column is missing from adata.obs or mixes kinds of values, and
        warn about columns that mix int and float values or whose float values are not whole numbers.

        Without this check a missing column fails only later: training data in run_pipeline with a bare AssertionError,
        query data with a bare KeyError from pandas. A column must hold one kind of value (number, str, bool, or one other
        Python type such as bytes); missing values (NaN, None, pd.NA, NaT) and the unlabeled value (compared by str(), as
        the encoding drops it) do not count as a kind, so [1, 2, 'Unknown'] is accepted.
        """
        for column in self.categorical_covariate_keys:
            self._check_obs_has_column(adata, index, column, 'categorical_covariate_keys')
            values = adata.obs[column]
            value_types = self._get_categorical_covariate_value_types(values, self.unlabeled)
            self._check_categorical_covariate_kinds(value_types, index, column)
            self._warn_mixed_int_float_categorical_covariate(value_types, index, column)
            self._warn_non_whole_float_categorical_covariate(values, index, column)

    def _check_categorical_covariates_have_labels(self):
        """
        Raise an error if a categorical_covariate_keys column has no labeled values across all training AnnDatas: only
        missing values (NaN, None, pd.NA) or the unlabeled value (compared by str(), as the encoding drops it).

        Such a column has no categories to encode (missing values are encoded as unlabeled). Without this check, it
        would fail in run_pipeline with a bare AssertionError from encode_categorical_covariates. Query data needs no
        such check: its labels are those of the training data.
        """
        for column in self.categorical_covariate_keys:
            # unique() of a pd.Categorical gives only the categories the cells use, so unused categories are no labels
            has_labels = any(
                str(value) != self.unlabeled for adata in self.adata for value in adata.obs[column].dropna().unique()
            )
            if not has_labels:
                raise ValueError(
                    f"Categorical covariate '{column}' has no labeled values in any training adata, only missing values "
                    f"or the unlabeled value '{self.unlabeled}': label its cells, or remove it from categorical_covariate_keys"
                )

    def _warn_missing_categorical_covariate_values(self, adata, index):
        """
        Warn once per categorical_covariate_keys column of adata.obs that has missing values (NaN, None, pd.NA), with
        their number of cells.

        Missing values are encoded as the unlabeled value; cells holding the unlabeled value itself do not warn.
        """
        for column in self.categorical_covariate_keys:
            n_missing = int(adata.obs[column].isna().sum())
            if n_missing > 0:
                # stacklevel=4 points the warning at the user's call: user -> Composer(...) -> _init_data_config -> this
                # method for training data, user -> get_* -> _get_adataset -> this method for query data
                warnings.warn(
                    f"adata {index}.obs['{column}'] has {n_missing} missing values, encoded as unlabeled "
                    f"('{self.unlabeled}'): fill them with '{self.unlabeled}' to silence this",
                    UserWarning, stacklevel=4,
                )

    @staticmethod
    def _get_categorical_covariate_value_types(values, unlabeled):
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
            labeled = [value for value in pd.unique(cells[type_codes == code]) if str(value) != unlabeled]
            if labeled:
                value_types[value_type] = labeled[0]
        return value_types

    @staticmethod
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

    @staticmethod
    def _check_categorical_covariate_kinds(value_types, index, column):
        """
        Raise an error if a categorical covariate column holds more than one kind of value (see
        _get_categorical_covariate_kind), given its value types from _get_categorical_covariate_value_types.

        Without this check such a column is used silently, but its categories depend on the types: values that look
        alike share a label (1 and '1' are both '1') and equal values merge into one category (True into 1).
        """
        examples = {}
        for value_type, example in value_types.items():
            examples.setdefault(Composer._get_categorical_covariate_kind(value_type), example)
        if len(examples) > 1:
            found = ', '.join(f"{kind} (e.g. {example!r})" for kind, example in examples.items())
            raise ValueError(
                f"adata {index}.obs['{column}'] mixes value types in a categorical covariate: {found}. Values of different "
                "types can share a category when they look alike (1 and '1') or are equal (1 and True), so the column must "
                "hold one kind of value: relabel the values, or convert the column to one type, e.g. to str with "
                f"adata.obs['{column}'].map(str, na_action='ignore'), which keeps missing values missing, "
                "if values that look alike, such as 1 and '1', should be one category"
            )

    def _check_continuous_covariates(self, adata, index):
        """
        Raise an error if a continuous_covariate_keys column of adata.obs cannot be used by the model.

        Sparse continuous covariates are a separate covariate type and are not checked here.
        """
        for column in self.continuous_covariate_keys:
            self._check_obs_has_column(adata, index, column, 'continuous_covariate_keys')
            values = adata.obs[column]
            self._check_continuous_covariate_dtype(values, index, column)
            self._check_continuous_covariate_values(values, index, column)

    def _check_stratify_column(self, adata, index):
        """
        Raise an error if the stratify_column of adata.obs cannot give every cell a class label.
        """
        self._check_obs_has_column(adata, index, self.stratify_column, 'stratify_column')
        self._check_stratify_labels(adata.obs[self.stratify_column], index, self.stratify_column)

    @staticmethod
    def _check_stratify_labels(values, index, column):
        """
        Raise an error if the stratify column has missing labels (NaN, None or pd.NA).

        np.unique cannot sort str labels mixed with NaN, and fails with a bare TypeError; treating NaN as a class of its
        own would instead give it its own samples_per_class quota and silently skew the sampling.
        """
        n_nan = int(values.isna().sum())
        if n_nan > 0:
            raise ValueError(
                f"adata {index}.obs['{column}'] has {n_nan} NaN values, but stratified sampling needs a class for every cell: "
                "fill them (e.g. with an 'unknown' class) or drop those cells"
            )

    @staticmethod
    def _check_obs_has_column(adata, index, column, argument):
        """
        Raise an error if adata.obs has no column named column, which the argument names.

        Without this check a missing column fails later with a bare KeyError from pandas, naming neither the AnnData nor
        the argument.
        """
        if column not in adata.obs.columns:
            raise ValueError(
                f"adata {index}.obs has no column '{column}', which {argument} names: add the column or remove it from {argument}"
            )

    @staticmethod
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
            warnings.warn(
                f"adata {index}.obs['{column}'] is a categorical covariate that mixes int and float values (e.g. "
                f"{int_examples[0]!r} and {float_examples[0]!r}): equal values such as 1 and 1.0 share one category, "
                "labelled as the value seen first; convert the column to one type (e.g. all int, or all str) to make the "
                "labels explicit",
                UserWarning, stacklevel=2,
            )

    @staticmethod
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
            warnings.warn(
                f"adata {index}.obs['{column}'] is used as a categorical covariate but holds {len(distinct)} distinct float "
                "values that are not all whole numbers, each used as its own category: if it measures a quantity, pass it "
                "in continuous_covariate_keys instead",
                UserWarning, stacklevel=2,
            )

    @staticmethod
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

    @staticmethod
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

    def _check_sparse_continuous_covariates(self, adata, index):
        """
        Raise an error if a sparse_continuous_covariate_keys pair of adata.obs cannot be used by the model.

        Both the category and the value column must exist, and the value column must hold real numbers (float or int,
        nullable included) that are finite in every cell, whatever its category. The category column may hold any labels:
        its values (NaN or unseen categories) are not checked here; they are handled separately.
        """
        for category_column, value_column in self.sparse_continuous_covariate_keys:
            self._check_obs_has_column(adata, index, category_column, 'sparse_continuous_covariate_keys')
            self._check_obs_has_column(adata, index, value_column, 'sparse_continuous_covariate_keys')
            # The values are used as float32 like continuous covariates, so they share the dtype and the NaN and infinity
            # checks, dtype first as for continuous covariates. The value column cannot become a categorical covariate, so
            # the dtype error does not suggest it
            values = adata.obs[value_column]
            self._check_continuous_covariate_dtype(values, index, value_column, categorical_alternative=False)
            self._check_continuous_covariate_values(values, index, value_column)

    def _init_training_genes(self, params):
        """Set copy_adata once the training AnnDatas are checked to have the same genes, which the Composer trains on."""
        self._check_same_training_genes()
        self.copy_adata = params['copy_adata']
        self.var_names = None  # Set by initialize_features

    def _check_same_training_genes(self):
        """
        Raise a ValueError if the training AnnDatas do not all have the same genes in the same order, which training on
        all their genes needs: no gene would be left out silently, and every AnnData is read in the same gene order.
        """
        for index, adata in enumerate(self.adata[1:], start=1):
            if not adata.var_names.equals(self.adata[0].var_names):
                raise ValueError(
                    f"adata {index} has other genes than adata 0, or the same genes in another order, but the Composer "
                    "trains on all genes of the training AnnDatas: subset every AnnData to the same genes in the same "
                    "order, e.g. adata = adata[:, genes].copy() (for a backed AnnData, the view adata[:, genes])"
                )

    def _warn_unapplied_hvg_mask(self):
        """
        Warn once if a training AnnData marks some genes as not highly variable (a boolean var['highly_variable'] column
        with at least one False): the Composer trains on all its genes, not only those marked. A column of another dtype
        (e.g. strings) is not read as a mask and gives no warning.
        """
        masked = [index for index, adata in enumerate(self.adata) if self._has_unapplied_hvg_mask(adata)]
        if not masked:
            return
        which = f'AnnData {masked[0]} has' if len(masked) == 1 else f'AnnDatas {masked} have'
        # Levels: this method, __init__, the user's call
        warnings.warn(
            f"Training {which} a boolean var['highly_variable'] column with False values, but the Composer trains on all "
            f"{self.adata[0].n_vars} genes of the AnnDatas it is given: to train on the highly variable genes only, subset "
            "first, e.g. adata = adata[:, adata.var['highly_variable']].copy() (for a backed AnnData, the view "
            "adata[:, adata.var['highly_variable']])",
            UserWarning, stacklevel=3,
        )

    @staticmethod
    def _has_unapplied_hvg_mask(adata):
        """Return True if adata.var has a boolean 'highly_variable' column with some False values."""
        if 'highly_variable' not in adata.var:
            return False
        mask = adata.var['highly_variable']
        return pd.api.types.is_bool_dtype(mask) and not mask.all()

    def _init_model_config(self, params):
        self._check_decoder_dropout_rate(params['decoder_dropout_rate'])
        self.model_kwargs = {
            # Architecture
            'n_hidden': params['n_hidden'],
            'n_layers': params['n_layers'],
            'latent_size': params['latent_size'],

            # Training mode
            'adversarial': params['adversarial'],

            # Hyperparameters
            'dropout_rate': params['dropout_rate'],
            'decoder_dropout_rate': params['decoder_dropout_rate'],
            'batchnorm_eps': params['batchnorm_eps'],
            'batchnorm_momentum': params['batchnorm_momentum'],
            'epsilon': params['epsilon'],
        }
        self.distribution = params['distribution'].lower()
        if self.distribution not in ('nb', 'zinb'):
            raise NotImplementedError('ERROR: Only NB and ZINB distributions are currently supported')
        self.model_kwargs['distribution'] = self.distribution
        self.parameterization = self._canonical_parameterization(params['parameterization'])
        self.dispersion = self._canonical_dispersion(params['dispersion'])

        # Objects
        self.model = None
        self.checkpoint_path = None

    @staticmethod
    def _canonical_dispersion(dispersion):
        """
        Return the canonical (lowercase) spelling of a dispersion given in any case ('Gene' gives 'gene'), raising for one
        EtudeSCVI does not have (NotImplementedError for scvi-tools' others, ValueError otherwise).
        """
        if not isinstance(dispersion, str):
            raise ValueError(f'dispersion must be one of {EtudeSCVI.DISPERSIONS} (in any case), not {dispersion!r}')
        EtudeSCVI._check_dispersion(dispersion.lower())
        return dispersion.lower()

    @staticmethod
    def _canonical_parameterization(parameterization):
        """
        Return the canonical (lowercase) spelling of a parameterization given in any case ('Mu-Theta' gives 'mu-theta').
        A parameterization without a model raises here, rather than training a different model than requested.
        """
        parameterizations = ('ksi-psi', 'mu-theta')
        if not isinstance(parameterization, str) or parameterization.lower() not in parameterizations:
            raise ValueError(f"parameterization must be one of {parameterizations} (in any case), not '{parameterization}'")
        return parameterization.lower()

    @staticmethod
    def _check_decoder_dropout_rate(decoder_dropout_rate):
        """
        Raise unless decoder_dropout_rate is None (same as dropout_rate) or a dropout probability in [0, 1].

        Called from _init_model_config, so a bad value fails at Composer creation, before prepare_data and prepare_model.
        """
        if decoder_dropout_rate is None:
            return
        # bool is a subclass of int, but True is not a probability; NaN fails both comparisons
        is_number = isinstance(decoder_dropout_rate, numbers.Real) and not isinstance(decoder_dropout_rate, bool)
        if not is_number or not 0 <= decoder_dropout_rate <= 1:
            raise ValueError(
                f"decoder_dropout_rate must be None or a number in [0, 1], not {decoder_dropout_rate!r}: "
                "use None for the decoder to use dropout_rate too"
            )

    def _disable_adversarial_without_categorical_covariates(self):
        """
        Turn adversarial training off, with a warning, if there are no categorical covariates, where it has no effect.

        The adversary predicts the categorical covariates; without any, it would have no outputs and add no adversarial
        loss, but its hidden layers would still run in every training step.
        """
        if self.model_kwargs['adversarial'] and not self.categorical_covariate_keys:
            # stacklevel=3 points the warning at the user's Composer(...): user -> __init__ -> this
            warnings.warn("adversarial=True has no effect without categorical_covariate_keys, so adversarial training is "
                          "turned off", UserWarning, stacklevel=3)
            self.model_kwargs['adversarial'] = False

    def _init_training_config(self, params):
        self.stratify_column = params['stratify_column']
        self.samples_per_class = params['samples_per_class']
        # samples_per_class turns on stratified sampling, which needs class labels from stratify_column.
        # Raise now rather than when training starts, after data and model preparation.
        if self.samples_per_class is not None and self.stratify_column is None:
            raise ValueError("samples_per_class requires stratify_column; set stratify_column or leave samples_per_class as None")
        # The training datasets read class labels from stratify_column even when samples_per_class is None,
        # so a missing column or missing labels are reported now, naming the AnnData, instead of as a bare
        # KeyError or TypeError later.
        if self.stratify_column is not None:
            for index, adata in enumerate(self.adata):
                self._check_stratify_column(adata, index)
        if self.stratify_column is not None and self.samples_per_class is None:
            warnings.warn(f"stratify_column '{self.stratify_column}' is set but samples_per_class is None, so training uses all cells without stratification")
        self.max_epochs = params['max_epochs']
        self._check_max_epochs(self.max_epochs)

        # Beta annealing
        self.batch_size = params['batch_size']
        self.min_kld_weight = params['min_kld_weight']
        self.max_kld_weight = params['max_kld_weight']
        self.min_adv_weight = params['min_adv_weight']
        self.max_adv_weight = params['max_adv_weight']
        self.n_annealing_epochs = params['n_annealing_epochs']
        self._check_annealing_epochs('n_annealing_epochs', self.n_annealing_epochs)
        # None in scVI mode, which has no adversary
        self.n_adv_annealing_epochs = params['n_adv_annealing_epochs']
        self._get_training_plan().check_n_adv_annealing_epochs(self.n_adv_annealing_epochs)

        # Hyperparameters
        self.lr = params['lr']
        self.weight_decay = params['weight_decay']
        self.shuffle = params['shuffle']
        self.drop_last = params['drop_last']
        self.train_size = self._get_training_plan().canonicalize_train_size(params['train_size'])
        self._check_epoch_has_batches(self.batch_size, self.train_size)
        self._get_training_plan().check_last_training_batch(
            sum(adata.n_obs for adata in self.adata), self.train_size, self.batch_size, self.drop_last)
        self.num_workers = params['num_workers']
        self._check_num_workers(self.num_workers, self.memory_mode)

        # Early stopping
        self.early_stopping = params['early_stopping']
        self.min_delta = params['min_delta']
        self.patience = params['patience']

        # Checkpoints
        self.save_initial_weights = params['save_initial_weights']
        self.checkpoint_every_n_epochs = params['checkpoint_every_n_epochs']
        self._check_checkpoint_every_n_epochs(self.checkpoint_every_n_epochs)
        self.checkpoint_epochs = self._check_checkpoint_epochs(params['checkpoint_epochs'], self.max_epochs)
        self.best_epoch = None  # Set by training: the best epoch, as a number of epochs trained (1-based)
        # Set by training in scVI mode: each epoch's metrics as scvi-tools' model.history_ names them, {name: [value per
        # epoch]} (Python floats holding float32 values); the validation metrics only when the validation set was scored
        self.history = None
        # Needs early_stopping and checkpoint_epochs, which score them
        self._get_training_plan().check_validation_cells(
            sum(adata.n_obs for adata in self.adata), self.train_size, self.batch_size, self.drop_last,
            self.early_stopping, self.checkpoint_epochs)

        # Precision
        self.matmul_precision = self._canonicalize_matmul_precision(params['matmul_precision'])

        # Logging
        self.LOSS_KEYS = ('total', 'elbo', 'nll', 'kld', 'adv', 'ref')

    def _check_epoch_has_batches(self, batch_size, train_size):
        """
        Raise an error if a training epoch would have no batches of batch_size cells, e.g. fewer cells than batch_size
        with drop_last=True (in scVI mode, fewer training cells of the split by train_size).

        Training would otherwise fail with a ZeroDivisionError in the annealing schedule, or train nothing. The count
        needs only obs, so it is checked here with the training sampler's own counting, before data preparation.
        """
        # The cells an epoch draws from: in scVI mode only the training cells of scVI's split
        n_cells = self._get_training_plan().count_training_cells(
            sum(adata.n_obs for adata in self.adata), train_size, batch_size, self.drop_last)
        class_sizes = None
        if self.samples_per_class is not None:
            # Classes are matched by name across the training AnnDatas, as in the concatenated training dataset
            labels = np.concatenate([adata.obs[self.stratify_column].to_numpy() for adata in self.adata])
            class_sizes = np.unique(labels, return_counts=True)[1]
        n_cells_per_epoch = count_cells_per_epoch(n_cells, class_sizes, self.samples_per_class)
        # In scVI mode, a larger training fraction also gives more cells
        fixes = ('lower batch_size, raise train_size or set drop_last=False' if self.mode == 'scvi'
                 else 'lower batch_size or set drop_last=False')
        if count_batches(n_cells_per_epoch, batch_size, self.drop_last) == 0:
            raise ValueError(
                f"Training would have no batches: an epoch draws {n_cells_per_epoch} cells, fewer than batch_size={batch_size} "
                f"with drop_last={self.drop_last}: {fixes} (or raise samples_per_class with stratified sampling)"
            )

    @staticmethod
    def _canonicalize_matmul_precision(matmul_precision):
        """
        Return the canonical (lowercase) spelling of a float32 matmul precision given in any case ('HIGH' gives 'high').
        """
        if not isinstance(matmul_precision, str) or matmul_precision.lower() not in MATMUL_PRECISIONS:
            raise ValueError(f"matmul_precision must be one of {MATMUL_PRECISIONS} (in any case), not {matmul_precision!r}")
        return matmul_precision.lower()

    @staticmethod
    def _check_max_epochs(max_epochs):
        """
        Raise an error if training would run no epochs, which leaves no trained weights to save.
        """
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be at least 1, not {max_epochs}")

    @staticmethod
    def _check_num_workers(num_workers, memory_mode):
        """
        Raise an error for DataLoader worker processes in a GPU memory mode.

        GPU and SparseGPU datasets hold CUDA tensors, which forked worker processes cannot use. memory_mode is the mode
        actually used, after any fallback to a CPU memory mode on a machine without a CUDA GPU.
        """
        if memory_mode in ('GPU', 'SparseGPU') and num_workers > 0:
            raise ValueError(
                f"num_workers must be 0 in memory_mode='{memory_mode}' (the data is held on the GPU and worker processes "
                f"cannot use CUDA), not {num_workers}: use num_workers=0, or memory_mode='CPU', 'SparseCPU' or 'backed'"
            )

    @staticmethod
    def _check_checkpoint_every_n_epochs(checkpoint_every_n_epochs):
        """
        Raise an error for a checkpoint interval below 1 epoch; None turns periodic checkpoints off.
        """
        if checkpoint_every_n_epochs is not None and checkpoint_every_n_epochs < 1:
            raise ValueError(
                f"checkpoint_every_n_epochs must be at least 1, not {checkpoint_every_n_epochs}: "
                "use None to save no periodic checkpoints"
            )

    @staticmethod
    def _check_checkpoint_epochs(checkpoint_epochs, max_epochs):
        """
        Return checkpoint_epochs as a list of ints, raising a ValueError unless it is None or a list (or tuple) of
        distinct integers from 1 to max_epochs: the numbers of trained epochs after which to save the weights.
        """
        if checkpoint_epochs is None:
            return None
        if not isinstance(checkpoint_epochs, (list, tuple)) or len(checkpoint_epochs) == 0:
            raise ValueError(
                f"checkpoint_epochs must be a non-empty list of epoch numbers (e.g. [50, 100]) or None, not {checkpoint_epochs!r}"
            )
        for epoch in checkpoint_epochs:
            # bool is an Integral too, but True or False is no epoch number
            if not isinstance(epoch, numbers.Integral) or isinstance(epoch, bool):
                raise ValueError(f"checkpoint_epochs must hold integers, not {epoch!r} in {checkpoint_epochs!r}")
            if not 1 <= epoch <= max_epochs:
                raise ValueError(
                    f"checkpoint_epochs must be from 1 to max_epochs={max_epochs} (numbers of trained epochs), not {epoch} "
                    f"in {checkpoint_epochs!r}"
                )
        if len(set(checkpoint_epochs)) != len(checkpoint_epochs):
            raise ValueError(f"checkpoint_epochs must not repeat an epoch: {checkpoint_epochs!r}")
        return [int(epoch) for epoch in checkpoint_epochs]

    @staticmethod
    def _check_annealing_epochs(name, n_epochs):
        """
        Raise an error for a negative number of annealing epochs, given as the setting name; 0 means no annealing (maximum
        weight from the start).
        """
        if n_epochs < 0:
            raise ValueError(f"{name} must be 0 (no annealing) or more, not {n_epochs}")

    def _canonicalize_early_stopping_metric(self, early_stopping_metric):
        """
        Return the canonical (lowercase) name of an early stopping metric given in any case ('REF' gives 'ref').
        An unknown name raises here, before training, rather than after a whole epoch.
        """
        if not isinstance(early_stopping_metric, str) or early_stopping_metric.lower() not in self.LOSS_KEYS:
            raise ValueError(f"early_stopping_metric must be one of {self.LOSS_KEYS} (in any case), not '{early_stopping_metric}'")
        return early_stopping_metric.lower()

    def _init_output_config(self, params):
        self.run_name = params['run_name']
        self._check_checkpoint_options_have_outdir(
            params['outdir'], params['save_initial_weights'], params['checkpoint_every_n_epochs'], params['checkpoint_epochs'])
        self.outdir = params['outdir']

    @staticmethod
    def _check_checkpoint_options_have_outdir(outdir, save_initial_weights, checkpoint_every_n_epochs, checkpoint_epochs):
        """Raise if an option that saves checkpoint files is on while outdir=None, which writes no files."""
        if outdir is not None:
            return
        # Each option: whether it is on, and the setting that turns it off
        options = {
            'save_initial_weights': (bool(save_initial_weights), 'save_initial_weights=False'),
            'checkpoint_every_n_epochs': (checkpoint_every_n_epochs is not None, 'checkpoint_every_n_epochs=None'),
            'checkpoint_epochs': (checkpoint_epochs is not None, 'checkpoint_epochs=None'),
        }
        for option, (is_on, off_setting) in options.items():
            if is_on:
                raise ValueError(
                    f"{option} saves weights to files, but outdir=None writes none: give an outdir, or set {off_setting}"
                )

    def _init_random_seed(self, params):
        # Stored before set_determinism runs, which reads self.random_seed when given None: random_seed=None then means
        # no seeding (random, numpy, torch and the DataLoader generator are left to the caller's random state)
        self.random_seed = params['random_seed']

    def _init_deterministic(self, params):
        # Stored before set_determinism runs, which reads self.deterministic when given None: deterministic=None means
        # not requested, the same as False, and is stored as False
        self.deterministic = False if params['deterministic'] is None else params['deterministic']

    def _state_without_data(self):
        """
            Returns a shallow copy of the Composer's attributes without the training AnnDatas and their dataset and
            loader. Used for both pickling (__getstate__) and copying (__copy__, __deepcopy__).
        """
        state = self.__dict__.copy()

        # Remove large adata objects to reduce pickle size
        for _ in ['adata', 'train_adataset', 'train_adata_loader']:
            state[_] = None
        # Copy the nested dict too: the shallow copy above shares it with the live Composer
        state['_init_params'] = {**state['_init_params'], 'adata': None}

        # Model weights are already and only saved in model_checkpoint.pt
        # state['model'] = None  # Not removing model to improve user convenience

        return state

    def __setstate__(self, state):
        # Composers pickled by older versions lack the attributes added since: they get the defaults that keep their behaviour
        self.__dict__.update({**NEW_ATTRIBUTE_DEFAULTS, **state})
        # Before n_adv_annealing_epochs existed, PIANO mode's adversary warmed up over n_annealing_epochs; scVI mode has none
        if 'n_adv_annealing_epochs' not in state:
            self.n_adv_annealing_epochs = self.n_annealing_epochs if self.mode == 'piano' else None

    def __getstate__(self):
        state = self._state_without_data()

        # Pickle a CPU copy of the model, so the pickle loads without a GPU even with a plain pickle.load. The model is
        # the only CUDA state: the optimizer and the compiled train step are locals of train, and only the train step is
        # compiled, never the model, so the deepcopy is safe. It briefly holds a second copy of the model on the GPU,
        # which is fine for piano's small VAE. The live model is untouched and stays on its device. Copies of a Composer
        # do not come here (see __copy__ and __deepcopy__), so they keep the model on its device.
        if state['model'] is not None:
            state['model'] = copy.deepcopy(state['model']).to('cpu')
            state['model'].device = 'cpu'

        return state

    # Copies drop the training AnnDatas, as pickling does, but keep the model on its device: only a pickle needs a
    # CPU model, and a CPU model on a copy would no longer match the copy's device and memory mode
    def __copy__(self):
        copied = type(self).__new__(type(self))
        copied.__dict__.update(self._state_without_data())
        return copied

    def __deepcopy__(self, memo):
        copied = type(self).__new__(type(self))
        # Register the copy first, as copy.deepcopy does, so references back to this Composer point at the copy
        memo[id(self)] = copied
        copied.__dict__.update(copy.deepcopy(self._state_without_data(), memo))
        return copied

    def save(self, path):
        """
            Pickles the Composer without its training AnnDatas and their dataset and loader. The pickle holds a CPU
            copy of the model, so it loads without a GPU; the Composer's own model stays on its device.
        """
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path, model_checkpoint_path=None, device=None):
        """
            This static method loads the Composer from a pickle file and sets the device. The default device is 'cuda'
            when a CUDA GPU is available and 'cpu' otherwise; a CUDA device asked for without a GPU falls back to 'cpu',
            with a warning.
            If a model checkpoint path is specified, prepares model from pianist.model_kwargs and loads weights.
            The weights are loaded from checkpoint using load_model, which uses the device specified and sets model to eval.
            Without a checkpoint, the pickled model is moved to the device and set to eval mode in the same way.
            The pickled tensors are loaded to the device, so a Composer saved with its model on a GPU loads on a machine
            without one.
            Without a CUDA GPU, a Composer saved in memory_mode 'GPU' or 'SparseGPU' falls back to 'CPU' or 'SparseCPU',
            with a warning, as at Composer creation. compile_model is kept, and no C++ compiler is needed: a loaded
            Composer has no training data, and inference is never compiled. On a GPU node the memory mode is kept,
            also with device='cpu': a GPU memory mode then builds batches on the GPU and moves them to the model.
            Only load files you trust: a pickle can run code when loaded. load refuses classes a Composer saved by save
            does not hold (pickle.UnpicklingError), but this is not a sandbox.
        """
        # stacklevel=3 points the warning at the user's Composer.load(...): user -> load -> helper
        device = Composer._get_usable_device(device, stacklevel=3)
        # Unpickle the tensors straight to the device, so a Composer pickled with its model on a GPU loads without one
        with open(path, 'rb') as f:
            pianist = _ComposerUnpickler(f, device).load()
        if not torch.cuda.is_available() and pianist.memory_mode in CPU_FALLBACK_MEMORY_MODES:
            # stacklevel=4 points the warning at the user's Composer.load(...):
            # user -> load -> _fall_back_to_cpu_memory_mode -> helper
            pianist._fall_back_to_cpu_memory_mode(stacklevel=4, warning=LOAD_MEMORY_MODE_FALLBACK_WARNING)
            # The pickled dataset builder was made for the GPU memory mode
            pianist._set_adataset_builder()
        # Set before load_model, so that it does not warn about moving the model to another device
        pianist.device = device

        if model_checkpoint_path is not None:
            pianist.prepare_model(**pianist.model_kwargs)
            pianist.load_model(model_checkpoint_path, device=device)
        elif pianist.model is not None:
            # The model was pickled where it was trained (e.g. on cuda) and in training mode
            pianist._prepare_model_for_inference(device)

        return pianist

    def load_model(self, model_checkpoint_path, device=None):
        """
            Loads the model weights from specified checkpoint to specified device, by default the Composer's device.
            A CUDA device asked for without a GPU falls back to 'cpu', with a warning. Passing a device other than
            the Composer's moves the Composer there too, with a warning.
            This also sets the model to eval mode. To continue training, set .train()
            Loaded weights count as trained, so get_latent_representation and get_counterfactual do not warn about
            random weights. A checkpoint holds only the weights, so this also applies to model_epoch=-1.pt, the initial
            random weights saved with save_initial_weights or checkpoint_every_n_epochs.
            Training with an outdir saves model_last.pt (the last epoch's weights) always, and model_epochs=<N>.pt and
            model_best.pt with checkpoint_epochs. Calling train() after loading one trains for more epochs, starting
            from its weights, but as a fine-tune: the optimizer state, the epoch count of the KL annealing schedule and
            the random state are not saved, so the warm-up and the optimizer start again.
        """
        # stacklevel=3 points the warning at the user's load_model(...): user -> load_model -> helper
        requested_device = device
        device = self._get_usable_device(self.device if device is None else device, stacklevel=3)
        # Only a device the user passed gets this warning: with device empty, the model moves only when the Composer's
        # device needs a GPU that is missing, which the fallback warning already explains
        if requested_device is not None and self._canonicalize_device(device) != self._canonicalize_device(self.device):
            warnings.warn(
                f"load_model moves the model from device='{self.device}' to device='{device}'. Leave device empty to "
                f"keep the model on the Composer's device.",
                stacklevel=2)

        self.model.load_state_dict(torch.load(model_checkpoint_path, map_location=device, weights_only=True))
        self.trained_model = True  # Loaded weights count as trained: inference does not warn about random weights
        self.device = device
        self._prepare_model_for_inference(device)

        return self.model

    def _prepare_model_for_inference(self, device):
        """
            Moves the model to the device (setting model.device too) and sets it to eval mode, after loading.
        """
        self._move_model_to_device(device)
        self.model.eval()

    def _move_model_to_device(self, device):
        """
            Moves the model to the device in place, setting model.device too, which the model uses for its batches.
        """
        self.model.device = device
        self.model.to(device)

    # ======================
    # Porcelain: Public API
    # ======================
    def run_pipeline(self):
        self.initialize_features()
        self.prepare_data()
        self.prepare_model(**self.model_kwargs)
        self.train()

    @contextmanager
    def _matmul_precision_scope(self):
        """
        Set torch's float32 matmul precision to the Composer's matmul_precision inside the with block, and restore the
        caller's setting on exit, also on an exception. The setting is process-wide, so other threads of the process see
        it too inside the block.
        """
        caller_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(self.matmul_precision)
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(caller_precision)

    def get_latent_representation(
        self,
        adata=None,
        memory_mode: Union[Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] | None] = None,
        batch_size: int | None = None,
        mc_samples: int = 0,
    ):
        """
        Latent representation of each cell of adata (the training data if None).

        :param adata: AnnData whose cells to embed, which gives exactly its own cells. None (default) gives the cells of
            all training AnnDatas, concatenated in the order they were passed to the Composer, in any memory_mode. None is
            not available after Composer.save/load or on a copy of a Composer, which do not keep the training AnnDatas.
        :param memory_mode: Memory mode for the data. Default (None) uses the Composer's memory mode. Without a CUDA GPU,
            'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' with a warning. 'GPU' and 'SparseGPU' use 0 DataLoader
            workers for this call, with a warning if the Composer has num_workers > 0.
        :param batch_size: Cells per minibatch. None (default): 4096, or in exact scVI mode 128, scvi-tools' own, as the
            minibatch size can change the float bits of the results (another size may not be bit-identical).
        :param mc_samples: 0 (default) returns each cell's posterior mean, which is deterministic. A positive number returns
            the average of that many random draws from each cell's posterior; mc_samples=1 gives one draw, which differs from
            call to call by about the posterior's standard deviation.
        :raises ValueError: If adata has no cells, or if a categorical covariate column of adata is missing, or a
            continuous covariate column is missing, not numeric or not finite, or a sparse continuous covariate column
            is missing, or its value column is not numeric or not finite, although the latent representation does not
            use covariates (fill unknown values with any finite placeholder, e.g. 0.0), or if adata is None on a
            Composer rebuilt by Composer.load or copied, or if the Composer has no model (model is None: prepare_model(),
            train() or Composer.load never built one).

        Warns (UserWarning), once per column, if a sparse continuous covariate category column of adata has values not
        seen in training: those cells are encoded as untreated, which the latent representation does not use. Also warns
        once per categorical covariate column of adata with missing values (NaN, None, pd.NA), which are encoded as the
        unlabeled value.

        Warns (UserWarning), once per column, if a categorical covariate column of adata (in scVI mode also batch_key)
        has values not seen in training, naming each with its number of cells (so a typo shows): those cells are encoded
        as the unlabeled value, which the latent representation does not use. So a new dataset, e.g. with a batch the
        model never saw, can be mapped onto a trained model.

        Warns (UserWarning) if the model was neither trained nor loaded, since the latent representation then comes from
        random weights.

        Runs the model with torch's float32 matmul precision set to the Composer's matmul_precision (by default 'high',
        TF32 on Ampere and newer GPUs, in both modes; 'highest' in exact scVI mode), then restores the caller's setting.
        """
        self._check_model_is_ready()  # First: nothing below can succeed without a model
        if batch_size is None:
            batch_size = SCVI_INFERENCE_BATCH_SIZE if self.exact else DEFAULT_INFERENCE_BATCH_SIZE
        self._warn_untrained_model()
        self._check_mc_samples(mc_samples)
        memory_mode = self._get_inference_memory_mode(memory_mode)
        if adata is not None:
            # The query checks (type, genes, covariate columns) first, so a query that raises does not also warn below
            self._check_query_adata(adata, memory_mode)
            self._warn_unseen_sparse_categories(
                self._get_unseen_sparse_categories(adata),
                "their cells are encoded as zeros in every column of this covariate, i.e. as untreated; the latent "
                "representation does not use covariates, so it is not affected",
            )
            # E.g. the batch of a new dataset mapped onto a trained reference: the encoder sees the counts alone
            self._warn_unseen_categorical_values(
                self._get_unseen_categorical_values(self._get_query_obs(adata, memory_mode)),
                f"their cells are encoded as unlabeled ('{self.unlabeled}': zeros in every column of this covariate); the "
                "latent representation does not use covariates, so it is not affected",
            )

        adataset = self._get_adataset(adata, memory_mode, checked=True)
        adata_loader = DataLoader(
            adataset, batch_size=None, num_workers=self._get_num_workers(memory_mode, stacklevel=3),
            sampler=self._get_sampler(adataset, batch_size=batch_size, samples_per_class=None, shuffle=False, drop_last=False, memory_mode=memory_mode),
        )
        # Only the model's passes run matmuls; the checks and warnings above keep pointing at the user's call
        # Exact scVI mode also with scvi-tools' cuDNN settings, as its inference runs after training
        backend_settings = self._scvi_tools_backend_settings() if self.exact else nullcontext()
        with self._matmul_precision_scope(), backend_settings:
            latent_space = self.model.get_latent_representation(
                adata_loader, mc_samples=mc_samples,
            )
        print(f'Retrieving latent space with shape {latent_space.shape}', flush=True)

        return latent_space

    def _get_inference_memory_mode(self, memory_mode):
        """
        Return the memory mode to use for the memory_mode passed to get_latent_representation or get_counterfactual:
        None gives the Composer's memory mode, which was already resolved for this machine when the Composer was created or
        loaded; any other value is canonicalized and, without a CUDA GPU, falls back as at Composer creation (see
        _get_usable_memory_mode).
        """
        if memory_mode is None:
            return self.memory_mode
        # stacklevel=4 points the fallback warning at the user's call: user -> get_* -> this method -> helper
        return self._get_usable_memory_mode(self._canonical_memory_mode(memory_mode), stacklevel=4)

    def _check_model_is_ready(self):
        """
        Raise if this Composer has no model, so get_latent_representation and get_counterfactual fail before any feature
        initialization or dataset building. The model is None until prepare_model(), and Composer.load keeps it None for
        a Composer that was saved before training.
        """
        if self.model is None:
            raise ValueError(
                "This Composer has no model: train one with run_pipeline() (or initialize_features(), prepare_data(), "
                "prepare_model() and train()), or load a trained one with Composer.load(path, model_checkpoint_path=...)"
            )

    def _warn_untrained_model(self):
        """
        Warn if the model was built (prepare_model) but neither trained nor loaded, so its output comes from random
        weights. train() and load_model() (also through Composer.load with a checkpoint) set trained_model, and a
        Composer pickled after training keeps it. A checkpoint file holds only the weights and does not record whether
        they were trained, so weights loaded from any checkpoint count as trained, including model_epoch=-1.pt (the
        initial random weights saved with save_initial_weights or checkpoint_every_n_epochs).
        """
        if not self.trained_model:
            # stacklevel=3 points the warning at the user's call: user -> get_* -> this method
            warnings.warn(
                "This Composer's model was neither trained nor loaded, so its output comes from random weights: train it "
                "with train() (or run_pipeline()), or load trained weights with load_model(model_checkpoint_path) or "
                "Composer.load(path, model_checkpoint_path=...)",
                stacklevel=3)

    @staticmethod
    def _check_mc_samples(mc_samples):
        """Raise unless mc_samples is 0 (use each cell's posterior mean) or a positive number of posterior draws."""
        if mc_samples < 0:
            raise ValueError(f"mc_samples must be 0 (posterior mean) or a positive number of posterior draws, not {mc_samples}")

    def _get_unseen_sparse_categories(self, adata):
        """
        Return {category column: {unseen value: number of cells}} for the sparse continuous covariate category columns
        of adata.obs that have values not seen in training, which the SparseCPU dataset encodes as zeros (untreated).

        :raises ValueError: If adata.obs has no category column of sparse_continuous_covariate_keys.
        """
        unseen = {}
        for (category_column, _) in self.sparse_continuous_covariate_keys:
            # This runs before _get_adataset checks the query, so it raises the same missing-column error itself
            self._check_obs_has_column(adata, 'query', category_column, 'sparse_continuous_covariate_keys')
            _, encoding_dict = self.sparse_continuous_covariates_dict[category_column]
            unseen_values = get_unseen_values(adata.obs[category_column], list(encoding_dict))
            if unseen_values:
                unseen[category_column] = unseen_values
        return unseen

    @staticmethod
    def _format_unseen_values(column, unseen_values, argument='sparse_continuous_covariate_keys'):
        """
        Describe the unseen values of one column with their numbers of cells, values sorted by str(); argument names the
        Composer argument the column comes from.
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

    def _warn_unseen_sparse_categories(self, unseen, consequence):
        """Warn once per column of unseen (from _get_unseen_sparse_categories); consequence says what this means for the caller."""
        for column, unseen_values in unseen.items():
            warnings.warn(
                f"adata.obs {self._format_unseen_values(column, unseen_values)}: {consequence}",
                UserWarning, stacklevel=3,
            )

    def _categorical_argument(self, column):
        """The Composer argument a categorical covariate column comes from: batch_key in scVI mode for the batch."""
        return 'batch_key' if self.mode == 'scvi' and column == self.batch_key else 'categorical_covariate_keys'

    def _get_unseen_categorical_values(self, obs):
        """
        Return {column: {unseen value: number of cells}} for the categorical covariate columns of obs (in scVI mode also
        batch_key) holding values not seen in training, which the dataset encodes as the unlabeled value (zeros in
        every column of the covariate). Missing values are not counted: they are unlabeled anyway, and
        _warn_missing_categorical_covariate_values reports them.

        obs is what the query dataset will encode (from _get_query_obs, after _check_query_adata): in backed mode the obs
        stored in the file, not the in-memory adata.obs.

        :raises ValueError: If obs has no such column, which the query checks miss only when a backed query's column was
            added in memory but not written to its file.
        """
        unseen = {}
        for column in self.categorical_covariate_keys:
            if column not in obs.columns:
                raise ValueError(
                    f"The query's file has no column '{column}' in obs (which {self._categorical_argument(column)} "
                    f"names): backed mode reads obs from the file, so write the column to the file first"
                )
            values = obs[column]
            # Each distinct value is matched by its str(), as the encoding's labels are (categorical_labels); the
            # unlabeled value itself is a training label
            unseen_uniques = [value for value in values.dropna().unique() if str(value) not in self.obs_encoding_dict[column]]
            if unseen_uniques:
                n_cells = values.value_counts()
                unseen[column] = {value: int(n_cells[value]) for value in unseen_uniques}
        return unseen

    def _warn_unseen_categorical_values(self, unseen, consequence):
        """Warn once per column of unseen (from _get_unseen_categorical_values); consequence says what this means."""
        for column, unseen_values in unseen.items():
            warnings.warn(
                f"adata.obs {self._format_unseen_values(column, unseen_values, self._categorical_argument(column))}: "
                f"{consequence}",
                UserWarning, stacklevel=3,
            )

    def _check_unseen_categorical_values_not_used(self, unseen, covariates):
        """
        Raise if the counterfactual would decode cells with a categorical value not seen in training (unseen, from
        _get_unseen_categorical_values). The decoder would see those cells as unlabeled, not as their own category.

        This happens for each column that covariates leaves as it is: covariates=None, or a dict without that column.
        It does not happen with covariates='marginal' (which replaces every categorical covariate) or a dict that sets
        the column, since the cells' own values are then not used.
        """
        if covariates == 'marginal':
            replaced_columns = set(self.categorical_covariate_keys)
        else:
            replaced_columns = set(covariates) if isinstance(covariates, dict) else set()
        problems = []
        for column, unseen_values in unseen.items():
            if column in replaced_columns:
                continue
            problems.append(
                f"adata.obs {self._format_unseen_values(column, unseen_values, self._categorical_argument(column))}, "
                f"and covariates does not replace this covariate, so those cells would be decoded as unlabeled "
                f"('{self.unlabeled}'), not as their own category; pass covariates='marginal' or "
                f"{{'{column}': <a training label, or 'marginal'>}} to replace it, or relabel those cells"
            )
        if problems:
            raise ValueError('; '.join(problems))

    def get_counterfactual(
        self,
        adata=None,
        covariates: Union[Literal['marginal'], dict, None] = 'marginal',
        batch_size: int = 4096,
        memory_mode: Union[Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] | None] = None,
        mc_samples: int = 0,
    ):
        """
        Retrieve counterfactual representations of passed in data.
        This is useful for getting batch corrected counts, reconstructions, or simulating effects of alternate covariate values.
        Returns each cell's expected counts: the NB mean, times one minus the dropout probability for distribution='zinb'.

        :param adata: AnnData to retrieve counterfactual representations, which gives exactly its own cells. None (default)
            gives the cells of all training AnnDatas, concatenated in the order they were passed to the Composer, in any
            memory_mode. None is not available after Composer.save/load or on a copy of a Composer, which do not keep the
            training AnnDatas.
        :param covariates: 
            - marginal (default):
                Compute with categorical covariates averaged per covariate key and continuous covariates using original values
            - dict: {key: value | [value1, value2, ...] | 'marginal'}
                For a given categorical covariate key, there are three options:
                    - One value can be specified (treated as one-hot encoded where that value is set to 1, and all others set to 0).
                      The unlabeled value (e.g. 'Unknown') sets all values to 0, as for unlabeled cells in training.
                      A missing value (NaN, None, pd.NA) is not a label and raises: pass the unlabeled value instead.
                    - Multiple can be specified (each value specified set to 1/k, for k total specified, and all others set to 0).
                    - 'marginal', where every possible value is set to 1/n, for all n total possible covariate values for the given covariate.
                    Values are matched to the training labels as strings, so a column of integers, floats or bools can be
                    given 1, 1.0 or True as well as '1', '1.0' or 'True'.
                For a given continuous covariate key, one value can be specified to replace the original covariate value.
                For a given sparse continuous covariate key, dictionary of category:value mappings or None can be specified.
                    For each category, the corresponding value will be assigned to that category in the encoding.
                    If an empty dict or None is passed in, all values for the sparse continuous covariate key will be set to 0.
                    Example 1:
                        'drug': {'A': 0.05}, # Assigns value for one drug, other drugs set to 0
                    Example 2:
                        'drug': {'A': 0.05, 'B': 0.5}, # Assigns values for multiple drugs, unassigned are set to 0
                    Example 3:
                        'drug': {}, # Assigns 0.0s for all drugs
                    Example 4:
                        'drug': None, # Assigns 0.0s for all drugs
                    Sparse continuous covariate keys enable large datasets with sparsely encoded continuous covariates to save memory, such as if only one drug at a time is used per sample.
                    Query cells whose category was not seen in training must have that covariate replaced this way.
                If left unspecified, the original value of a covariate is used.
            - None:
                Use the actual covariates in the metadata, which provides a probabilistic reconstruction of the original data.
        :type covariates: Union[Literal['marginal'], dict, None]
        :param batch_size: Number of cells to compute at once
        :type batch_size: int
        :param memory_mode: Memory mode for sampler. Default (None) uses same memory mode as Composer. Without a CUDA GPU,
            'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' with a warning. 'GPU' and 'SparseGPU' use 0 DataLoader
            workers for this call, with a warning if the Composer has num_workers > 0.
        :type memory_mode: Union[Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] | None]
        :param mc_samples: 0 (default) decodes each cell's posterior mean, so counterfactuals are deterministic. A positive
            number averages the expected counts decoded from that many random draws from each cell's posterior (one draw
            for 1).
        :type mc_samples: int
        :raises ValueError: If covariates is not one of the above, or names a key that is not a covariate of this Composer,
            or gives a categorical value that is not a training label or is a missing value (NaN, None, pd.NA; pass the
            unlabeled value instead); if mc_samples is negative; if adata is None on a
            Composer rebuilt by Composer.load or copied, or has no cells; if a categorical covariate column of adata is
            missing; if a continuous covariate column is missing, not numeric or not finite; if a sparse continuous
            covariate column is missing, or its value column is not numeric or not finite; or if a sparse continuous
            covariate category column has values not seen in training and covariates keeps that covariate (None,
            'marginal', or a dict without that category column; a dict that replaces it only warns); or if a categorical
            covariate column has values not seen in training and covariates keeps that covariate (None, or a dict
            without that column; 'marginal' and a dict that replaces it only warn); or if the Composer has no model
            (model is None: prepare_model(), train() or Composer.load never built one).
        :raises NotImplementedError: In scVI mode (mode='scvi'), which has no counterfactuals yet.

        Warns (UserWarning) once per categorical covariate column of adata with missing values (NaN, None, pd.NA), which
        are encoded as the unlabeled value.

        Warns (UserWarning) if the model was neither trained nor loaded, since the counterfactuals then come from random
        weights.

        Runs the model with torch's float32 matmul precision set to the Composer's matmul_precision (by default 'high',
        TF32 on Ampere and newer GPUs, in both modes), then restores the caller's setting.
        """
        if self.mode == 'scvi':
            raise NotImplementedError(
                "get_counterfactual is not available in scVI mode yet: its model has no PIANO counterfactual decoding; "
                "use mode='piano' for counterfactuals"
            )
        self._check_model_is_ready()  # First: nothing below can succeed without a model
        self._warn_untrained_model()
        self._check_counterfactual_covariates(covariates)  # Before loading data, so typos fail fast
        self._check_mc_samples(mc_samples)
        memory_mode = self._get_inference_memory_mode(memory_mode)
        self._check_sparse_continuous_covariate_keys(memory_mode)  # The decoder needs the covariates the model was trained with
        if adata is not None:
            # The query checks (type, genes, covariate columns) first, so a query that raises does not also warn below
            self._check_query_adata(adata, memory_mode)
            unseen = self._get_unseen_sparse_categories(adata)
            unseen_categorical = self._get_unseen_categorical_values(self._get_query_obs(adata, memory_mode))
            # Both checks raise before any warning, and before the query dataset is built (e.g. copied to the GPU)
            self._check_unseen_sparse_categories_not_used(unseen, covariates)
            self._check_unseen_categorical_values_not_used(unseen_categorical, covariates)
            self._warn_unseen_sparse_categories(
                unseen, "their original category is replaced by the counterfactual values in covariates, so it is not used",
            )
            self._warn_unseen_categorical_values(
                unseen_categorical,
                "their original value is replaced by the counterfactual values in covariates, so it is not used",
            )

        adataset = self._get_adataset(adata, memory_mode, checked=True)
        adata_loader = DataLoader(
            adataset, batch_size=None, num_workers=self._get_num_workers(memory_mode, stacklevel=3),
            sampler=self._get_sampler(adataset, batch_size=batch_size, samples_per_class=None, shuffle=False, drop_last=False, memory_mode=memory_mode),
        )
        mask, counterfactuals = None, None  # Get reconstruction if covariates set to None
        if covariates == 'marginal':
            mask, counterfactuals = self.categorical_mask, self.counterfactual_covariates
        elif isinstance(covariates, dict):
            mask, counterfactuals = self._encode_counterfactual_covariates(covariates)
        # Only the model's passes run matmuls; the checks and warnings above keep pointing at the user's call
        with self._matmul_precision_scope():
            counterfactual_counts = self.model.get_counterfactuals(
                adata_loader, mask=mask, counterfactuals=counterfactuals, mc_samples=mc_samples,
            )
        print(f'Retrieving counterfactual gene counts with shape {counterfactual_counts.shape}', flush=True)

        return counterfactual_counts

    def _check_unseen_sparse_categories_not_used(self, unseen, covariates):
        """
        Raise if a column of unseen (from _get_unseen_sparse_categories) keeps the cells' original covariate: covariates
        is None, 'marginal' (which averages categorical covariates only) or a dict without that column, as in
        _encode_counterfactual_covariates. Those cells would be decoded as untreated.
        """
        # Only a dict naming the category column replaces it; None and 'marginal' keep every sparse covariate
        replaced_columns = covariates.keys() if isinstance(covariates, dict) else ()
        problems = []
        for column, unseen_values in unseen.items():
            if column in replaced_columns:
                continue
            problems.append(
                f"adata.obs {self._format_unseen_values(column, unseen_values)}, and covariates does not replace this "
                f"covariate, so those cells would be encoded as zeros in every column of it, i.e. as untreated; pass "
                f"covariates={{'{column}': {{category: value}}}} or {{'{column}': {{}}}} to replace it, or drop or "
                f"relabel those cells"
            )
        if problems:
            raise ValueError('; '.join(problems))

    def _check_counterfactual_covariates(self, covariates):
        """
        Raise if covariates is not 'marginal', None or a dict, since anything else used to return a reconstruction silently.
        """
        if isinstance(covariates, dict):
            self._check_counterfactual_covariate_keys(covariates)
            self._check_counterfactual_categorical_values_not_missing(covariates)
        elif not (covariates is None or (isinstance(covariates, str) and covariates == 'marginal')):
            raise ValueError(
                f"covariates must be 'marginal', None or a dict mapping covariate keys to values, got {covariates!r}"
            )

    def _check_counterfactual_covariate_keys(self, covariates_dict):
        """
        Raise if a key of covariates_dict is not a covariate of this Composer, since unknown keys used to be ignored silently.
        Sparse continuous covariates are keyed by their category column; their value column is not a valid key.
        """
        category_columns = [category_column for (category_column, _) in self.sparse_continuous_covariate_keys]
        valid_keys = list(self.categorical_covariate_keys) + list(self.continuous_covariate_keys) + category_columns
        for (category_column, value_column) in self.sparse_continuous_covariate_keys:
            if value_column in covariates_dict and value_column not in valid_keys:
                raise ValueError(
                    f"'{value_column}' is the value column of sparse continuous covariate '{category_column}'; "
                    f"give counterfactual values as {{'{category_column}': {{category: value}}}}"
                )
        unknown_keys = [key for key in covariates_dict if key not in valid_keys]
        if unknown_keys:
            raise ValueError(f"Unknown covariate keys {unknown_keys} in covariates; valid keys are {valid_keys}")

    def _check_counterfactual_categorical_values_not_missing(self, covariates_dict):
        """
        Raise if a categorical covariate in covariates_dict is given a missing value (NaN, None, pd.NA), alone or in a
        list. Missing values are not labels: they used to be matched as the strings 'nan' or 'None' (or fail with a bare
        TypeError for pd.NA), so the user is told to pass the unlabeled value to mean 'no label'.
        """
        for key in self.categorical_covariate_keys:
            if key not in covariates_dict:
                continue
            value = covariates_dict[key]
            # Treat one value as a list of one, as _encode_counterfactual_categorical does
            if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
                values = list(value)
            else:
                values = [value]
            # pd.isna is only asked about scalars, since it is elementwise for arrays
            if any(pd.api.types.is_scalar(v) and pd.isna(v) for v in values):
                raise ValueError(
                    f"Missing value in covariates for categorical covariate '{key}' (got {value!r}): missing values are "
                    f"not labels; pass the unlabeled value '{self.unlabeled}' to mean 'no label'"
                )

    def _encode_counterfactual_covariates(self, covariates_dict):
        """
        This function creates a mask, which is multiplied with the original covariates to select which original values to keep.
        The counterfactual covariates matrix is added to the masked original covariates to produce the final covariates matrix.
        Covariate keys not specified in the covariates_dict are not updated, in which case the original covariate values are used.
            I.e., covariates_used = original_covariates * mask + counterfactual_covariates * (1 - mask)
            Note: the current implementation sets counterfactual_covariates that are NOT changed to 0s, so multiplying by (1 - mask) is a no-op.

        For a given categorical covariate key, there are three options supported:
            - One value can be specified (treated as one-hot encoded where that value is set to 1, and all others set to 0).
              The unlabeled value (e.g. 'Unknown') sets all values to 0, as for unlabeled cells in training.
            - Multiple can be specified (each value specified set to 1/k, for k total specified, and all others set to 0).
            - 'marginal', where every possible value is set to 1/n, for all n total possible covariate values for the given covariate.
        For a given continuous covariate key, one value can be specified to replace the original covariate value.
        For a given sparse continuous covariate key, dictionary of category:value mappings or None can be specified.
            For each category, the corresponding value will be assigned to that category in the encoding.
            If an empty dict or None is passed in, all values for the sparse continuous covariate key will be set to 0.
            Example 1:
                'drug': {'A': 0.05}, # Assigns value for one drug, other drugs set to 0
            Example 2:
                'drug': {'A': 0.05, 'B': 0.5}, # Assigns values for multiple drugs, unassigned are set to 0
            Example 3:
                'drug': {}, # Assigns 0.0s for all drugs
            Example 4:
                'drug': None, # Assigns 0.0s for all drugs
            Sparse continuous covariate keys enable large datasets with sparsely encoded continuous covariates to save memory, such as if only one drug at a time is used per sample.
        """
        mask_blocks = []
        counterfactual_blocks = []

        # Create blocks for each categorical key
        for key in self.categorical_covariate_keys:
            n_categories = max(self.obs_encoding_dict[key].values()) + 1
            mask_block = np.ones(n_categories, dtype=np.float32)  # Ones due to default of keeping original value when multiplying by mask
            replacement_block = np.zeros(n_categories, dtype=np.float32)  # Zeros due to default addition to original after masking

            if key in covariates_dict:  # Update with counterfactual covariate values iff specified in covariates_dict
                mask_block[:] = 0.0  # Mask out original covariate values if replacing with counterfactuals
                replacement_block = self._encode_counterfactual_categorical(key, covariates_dict[key])

            mask_blocks.append(mask_block)
            counterfactual_blocks.append(replacement_block)

        # Create blocks for each continuous key
        for key in self.continuous_covariate_keys:
            mask_block = np.ones(1, dtype=np.float32)  # Ones due to default of keeping original value when multiplying by mask
            replacement_block = np.zeros(1, dtype=np.float32)  # Zeros due to default addition to original after masking

            if key in covariates_dict:  # Update with counterfactual covariate values iff specified in covariates_dict
                mask_block[0] = 0.0
                replacement_block[0] = covariates_dict[key]

            mask_blocks.append(mask_block)
            counterfactual_blocks.append(replacement_block)

        # Create blocks for each sparse continuous key
        for (category_column, value_column) in self.sparse_continuous_covariate_keys:
            # Implementation details: self.sparse_continuous_covariate_keys is a list of pairs (category column, value column); the dict maps the category column to (n_categories, encoding_dict)
            n_categories, encoding_dict = self.sparse_continuous_covariates_dict[category_column]
            mask_block = np.ones(n_categories, dtype=np.float32)
            replacement_block = np.zeros(n_categories, dtype=np.float32)

            if category_column in covariates_dict:  # Update with counterfactual covariate values iff specified in covariates_dict
                values_dict = covariates_dict[category_column]
                mask_block[:] = 0.0  # Mask out original covariate values if replacing with counterfactuals

                # Update counterfactual covariate block based on input value(s)
                if values_dict is None:
                    values_dict = {}
                for category in values_dict:
                    if category not in encoding_dict:
                        raise ValueError(
                            f"No encoding for sparse continuous covariate '{category}' found! Please ensure this sparse continuous covariate was encoded during training."
                        )
                    try:
                        value = float(values_dict[category])
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"Value for category '{category}' in '{category_column}' must be numeric, got {values_dict[category]}"
                        )
                    replacement_block[encoding_dict[category]] = value  # Replace original value with counterfactual
            mask_blocks.append(mask_block)
            counterfactual_blocks.append(replacement_block)

        # A model without covariates has no blocks: an empty mask and counterfactuals, as covariates='marginal' gives it
        # (np.concatenate refuses an empty list)
        empty = np.zeros(0, dtype=np.float32)
        mask = np.concatenate([empty, *mask_blocks])
        counterfactuals = np.concatenate([empty, *counterfactual_blocks])
        assert mask.shape[0] == self.n_total_covariate_dims
        assert counterfactuals.shape[0] == self.n_total_covariate_dims

        return mask, counterfactuals

    def _encode_counterfactual_categorical(self, key, value):
        """
        Encode the counterfactual value(s) of one categorical covariate as the block of covariate values used in its place.
        One value is one-hot encoded; k values are each set to 1/k; 'marginal' sets all n values to 1/n.
        The unlabeled value (e.g. 'Unknown') is encoded as all zeros, as unlabeled cells are in training.
        Values are matched to the training labels by str(value), as the labels were built, so 1, 1.0 or True match
        the labels '1', '1.0' or 'True'.
        """
        encoding_dict = self.obs_encoding_dict[key]
        n_categories = max(encoding_dict.values()) + 1
        if value == 'marginal':
            return np.full(n_categories, 1.0 / n_categories, dtype=np.float32)  # Marginalize over all n possible values

        # Treat one value as a list of one, so both share the encoding below
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            values = value
        else:
            values = [value]
        # Training labels are stored as str(value) (encode_categorical_covariates), so match values by the same string;
        # remove duplicates after the conversion (e.g. 1 and '1'), preserving order
        labels = list(dict.fromkeys(str(v) for v in values))
        k = len(labels)
        assert k > 0, f"ERROR: Cannot specify empty list of categorical covariates for covariate: {key}"

        replacement_block = np.zeros(n_categories, dtype=np.float32)
        for label in labels:
            if label not in encoding_dict:
                valid_labels = sorted(name for name, code in encoding_dict.items() if code >= 0)
                raise ValueError(
                    f"Invalid value '{label}' for covariate '{key}': use one of the training labels {valid_labels}, "
                    f"a list of them, or 'marginal'"
                )
            if encoding_dict[label] < 0:
                continue  # The unlabeled value (encoded -1) is all zeros, as for unlabeled cells in training
            replacement_block[encoding_dict[label]] = 1.0 / k  # Marginalize over k specified values (one-hot if k = 1)

        return replacement_block

    def set_determinism(self, deterministic: bool = None, random_seed: int = None):
        if random_seed is None:
            random_seed = self.random_seed
        else:
            self.random_seed = random_seed
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)
            torch.cuda.manual_seed_all(random_seed)

        if deterministic is None:
            deterministic = self.deterministic
        else:
            self.deterministic = deterministic

        if not deterministic:
            # These settings are process-wide, so turn off what an earlier deterministic Composer turned on
            torch.backends.cudnn.deterministic = False
            torch.use_deterministic_algorithms(False)
            return None, None

        # Deterministic cuBLAS matrix products need a fixed workspace size, set by an environment variable
        # (https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility); without it, deterministic training on a
        # GPU fails at the first matrix product. Set it unless the user chose a value. torch reads it only once, at the first
        # GPU matrix product in the process (checked with torch 2.7.1), so this works when the Composer is created before
        # any GPU work, as in a usual script, and is too late if the process already ran GPU matrix products
        if 'CUBLAS_WORKSPACE_CONFIG' not in os.environ:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
            print("Note: deterministic=True sets the environment variable CUBLAS_WORKSPACE_CONFIG=':4096:8', which deterministic GPU training needs (set it yourself to choose another value)", flush=True)
            if torch.cuda.is_initialized():
                warnings.warn("CUDA is already in use in this process: if it already ran GPU matrix products, deterministic GPU training fails; set CUBLAS_WORKSPACE_CONFIG=':4096:8' before starting Python, or use deterministic=False")

        # Use deterministic algorithms
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

        # Deterministic workers
        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % 2 ** 32
            np.random.seed(worker_seed)
            random.seed(worker_seed)
        dataloader_generator = torch.Generator()
        if random_seed is not None:
            dataloader_generator.manual_seed(random_seed)

        return seed_worker, dataloader_generator

    # ======================
    # Plumbing: Internal API
    # ======================
    def _check_query_has_model_genes(self, adata):
        """Raise a ValueError if query AnnData adata is missing some of the model's genes (var_names)."""
        missing = self.var_names.difference(adata.var_names)
        if len(missing) > 0:
            raise ValueError(
                f"adata query is missing {len(missing)} of the {len(self.var_names)} selected genes, e.g. "
                f"{list(missing[:5])}: a query must have all of the model's genes (Composer.var_names)"
            )

    def _is_sharing_counts(self, adata):
        """
        Return True if the Composer can use the counts of training AnnData adata as they are instead of copying them:
        an in-memory AnnData (not backed, not a view), unless copy_adata is True. Its genes are always the training genes,
        in the same order (the Composer trains on all of them).
        """
        # A view re-slices its parent on every read and follows edits to it, so it is copied (materialized)
        return not (self.copy_adata or self.memory_mode == 'backed' or adata.is_view)

    def _build_training_adata(self, adata, layer):
        """
        Return the Composer's own AnnData for in-memory training AnnData adata, with only X, obs and var. X holds adata's
        counts (adata.X, or adata.layers[layer] if layer is not None): shared with adata if _is_sharing_counts, else copied.
        """
        # Each dataset stores its own copy of the counts (to_stored_dense, to_stored_csr), so training never changes them
        counts = _get_counts_matrix(adata, layer)
        X = counts if self._is_sharing_counts(adata) else counts.copy()
        # obs and var are always the Composer's own: SparseCPU datasets read obs on every batch, so caller edits must not reach them
        return ad.AnnData(X=X, obs=adata.obs.copy(), var=adata.var.copy())

    def _set_training_adatas(self, adatas, layer):
        """
        Set the training AnnDatas from adatas: as given in backed mode, else the Composer's own in-memory AnnDatas
        (_build_training_adata), their counts read from layer (None: X). Any prepared training dataset is then stale, so
        prepared_data becomes False and train() prepares the data again.
        """
        self.prepared_data = False
        if self.memory_mode == 'backed':
            self.adata = list(adatas)
            return
        self.adata = [self._build_training_adata(adata, layer) for adata in adatas]
        self._holds_own_training_adatas = True

    def _check_training_adatas_for_trained_model(self, adatas):
        """
        Raise a ValueError unless adatas can be the training AnnDatas of a Composer loaded with Composer.load (for the
        model classes' load()): the query checks (memory mode, counts, layer, the model's genes, covariate columns). The
        encodings stay the saved ones, so the creation checks that build them (every categorical covariate has labels)
        are not run; _check_training_labels checks the labels before training.
        """
        for index, adata in enumerate(adatas):
            if isinstance(adata, ad.AnnData):
                self._check_adata_memory_mode_for_trained_model(adata, index)
            self._check_query_adata(adata, self.memory_mode)

    def _check_adata_memory_mode_for_trained_model(self, adata, index):
        """
        Raise a ValueError if the memory mode the Composer was saved in cannot use adata, with the fix for loading:
        backed mode needs a backed AnnData, the other modes an in-memory one.
        """
        if self.memory_mode == 'backed' and not adata.isbacked:
            raise ValueError(f"adata {index} is in memory, but the model was saved in memory_mode='backed', which "
                             "reads the counts from the file: read it with ad.read_h5ad(path, backed='r')")
        if self.memory_mode != 'backed' and adata.isbacked:
            raise ValueError(f"adata {index} keeps its counts on disk, but the model was saved in "
                             f"memory_mode='{self.memory_mode}': load it into memory first (adata.to_memory())")

    def _check_training_labels(self):
        """
        Raise a ValueError if a categorical covariate column of the training AnnDatas holds labels the model was not
        trained on (possible after the model classes' load() sets new training AnnDatas: the saved encoding would train
        them as unlabeled) or, with exact=True, missing labels (as at creation). Cheap, so the model classes run it
        before every train().
        """
        for index, adata in enumerate(self.adata):
            for column, n_cells in self._get_unseen_categorical_values(adata.obs).items():
                raise ValueError(f"adata {index}.obs['{column}'] has labels the model was not trained on (cells per "
                                 f"label: {n_cells}). The model keeps the categories it was trained on, so training "
                                 "cannot learn new ones: train a new model on all cells, or leave those cells out")
            if self.exact:
                self._check_exact_categorical_labels(adata)

    def initialize_features(self):
        """
        Fix the training genes, all genes of the training AnnDatas (the same in each, checked at creation), set the
        training AnnDatas (_set_training_adatas), and encode the covariates.
        """
        print(f'Preparing data with all {self.adata[0].n_vars} genes of the training data')
        # A copy in the first AnnData's gene order, which saving the model needs (var_names.to_series()); backed datasets
        # read these genes in this order (BackedAnnDataset.set_var_subset)
        self.var_names = self.adata[0].var_names.copy()
        # The caller's AnnDatas hold the counts in the layer; the Composer's own, from an earlier call, in X
        self._set_training_adatas(self.adata, None if self._holds_own_training_adatas else self.layer)
        self.input_size = len(self.var_names)

        # Encode covariates
        obs_list = [_.obs for _ in self.adata]
        # exact scVI mode numbers the categories as scvi-tools does (pandas' category order), on its single AnnData
        encode = encode_categorical_covariates_as_pandas if self.exact else encode_categorical_covariates
        self.counterfactual_categorical_covariates, self.obs_encoding_dict, self.obs_decoding_dict = encode(obs_list, self.categorical_covariate_keys, self.unlabeled)
        self.sparse_continuous_covariates_dict = encode_sparse_continuous_covariates(obs_list, self.sparse_continuous_covariate_keys)

        # Save number of covariate dimensions
        self.n_categorical_covariate_dims = int(np.sum([max(self.obs_encoding_dict[_].values()) + 1 for _ in self.categorical_covariate_keys]))
        self.n_continuous_covariate_dims = len(self.continuous_covariate_keys)
        # Implementation details: self.sparse_continuous_covariate_keys is a list of pairs (category column, value column); the dict maps the category column to (n_categories, encoding_dict)
        self.n_sparse_continuous_covariate_dims = int(np.sum([self.sparse_continuous_covariates_dict[_[0]][0] for _ in self.sparse_continuous_covariate_keys]))
        self.n_total_covariate_dims = int(self.n_categorical_covariate_dims + self.n_continuous_covariate_dims + self.n_sparse_continuous_covariate_dims)

        # Save counterfactual covariates
        self.counterfactual_covariates = np.pad(self.counterfactual_categorical_covariates, (0, self.n_continuous_covariate_dims + self.n_sparse_continuous_covariate_dims))  # Padding ensures the dimensions are the same, with zeros for the continuous covariates
        self.categorical_mask = np.concatenate([
            np.zeros(self.n_categorical_covariate_dims, dtype=np.float32),        # Replace these by setting mask values to 0
            np.ones(self.n_continuous_covariate_dims, dtype=np.float32),          # Keep these by setting mask values to 1
            np.ones(self.n_sparse_continuous_covariate_dims, dtype=np.float32)    # Keep these by setting mask values to 1
        ])  # Implementation details: covariates_used = original_covariates * mask + replacement * (1 - mask), so categoricals mask values are zeros for replacing the originals
        self.initialized_features = True
        print(f"Encoding covariates with: {self.obs_encoding_dict, self.sparse_continuous_covariates_dict}")

        return self.initialized_features

    def prepare_data(self):
        if not self.initialized_features:
            print("Warning: Features not initialized. Calling self.initialize_features()")
            self.initialize_features()

        print(f'Preparing training data using {len(self.adata)} adatas: {self.adata}', flush=True)
        self.train_adataset = self._build_training_adataset(self.memory_mode)
        self.prepared_data = True

        return self.train_adataset

    def prepare_model(self, **model_kwargs):
        """
        Build the model and put it on the Composer's device (self.device), so inference works before training too.
        Keyword arguments override the Composer's own model kwargs (self.model_kwargs), so prepare_model() with no
        arguments builds the model the Composer was configured with. The model's sizes come from initialize_features
        (called here if needed); the training data need not be prepared (train() prepares them if needed).

        With a random_seed, the initial weights come from torch's CPU generator seeded with random_seed in a forked RNG,
        so they do not depend on earlier random draws and the caller's torch RNG state is left unchanged. With
        random_seed=None, the model is built from the caller's torch RNG. In exact scVI mode, the generator's state after
        building the model is kept: training goes on from it, as scvi-tools' training goes on from its seeded generator.
        """
        if not self.initialized_features:
            print("Warning: Features not initialized. Calling self.initialize_features()")
            self.initialize_features()

        # Start from the Composer's model kwargs, updated by the keyword arguments
        model_kwargs = {**self.model_kwargs, **model_kwargs}

        # Only NB and ZINB have a model
        match self.distribution:
            case 'nb' | 'zinb':
                pass
            case _:
                raise NotImplementedError('ERROR: Only NB and ZINB distributions are currently supported.')
        # The mode's model factory draws the initial weights from torch's current RNG; its spec draws nothing
        spec = self._get_model_spec(model_kwargs)
        build_model = MODE_PRESETS[self.mode].build_model
        if self.random_seed is None:
            self.model = build_model(spec)
        else:
            # Parameters are created on the CPU and moved to the device below, so only the CPU generator is seeded;
            # devices=[] leaves the CUDA generators out of the fork (and avoids fork_rng's warning on several GPUs).
            # The generator's own manual_seed is used, as torch.manual_seed would also reseed every CUDA generator
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.random_seed)
                self.model = build_model(spec)
                if self.exact:
                    # A numpy copy, which a Composer pickle may hold (see _COMPOSER_PICKLE_GLOBALS)
                    self.exact_training_rng_state = torch.random.default_generator.get_state().numpy()
        # The weights are built on the CPU above and moved afterwards, so they do not depend on the device
        self._move_model_to_device(self.device)
        print(
            f'Preparing model with input size: {self.input_size}, distribution: {self.distribution}, '
            f'categorical_covariate_keys: {self.categorical_covariate_keys}, continuous_covariate_keys: {self.continuous_covariate_keys}, '
            f'adversarial: {model_kwargs["adversarial"]}'
        )
        self.prepared_model = True
        self.trained_model = False  # The new model has random weights until train() or load_model()

        return self.model

    def _get_model_spec(self, model_kwargs):
        """The ModelSpec of the encoded training data (initialize_features) and the given model kwargs."""
        return ModelSpec(
            input_size=self.input_size,
            n_categories=tuple(int(max(self.obs_encoding_dict[key].values())) + 1 for key in self.categorical_covariate_keys),
            n_continuous_covariate_dims=self.n_continuous_covariate_dims,
            n_sparse_continuous_covariate_dims=self.n_sparse_continuous_covariate_dims,
            model_kwargs=model_kwargs,
            parameterization=self.parameterization,
            dispersion=self.dispersion,
            has_batch_column=self.mode == 'scvi' and self.batch_key is not None,  # PIANO mode has no batch block
            exact=self.exact,
        )

    def configure_training(
        self, *, max_epochs=_NOT_GIVEN, batch_size=_NOT_GIVEN, lr=_NOT_GIVEN, weight_decay=_NOT_GIVEN,
        min_kld_weight=_NOT_GIVEN, max_kld_weight=_NOT_GIVEN, n_annealing_epochs=_NOT_GIVEN,
        n_adv_annealing_epochs=_NOT_GIVEN, early_stopping=_NOT_GIVEN, patience=_NOT_GIVEN, min_delta=_NOT_GIVEN,
        memory_mode=_NOT_GIVEN, device=_NOT_GIVEN, outdir=_NOT_GIVEN, checkpoint_epochs=_NOT_GIVEN,
        train_size=_NOT_GIVEN,
    ):
        """
        Change training settings after the Composer was created. Each has the meaning of the Composer argument of the
        same name; device is the device to train on, as Composer.load takes it.

        - Only the settings given change: one left out keeps its current value. None is a value only for outdir (no
          files), checkpoint_epochs (no epoch checkpoints) and train_size (scVI's default split, the default); for the
          others it raises a ValueError. No other setting returns to its default, and scVI mode's number of epochs is
          not recomputed for the training cells.
        - Each setting is checked as at creation, with the creation error messages, together with the current values of
          the others: e.g. checkpoint_epochs against max_epochs and outdir, n_adv_annealing_epochs and train_size
          against the mode (scVI mode has no adversary; PIANO mode has no split), batch_size against the number of cells
          and drop_last, scVI mode's split by train_size for its minibatches and its validation cells for early_stopping
          and checkpoint_epochs, memory_mode against the training AnnDatas, layer, num_workers and sparse continuous
          covariates. batch_size, early_stopping, checkpoint_epochs, memory_mode and train_size are checked against the
          training AnnDatas, so on a Composer without them (loaded by Composer.load, or a copy) they raise a
          ValueError.
        - Everything is checked before anything changes, so a call that raises leaves the Composer as it was.
        - memory_mode is taken in any case and, without a CUDA GPU, a GPU memory mode falls back to the CPU one with a
          warning, as at creation. It cannot change after prepare_data() (which built the training data in the old memory
          mode), nor to or from 'backed' after initialize_features() (which kept other AnnDatas for backed mode).
        - device: a CUDA device without a GPU falls back to the CPU, with a warning, as in Composer.load; a CUDA index
          this machine does not have raises a ValueError. A built model moves to the new device, also after
          prepare_data() (a GPU memory mode keeps its data on the GPU and moves each batch to the device). With
          compile_model, a move to the CPU needs a C++ compiler, as at creation.
        - Nothing is reseeded and no random state changes: exact scVI mode still trains from the random state of
          prepare_model(). The Composer's record of its creation arguments keeps the values given at creation.
        """
        # The settings given, by name: locals() holds only the arguments here
        given = {name: value for name, value in locals().items() if name != 'self' and value is not _NOT_GIVEN}
        self._check_training_settings_have_values(given)
        self._check_has_training_adatas_for(given)
        # stacklevel=3 points a fallback warning at the user's configure_training(...): user -> configure_training -> helper
        if 'memory_mode' in given:
            given['memory_mode'] = self._get_usable_memory_mode(self._canonical_memory_mode(given['memory_mode']), stacklevel=3)
        if 'device' in given:
            given['device'] = self._get_usable_device(given['device'], stacklevel=3)
        # The merged settings: the current values, updated by those given
        settings = {**{name: getattr(self, name) for name in CONFIGURABLE_TRAINING_SETTINGS}, **given}

        # Check everything on the merged settings before anything changes; checkpoint_epochs comes back as a list of
        # ints, train_size as a float or None
        self._check_training_settings_order(settings)
        settings['checkpoint_epochs'] = self._check_checkpoint_epochs(settings['checkpoint_epochs'], settings['max_epochs'])
        settings['train_size'] = self._get_training_plan().canonicalize_train_size(settings['train_size'])
        self._check_training_settings(settings)
        if self.adata is not None:
            self._check_training_settings_against_data(settings)

        self._apply_training_settings(settings)

    @staticmethod
    def _check_training_settings_have_values(given):
        """Raise if a setting given to configure_training is None but needs a value (all but NONE_ACCEPTING_TRAINING_SETTINGS)."""
        for name, value in given.items():
            if value is None and name not in NONE_ACCEPTING_TRAINING_SETTINGS:
                raise ValueError(
                    f"{name}=None is not a value: configure_training changes only the settings given, so leave {name} out "
                    "to keep its current value, or give a value"
                )

    def _check_has_training_adatas_for(self, given):
        """Raise if settings given to configure_training are checked against the training AnnDatas, which this Composer lacks."""
        data_checked = [name for name in DATA_CHECKED_TRAINING_SETTINGS if name in given]
        if self.adata is None and data_checked:
            raise ValueError(
                f"This Composer holds no training AnnData (Composer.save/load and copies of a Composer do not keep it), "
                f"against which configure_training checks {_join_as_prose_list(data_checked)}: set them on a Composer "
                "created with the training AnnDatas"
            )

    def _check_training_settings_order(self, settings):
        """
        Raise if the merged settings change the memory mode after a pipeline step that fixed it: the training dataset
        (prepare_data) is built in one memory mode, and initialize_features keeps other AnnDatas for backed mode than for
        the in-memory ones. The device may change at any time: training moves each batch to the device.
        """
        new_memory_mode = settings['memory_mode']
        if new_memory_mode != self.memory_mode and self._has_training_dataset():
            raise ValueError(
                f"memory_mode cannot change after prepare_data(), which built the training data in "
                f"memory_mode='{self.memory_mode}': call configure_training(memory_mode=...) before prepare_data() and "
                "train()"
            )
        if new_memory_mode != self.memory_mode and 'backed' in (new_memory_mode, self.memory_mode) and self.initialized_features:
            raise ValueError(
                f"memory_mode cannot change to or from 'backed' after initialize_features(), which kept the AnnDatas for "
                f"memory_mode='{self.memory_mode}': call configure_training(memory_mode=...) before initialize_features()"
            )

    def _check_training_settings(self, settings):
        """
        Run the creation checks that read the merged settings of configure_training but not the training AnnDatas.
        scVI mode's fixed settings (SCVI_MODE_FIXED_SETTINGS) and exact scVI mode's settings are none of them, so their
        checks are not run again.
        """
        self._check_max_epochs(settings['max_epochs'])
        self._check_annealing_epochs('n_annealing_epochs', settings['n_annealing_epochs'])
        # scVI mode keeps None, so only a value given raises there
        self._get_training_plan().check_n_adv_annealing_epochs(settings['n_adv_annealing_epochs'])
        self._check_cuda_device_exists(settings['device'])
        self._check_checkpoint_options_have_outdir(
            settings['outdir'], self.save_initial_weights, self.checkpoint_every_n_epochs, settings['checkpoint_epochs'])
        self._check_layer_memory_mode(settings['memory_mode'])
        self._check_sparse_continuous_covariate_keys(settings['memory_mode'])
        self._check_num_workers(self.num_workers, settings['memory_mode'])
        # As at creation without a GPU: compiling the training step on the CPU needs a C++ compiler
        if self.compile_model and torch.device(settings['device']).type == 'cpu' and torch.device(self.device).type != 'cpu':
            self._check_cpp_compiler()

    def _check_training_settings_against_data(self, settings):
        """Run the creation checks that read the merged settings of configure_training and the training AnnDatas."""
        n_cells = sum(adata.n_obs for adata in self.adata)
        self._check_epoch_has_batches(settings['batch_size'], settings['train_size'])
        self._get_training_plan().check_last_training_batch(
            n_cells, settings['train_size'], settings['batch_size'], self.drop_last)
        self._get_training_plan().check_validation_cells(
            n_cells, settings['train_size'], settings['batch_size'], self.drop_last, settings['early_stopping'],
            settings['checkpoint_epochs'],
        )
        for index, adata in enumerate(self.adata):
            self._check_adata_memory_mode(adata, index, settings['memory_mode'])

    def _apply_training_settings(self, settings):
        """Set the checked settings of configure_training, moving a built model to a new device."""
        changes_memory_mode = settings['memory_mode'] != self.memory_mode
        # The model first, so a move that fails sets no setting
        if self._is_other_device(settings['device']) and self.model is not None:
            self._move_model_to_device(settings['device'])
        for name, value in settings.items():
            setattr(self, name, value)
        # The dataset builder follows the memory mode, as after Composer.load (every dataset build sets it anyway)
        if changes_memory_mode:
            self._set_adataset_builder()

    @staticmethod
    def _check_cuda_device_exists(device):
        """Raise if device is a CUDA device with an index this machine does not have (e.g. 'cuda:7' with one GPU)."""
        device = torch.device(device)
        n_gpus = torch.cuda.device_count()
        if device.type == 'cuda' and device.index is not None and device.index >= n_gpus:
            raise ValueError(
                f"device='{device}' does not exist: this machine has {n_gpus} CUDA GPU(s), cuda:0 to cuda:{n_gpus - 1}: "
                "pass one of them, or device='cuda' for the current one"
            )

    def _has_training_dataset(self):
        """Return True if prepare_data built the training dataset (a loaded or copied Composer has none)."""
        return self.train_adataset is not None

    def _is_other_device(self, device):
        """Return True if device is another device than the Composer's ('cuda' and the current 'cuda:<index>' are the same)."""
        return self._canonicalize_device(device) != self._canonicalize_device(self.device)

    def deepcopy_model(self):
        assert self.prepared_model

        return copy.deepcopy(self.model)

    def train(self, early_stopping_metric='ref'):
        """
        Train the model. Runs with torch's float32 matmul precision set to the Composer's matmul_precision (by default
        'high', TF32 on Ampere and newer GPUs, in both modes; 'highest' in exact scVI mode), so the train step is also
        compiled with it, then restores the caller's setting, also on an exception. early_stopping_metric (PIANO mode) is
        the training loss that early stopping monitors; scVI mode monitors the validation ELBO, as scVI does, so it must
        keep the default there.
        """
        with self._matmul_precision_scope():
            return self._get_training_plan().train(self, early_stopping_metric)

    def _prepare_for_training(self):
        """
        Call prepare_data() if the data are not prepared yet (prepare_model() does not), then prepare_model() if the model
        is not built yet, in the order of run_pipeline.
        """
        if not self.prepared_data:
            print("Warning: Data not prepared. Calling self.prepare_data()")
            self.prepare_data()
        if not self.prepared_model:
            print("Warning: Model not initialized. Calling self.prepare_model(**self.model_kwargs)")
            self.prepare_model(**self.model_kwargs)

    def _initialize_training(self):
        """PIANO mode's training loader and optimizer; return the optimizer and the batches and cells per epoch (PianoTrainingPlan._initialize_training)."""
        return PianoTrainingPlan._initialize_training(self)

    def _make_checkpoint_dir(self):
        """
        Create the checkpoint folder, outdir/checkpoints (outdir itself for the model classes, see
        _checkpoint_subfolder); with outdir=None, none (checkpoint_path stays None).
        """
        if not self._has_outdir():
            self.checkpoint_path = None
            return
        if self._checkpoint_subfolder is None:
            self.checkpoint_path = self.outdir
        else:
            self.checkpoint_path = f'{self.outdir}/{self._checkpoint_subfolder}'
        os.makedirs(f'{self.checkpoint_path}', exist_ok=True)

    def _has_outdir(self):
        """Return True if the Composer has an outdir for training's files (outdir/checkpoints); outdir=None writes none."""
        return self.outdir is not None

    def _save_initial_weights(self):
        """Save the weights before training (model_epoch=-1.pt) if save_initial_weights or epoch checkpoints are on."""
        nvtx.range_push("Save model weights")
        if self.save_initial_weights or self.checkpoint_every_n_epochs is not None:
            torch.save(self.model.state_dict(), f'{self.checkpoint_path}/model_epoch=-1.pt')
            print(f'Model saved at {self.checkpoint_path}/model_epoch=-1.pt', flush=True)
        nvtx.range_pop()  # "Save model weights"

    # ======================
    # scVI mode training
    # ======================
    def _train_scvi(self):
        """Train in scVI mode (ScviTrainingPlan._train_epochs): called by ScviTrainingPlan.train, inside its random state and backend settings."""
        return ScviTrainingPlan._train_epochs(self)

    def _record_history(self, metrics):
        """Append an epoch's metrics (name: value) to self.history, which holds a list of per-epoch values per name."""
        for name, value in metrics.items():
            self.history.setdefault(name, []).append(value)

    @contextmanager
    def _scvi_tools_backend_settings(self):
        """
        Exact scVI mode: inside the with block, torch's cuDNN and determinism settings are those scvi-tools trains with
        (cudnn.deterministic and cudnn.benchmark on, no torch.use_deterministic_algorithms), whatever deterministic is;
        the caller's settings are restored on exit. They are process-wide, so other threads see them during the block.
        """
        caller_settings = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
                           torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, True
        torch.use_deterministic_algorithms(False)
        try:
            yield
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = caller_settings[:2]
            torch.use_deterministic_algorithms(caller_settings[2], warn_only=caller_settings[3])

    def _get_subset_loader(self, indices, shuffle, drop_last, worker_init_fn, generator):
        """DataLoader over the given cells of the training dataset, in minibatches of batch_size."""
        subset = SubsetAnnDataset(self.train_adataset, indices, device=self._get_sampler_device(self.memory_mode))
        return DataLoader(
            subset, batch_size=None, num_workers=self.num_workers,
            sampler=self._get_sampler(subset, batch_size=self.batch_size, samples_per_class=None, shuffle=shuffle, drop_last=drop_last, memory_mode=self.memory_mode),
            worker_init_fn=worker_init_fn,
            generator=generator,
            persistent_workers=self.num_workers > 0,
            pin_memory=(self.memory_mode not in ('GPU', 'SparseGPU')),  # speeds up host to device copy
        )

    def _get_exact_subset_loader(self, indices, shuffle, drop_last):
        """
        DataLoader over the given cells of the training dataset in minibatches of batch_size, drawing its random numbers
        as scvi-tools' loaders do: each iteration draws the loader's base seed from torch's CPU generator, then, when
        shuffling, torch's RandomSampler draws its own seed from it and permutes the cells with a generator of that seed.
        So the loader has no generator of its own, and no persistent workers (which would draw the base seed only once).
        """
        subset = SubsetAnnDataset(self.train_adataset, indices, device=self._get_sampler_device(self.memory_mode))
        order = RandomSampler(subset) if shuffle else SequentialSampler(subset)
        return DataLoader(
            subset, batch_size=None, num_workers=self.num_workers,
            sampler=BatchSampler(order, batch_size=self.batch_size, drop_last=drop_last),
            persistent_workers=False,
            pin_memory=(self.memory_mode not in ('GPU', 'SparseGPU')),  # speeds up host to device copy
        )

    def _scvi_optimizer(self):
        """scVI's optimizer for the model (ScviTrainingPlan._build_optimizer)."""
        return ScviTrainingPlan._build_optimizer(self)

    def _train_scvi_epoch(self, train_step, optimizer, train_loader, kld_weight, epoch_idx):
        """
        Train one epoch; return its training metrics, as scvi-tools names them (scvi_mode.ScviEpochMetrics).
        Raises RuntimeError if they are not finite, since training would then go on with broken weights.
        """
        metrics = ScviEpochMetrics(self.device)
        for batch in tqdm(train_loader, desc=f"{self._get_epoch_label(epoch_idx)}: ", unit="batch", total=len(train_loader),
                          disable=not self._show_progress_bar):
            batch = batch.to(device=self.device, non_blocking=True)  # For non-GPU memory modes
            metrics.add(train_step(self.model, optimizer, batch, kld_weight=kld_weight, adv_weight=None), batch.shape[0])
        means = metrics.compute('train', n_cells=len(self.train_indices))
        if not all(math.isfinite(v) for v in means.values()):
            raise RuntimeError(
                f"Training diverged in epoch {epoch_idx}: the loss is not finite ({means}). Check that counts are finite, "
                "or lower lr"
            )
        return means

    def _scvi_validation_metrics(self, validation_loader, kld_weight, keep_random_state=False):
        """
        The validation metrics, as scvi-tools names them (scvi_mode.ScviEpochMetrics), in eval mode: among them the
        validation ELBO that scVI's early stopping monitors, the mean reconstruction loss plus the mean (unweighted) KL
        divergence. kld_weight is that of the last training step, as in scvi-tools: it only enters validation_loss.
        With keep_random_state, the random numbers it draws (posterior samples, the loader's seed) come from a copy of
        the random state, so training afterwards draws the same numbers as without this call.
        """
        if keep_random_state:
            # The CPU's and this CUDA device's global generators, and the loader's own generator (deterministic=True)
            cuda_devices = [torch.device(self.device)] if torch.device(self.device).type == 'cuda' else []
            generator_state = validation_loader.generator.get_state() if validation_loader.generator is not None else None
            with torch.random.fork_rng(devices=cuda_devices):
                metrics = self._scvi_validation_metrics(validation_loader, kld_weight)
            if generator_state is not None:
                validation_loader.generator.set_state(generator_state)
            return metrics

        self.model.eval()
        metrics = ScviEpochMetrics(self.device)
        with torch.no_grad():
            for batch in validation_loader:
                batch = batch.to(device=self.device, non_blocking=True)
                metrics.add(self.model.training_step(batch, kld_weight, adv_weight=None), batch.shape[0])
        self.model.train()
        return metrics.compute('validation', n_cells=len(self.validation_indices))

    def _compile_train_step(self, training_metric='total', dynamic=None):
        nvtx.range_push("Compile train step")

        def train_step(model, optimizer, batch, kld_weight, adv_weight, training_metric=training_metric):
            # Forward pass
            losses_dict = model.training_step(batch, kld_weight, adv_weight)
            total_ = losses_dict[training_metric]

            # Backward pass
            optimizer.zero_grad(set_to_none=True)  # Should already be default but make explicit
            total_.backward()
            optimizer.step()

            metrics = {k: v.detach() for k, v in losses_dict.items()}  # Detaches from compute graph
            return metrics

        if self.compile_model:
            mode = TORCH_COMPILE_MODES[torch.device(self.device).type]
            compiled_train_step = torch.compile(train_step, mode=mode, dynamic=dynamic)  # , fullgraph=True)
            print(f"Compiling the training step (torch.compile mode '{mode}'), in the first epoch", flush=True)
        else:
            compiled_train_step = train_step
            print('Compilation turned off (compile_model=False)', flush=True)

        nvtx.range_pop()  # "Compile train step"

        return compiled_train_step

    def _print_epoch_losses(self, epoch_losses, kld_weight, adv_weight, flush=False):
        nvtx.range_push("Print epoch losses")
        msg = 'Epoch ' + self._format_epoch_losses(epoch_losses, kld_weight, adv_weight)
        print(msg, flush=flush)
        nvtx.range_pop()  # "Print epoch losses"

        return msg

    def _format_epoch_losses(self, epoch_losses, kld_weight, adv_weight):
        """PIANO mode's epoch losses and weights, as both its printed line and the model classes' line show them."""
        fields = ', '.join(f"{k.capitalize()}: {epoch_losses[k]:.3f}" for k in self.LOSS_KEYS)
        return f"{fields}, KLD weight: {kld_weight:.6f}, ADV weight: {adv_weight:.6f}"

    def _get_epoch_label(self, epoch_idx):
        """
        The epoch's label in progress bars: "Epoch n/N", counted from 1 while a model class writes its epoch lines (as
        they are), else from 0, as the plain Composer always has.
        """
        epoch_number = epoch_idx if self._epoch_line_file is None else epoch_idx + 1
        return f"Epoch {epoch_number}/{self.max_epochs}"

    def _write_epoch_line(self, epoch_idx, fields, epoch_start):
        """
        Write the model classes' line of the epoch to _epoch_line_file, if set: "Epoch n/N: " (n counted from 1, N the
        maximum number of epochs), the fields (the epoch's losses, formatted by the caller first, which waits for the
        GPU) and the seconds since epoch_start (a time.perf_counter() value). Flushed, so it shows at once in logs.
        """
        if self._epoch_line_file is None:
            return
        seconds = time.perf_counter() - epoch_start
        print(f"{self._get_epoch_label(epoch_idx)}: {fields}, Time: {seconds:.1f} s", file=self._epoch_line_file,
              flush=True)

    def _save_model_checkpoint(self, epoch_idx):
        nvtx.range_push("Possibly saving model checkpoint")
        if self.checkpoint_every_n_epochs is not None and (epoch_idx + 1) % self.checkpoint_every_n_epochs == 0:
            torch.save(self.model.state_dict(), f'{self.checkpoint_path}/model_epoch={epoch_idx}.pt')
        # checkpoint_epochs counts epochs trained (1-based), unlike the 0-based epoch index of model_epoch=<idx>.pt
        n_epochs_trained = epoch_idx + 1
        if self.checkpoint_epochs is not None and n_epochs_trained in self.checkpoint_epochs:
            torch.save(self.model.state_dict(), f'{self.checkpoint_path}/model_epochs={n_epochs_trained}.pt')
            print(f'Model after {n_epochs_trained} epochs saved to {self.checkpoint_path}/model_epochs={n_epochs_trained}.pt', flush=True)
        nvtx.range_pop()  # "Possibly saving model checkpoint"

    def _save_last_model(self, epoch_idx):
        """
        Save the weights of the last epoch trained (after early stopping too) to model_last.pt, whatever the options: in
        PIANO mode the final model is the best epoch, which can be an earlier one. Weights only, as load_model reads them.
        Nothing with outdir=None.
        """
        if not self._has_outdir():
            return
        torch.save(self.model.state_dict(), f'{self.checkpoint_path}/model_last.pt')
        # Counted in epochs trained (1-based), as model_epochs=<N>.pt and best_epoch are
        print(f'Model of the last epoch, after {epoch_idx + 1} epochs, saved to {self.checkpoint_path}/model_last.pt', flush=True)

    def _warn_unsaved_checkpoint_epochs(self, n_epochs_trained, stacklevel):
        """
        Warn about the checkpoint_epochs that training did not reach, so had no weights to save: training stopped early,
        or max_epochs was lowered by setting the attribute directly (configure_training refuses that).
        """
        if self.checkpoint_epochs is None:
            return
        unsaved = sorted(epoch for epoch in self.checkpoint_epochs if epoch > n_epochs_trained)
        if not unsaved:
            return
        if n_epochs_trained < self.max_epochs:
            reason = f"training stopped after {n_epochs_trained} epochs (early stopping)"
        else:
            reason = f"training ran only max_epochs={self.max_epochs} epochs"
        warnings.warn(
            f"checkpoint_epochs {unsaved} were not saved: {reason}. The last epoch's weights are in "
            f"{self.checkpoint_path}/model_last.pt",
            UserWarning, stacklevel=stacklevel,
        )

    def _save_best_model(self, best_model_weights):
        """
        With checkpoint_epochs, save the weights of the best epoch (self.best_epoch, a number of epochs trained) to
        model_best.pt: in PIANO mode by the early stopping metric, in scVI mode by the validation ELBO.
        """
        if self.checkpoint_epochs is None:
            return
        # Only in scVI mode, when the validation ELBO was not finite in any epoch (in PIANO mode no finite loss raises in
        # _save_trained_model first). Training itself worked and its model is saved, so warn rather than fail the run
        if best_model_weights is None:
            warnings.warn(
                "model_best.pt was not saved: the validation ELBO was not finite (NaN or infinite) in any epoch, so there "
                f"is no best epoch (best_epoch stays None). The last epoch's weights are in {self.checkpoint_path}/model_last.pt",
                # stacklevel=6 points the warning at the user's train(): user -> Composer.train -> ScviTrainingPlan.train ->
                # Composer._train_scvi -> ScviTrainingPlan._train_epochs -> this
                UserWarning, stacklevel=6,
            )
            return
        torch.save(best_model_weights, f'{self.checkpoint_path}/model_best.pt')
        print(f'Best model, after {self.best_epoch} epochs, saved to {self.checkpoint_path}/model_best.pt', flush=True)

    def _early_stopping(self, n_epochs_no_improvement, curr_loss, prev_loss):
        nvtx.range_push("Checking for early stopping")
        if not self.early_stopping:
            return False

        trigger_early_stopping = False
        curr_delta = prev_loss - curr_loss
        if curr_delta >= self.min_delta:
            print(f'Epoch improvement of {curr_delta:.3f} >= min_delta of {self.min_delta:.3f}')
            prev_loss.fill_(curr_loss)
            n_epochs_no_improvement.zero_()
        else:
            n_epochs_no_improvement.fill_(n_epochs_no_improvement + 1)
            if n_epochs_no_improvement >= self.patience:
                print(f'No improvement in the last {self.patience} epochs. Early stopping')
                trigger_early_stopping = True
        nvtx.range_pop()  # "Checking for early stopping"

        return trigger_early_stopping

    def _save_trained_model(self, best_model_weights, best_epoch=None):
        # No best weights means no epoch had a finite loss (max_epochs < 1 is rejected when the Composer is created); saving
        # None would only fail when it is loaded
        if best_model_weights is None:
            raise RuntimeError(
                "Training has no best model to save: the loss was not finite (NaN or infinite) in any epoch. "
                "Check that counts and covariates are finite, or lower lr if training diverged"
            )
        nvtx.range_push("Save model and var_names")
        # With outdir=None the weights and var_names stay in the Composer only
        if self._has_outdir():
            self._save_trained_model_files(best_model_weights, best_epoch)

        # Use the best weights from here on too, so results in this session match the saved checkpoint (with an outdir)
        self.model.load_state_dict(best_model_weights)
        self.trained_model = True
        nvtx.range_pop()  # "Save model and var_names"

    def _save_trained_model_files(self, best_model_weights, best_epoch):
        """Write var_names.csv and the final model's weights (model_checkpoint.pt) to the checkpoint folder."""
        self.var_names.to_series().to_csv(
            f'{self.checkpoint_path}/var_names.csv',
            index=False,
            header=False,
        )
        torch.save(best_model_weights, f'{self.checkpoint_path}/model_checkpoint.pt')
        if best_epoch is not None:
            print(f'Best model at epoch {best_epoch} saved to {self.checkpoint_path}/model_checkpoint.pt', flush=True)

    # ======================
    # Internal utilities
    # ======================
    def _get_adataset(
        self,
        adata=None,
        memory_mode: Union[Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] | None] = None,
        checked: bool = False,
    ):
        """
        Dataset over adata (the training data if None) in memory_mode. checked=True skips the query checks, which the
        caller has already run with _check_query_adata.
        """
        if not self.initialized_features:
            print("Warning: Features not initialized. Calling self.initialize_features()")
            self.initialize_features()

        if memory_mode is None:
            memory_mode = self.memory_mode
        if adata is None:
            return self._get_training_adataset(memory_mode)

        if not checked:
            self._check_query_adata(adata, memory_mode)
        # After the checks, so a query that raises does not also warn
        self._warn_missing_categorical_covariate_values(adata, 'query')

        # Update memory mode
        prev_memory_mode = self.memory_mode
        self._set_adataset_builder(memory_mode)

        # Update data
        # The builder binds the Composer's stratify_column for training; queries override it with None, since only
        # training samples by class, and a query may lack the column or hold NaN in it
        if memory_mode != 'backed':
            if self.layer is not None:
                # The builders read counts from X: an AnnData whose X is the query's layer, not copied (the builders copy
                # it). obs and var stay the caller's, as for a query without a layer: the query dataset lives only for this call
                adata = ad.AnnData(X=_get_counts_matrix(adata, self.layer), obs=adata.obs, var=adata.var)
            if not (len(adata.var_names) == len(self.var_names) and (adata.var_names == self.var_names).all()):
                # _adataset_builder copies X (the query's layer, if any), so passing in a subset view is necessary and sufficient
                # stacklevel=3 points the warning at the user's call: user -> get_* -> this method
                warnings.warn("adata has other genes than the model's, or another order: only the model's genes "
                              "(var_names), in its order, are used", stacklevel=3)
                adata = adata[:, self.var_names]
            adataset = self._adataset_builder(adata, stratify_column=None)
        else:
            adataset = self._adataset_builder(adata, stratify_column=None)
            adataset.set_var_subset(self.var_names)

        # Reset memory mode
        self._set_adataset_builder(prev_memory_mode)

        return adataset

    def _check_query_adata(self, adata, memory_mode):
        """
        Check a query adata with the same checks as training data, for memory_mode (already resolved), before any
        dataset is built or any state changes.
        """
        self._check_layer_memory_mode(memory_mode)  # First: a backed query cannot read the layer, whatever adata is
        self._check_adata(adata, 'query', memory_mode)
        # The query must have every training gene, checked here so the message is the same in every memory mode
        # (backed's BackedAnnDataset.set_var_subset stays as a fallback for the dataset used on its own)
        self._check_query_has_model_genes(adata)
        # Also for get_latent_representation, which does not use covariates: the user is responsible for valid data
        self._check_categorical_covariates(adata, 'query')
        self._check_continuous_covariates(adata, 'query')
        # Every cell, also those whose category was not seen in training, so one rule covers training and query data
        # (how unseen categories are treated is a separate question)
        self._check_sparse_continuous_covariates(adata, 'query')

    @staticmethod
    def _get_query_obs(adata, memory_mode):
        """
        The obs a query dataset for adata will encode, without building the dataset: in backed mode the obs stored in
        adata's file (BackedAnnDataset reopens the file, so in-memory changes to adata.obs are not used), else adata.obs.
        """
        if memory_mode != 'backed':
            return adata.obs
        return _read_stored_obs(backed_h5ad_path(adata))

    def _get_training_adataset(
        self,
        memory_mode: Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'],
    ):
        """
        Dataset over all training AnnDatas, in the order passed, for memory_mode. The training dataset is reused in the
        training memory mode; another memory mode builds a new dataset on each call rather than storing a second copy.
        """
        self._check_training_adata_kept()
        if self.train_adataset is not None and memory_mode == self.memory_mode:
            print(f"Loading train adataset")
            return self.train_adataset

        # Only the memory mode is checked again: the counts were checked when the Composer was created
        for index, adata in enumerate(self.adata):
            self._check_adata_memory_mode(adata, index, memory_mode)
        return self._build_training_adataset(memory_mode)

    def _check_training_adata_kept(self):
        """Raise if this Composer has no training AnnDatas, so that adata=None has no cells to use."""
        # __init__ always sets a non-empty list of AnnDatas; _state_without_data drops it when a Composer is pickled
        # (Composer.save) or copied (copy.copy, copy.deepcopy), so None means this Composer was rebuilt from one of those
        if self.adata is None:
            raise ValueError(
                "This Composer holds no training AnnData: Composer.save/load and copies of a Composer do not keep it; "
                "pass adata to get_latent_representation / get_counterfactual"
            )

    def _build_training_adataset(
        self,
        memory_mode: Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'],
    ):
        """
        Build one dataset over all training AnnDatas (self.adata), in the order passed, using memory_mode. The dataset
        builder is set for memory_mode only while building, and the Composer's builder is restored afterwards.
        """
        prev_memory_mode = self.memory_mode
        self._set_adataset_builder(memory_mode)

        # One dataset per training AnnData; backed datasets read only the training genes
        train_adatasets = []
        for adata in self.adata:
            adataset = self._adataset_builder(adata)
            if memory_mode == 'backed':
                adataset.set_var_subset(var_subset=self.var_names)
            train_adatasets.append(adataset)

        # Reset memory mode
        self._set_adataset_builder(prev_memory_mode)

        if len(train_adatasets) > 1:
            return ConcatAnnDataset(train_adatasets)
        return train_adatasets[0]

    def _get_num_workers(self, memory_mode: Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'], stacklevel: int) -> int:
        """
        Get the number of DataLoader workers for an inference loader over a dataset in memory_mode.

        In a GPU memory mode this is 0, with a warning if the Composer has num_workers > 0; the Composer's num_workers is
        not changed, so later queries in a CPU memory mode still use the workers.

        :param memory_mode: The memory mode the dataset actually uses (after any CPU fallback).
        :param stacklevel: Passed to warnings.warn, so the warning points at the user's call.
        :return: 0 in a GPU memory mode, otherwise the Composer's num_workers.
        """
        # GPU and SparseGPU datasets hold CUDA tensors, which forked worker processes cannot use
        if memory_mode in ('GPU', 'SparseGPU') and self.num_workers > 0:
            warnings.warn(
                f"memory_mode='{memory_mode}' holds the data on the GPU, which worker processes cannot use: using "
                f"num_workers=0 for this call instead of num_workers={self.num_workers}",
                UserWarning, stacklevel=stacklevel,
            )
            return 0
        return self.num_workers

    def _get_sampler(
        self,
        adataset,
        batch_size: int = 128,
        samples_per_class = None,
        shuffle: bool = False,
        drop_last: bool = False,
        memory_mode: Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] = None,
    ):
        if memory_mode is None:
            memory_mode = self.memory_mode
        return TensorBatchSampler(
            adataset,
            batch_size=batch_size,
            device=self._get_sampler_device(memory_mode),
            shuffle=shuffle,
            drop_last=drop_last,
            samples_per_class=samples_per_class,
        )

    @staticmethod
    def _get_sampler_device(memory_mode):
        """Device of the minibatch indices: the GPU in the GPU memory modes when one is available, else the CPU."""
        return 'cuda' if memory_mode in ("GPU", "SparseGPU") and torch.cuda.is_available() else 'cpu'

    def _get_warmup(
        self,
        epoch, batch_idx=0, n_batches=1,
        min_weight=0, max_weight=1.0, n_annealing_epochs=400,
    ):
        """PIANO mode's KL or adversary weight at a minibatch of an epoch (PianoTrainingPlan._get_warmup)."""
        return PianoTrainingPlan._get_warmup(epoch, batch_idx, n_batches, min_weight, max_weight, n_annealing_epochs)

    def _set_adataset_builder(
        self,
        memory_mode: Union[Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] | None] = None,
    ):
        """
        Parameters
        ----------
        memory_mode : Union[Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] | None], optional
            If None, uses self.memory mode (by default)

        Raises
        ------
        NotImplementedError
            Only supports GPU, SparseGPU, 'SparseCPU', CPU, and backed memory modes
        """

        if memory_mode is None:
            memory_mode = self.memory_mode

        adataset_kwargs = dict(
            memory_mode=memory_mode,
            unlabeled=self.unlabeled,  # The datasets otherwise default to 'Unknown'
            categorical_covariate_keys=self.categorical_covariate_keys,
            continuous_covariate_keys=self.continuous_covariate_keys,
            obs_encoding_dict=self.obs_encoding_dict,
            obs_decoding_dict=self.obs_decoding_dict,
            stratify_column=self.stratify_column,
        )

        match memory_mode:
            case 'GPU' | 'CPU':
                self._adataset_builder = partial(AnnDataset, **adataset_kwargs)
            case 'SparseGPU':
                self._adataset_builder = partial(SparseGPUAnnDataset, **adataset_kwargs)
            case 'SparseCPU':
                adataset_kwargs['sparse_continuous_covariate_keys'] = self.sparse_continuous_covariate_keys
                adataset_kwargs['sparse_continuous_covariates_dict'] = self.sparse_continuous_covariates_dict
                self._adataset_builder = partial(SparseCPUAnnDataset, **adataset_kwargs)
            case 'backed':
                self._adataset_builder = partial(BackedAnnDataset, **adataset_kwargs)
            case _:
                raise NotImplementedError('Only GPU, SparseGPU, SparseCPU, CPU, and backed modes are supported')
