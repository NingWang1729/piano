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
import os
import pickle
import time
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass, fields
from functools import partial
from typing import Callable, Iterable, Literal, NamedTuple, Union, List

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torch.cuda import nvtx
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm

from piano._warnings import warn
from piano.models.base_models import Etude, EtudeMuTheta
from piano.models.scvi_models import EtudeSCVI, ExactEtudeSCVI
from piano.utils.covariates import encode_categorical_covariates, encode_categorical_covariates_as_pandas, encode_sparse_continuous_covariates
from piano.utils.data import AnnDataset, SparseGPUAnnDataset, SparseCPUAnnDataset, BackedAnnDataset, ConcatAnnDataset, SubsetAnnDataset, TensorBatchSampler
from piano.core.adata_checks import (
    categorical_argument, check_adata_memory_mode, check_exact_categorical_labels, check_is_anndata, check_one_adata,
    check_query_adata, check_settings_fit_cells, check_training_adatas, class_sizes, format_unseen_values, query_obs,
    unseen_categorical_values, unseen_sparse_categories, warn_missing_categorical_values,
    warn_unseen_categorical_values, warn_unseen_sparse_categories,
)
from piano.core.config import (
    LOSS_KEYS, Config, build_config, canonical_memory_mode, check_sparse_continuous_covariate_keys, variant_name,
    warn_creation_notes,
)
# Re-exported for users, who import these from here (public names of piano.utils.composer in piano 0.2)
from piano.core.config import MATMUL_PRECISIONS, MODES, PIANO_DEFAULTS  # noqa: F401
from piano.core.devices import (
    LOAD_MEMORY_MODE_FALLBACK_WARNING, MEMORY_MODE_FALLBACK_WARNING, TORCH_COMPILE_MODES, available_device,
    available_memory_mode, canonical_device, check_cpp_compiler, check_cuda_device_exists, default_device,
    has_cpu_fallback, inference_num_workers, sampler_device,
)
from piano.core.random_state import loader_generator, seed_everything, seed_worker, seeded_cpu_generator
from piano.core.torch_settings import matmul_precision, scvi_tools_backend_settings, set_deterministic
from piano.utils.scvi_mode import SCVI_INFERENCE_BATCH_SIZE, ScviEpochMetrics
from piano.utils.training_plans import ExactScviTrainingPlan, PianoTrainingPlan, ScviTrainingPlan
from piano.utils.preprocessing import _get_counts_matrix

# Gene selection arguments the Composer had until piano 0.2: it now trains on all genes given, and passing any of them
# raises a ValueError (_check_no_removed_gene_arguments)
REMOVED_GENE_ARGUMENTS = ('n_top_genes', 'geneset_path', 'hvg_batch_key', 'flavor')


# Cells per minibatch of get_latent_representation, unless given (exact scVI mode: scvi_mode.SCVI_INFERENCE_BATCH_SIZE)
DEFAULT_INFERENCE_BATCH_SIZE = 4096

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
    ('piano.models.scvi_models', 'EtudeSCVI'), ('piano.models.scvi_models', 'ExactEtudeSCVI'),
    ('piano.utils.composer', 'Composer'),
    # The Composer's settings (Composer._config)
    ('piano.core.config', 'Config'), ('piano.core.config', 'ModelConfig'), ('piano.core.config', 'DataConfig'),
    ('piano.core.config', 'TrainingConfig'), ('piano.core.config', 'OutputConfig'),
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
    # The device a Composer without a model will build it on (Composer._requested_device, a torch.device)
    ('torch', 'device'),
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

# The settings of configure_training for which None is a value: outdir=None writes no files, checkpoint_epochs=None
# saves no epoch checkpoints, train_size=None is scVI's default split
NONE_ACCEPTING_TRAINING_SETTINGS = ('outdir', 'checkpoint_epochs', 'train_size')
# CONFIGURE_TRAINING_SETTINGS, the names configure_training takes, is derived from its signature below the class

# Settings fixed at creation, which an attribute write refuses: mode and exact choose the network, the defaults and the
# training plan, and batch_key (scVI mode's first categorical covariate) the covariates the features are encoded with
CREATION_ONLY_SETTINGS = ('mode', 'exact', 'batch_key')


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
    # The parameterization is checked at Composer creation, so the lookup finds its model
    models = {'ksi-psi': Etude, 'mu-theta': EtudeMuTheta}
    return models[spec.parameterization](**model_kwargs)


def build_etude_scvi(spec):
    """
    EtudeSCVI (ExactEtudeSCVI in exact scVI mode) for the encoded categorical covariates (the batch first, then the
    others; without a batch column one batch for all cells and the others alone), the continuous covariates (raw values,
    as scvi-tools), the distribution and the dispersion.
    """
    model_kwargs = spec.model_kwargs
    if spec.has_batch_column:
        n_batch, n_cats_per_cov = spec.n_categories[0], spec.n_categories[1:]
    else:
        n_batch, n_cats_per_cov = 1, spec.n_categories
    # Exact scVI mode's module keeps scvi-tools' random draws and order of operations
    model_class = ExactEtudeSCVI if spec.exact else EtudeSCVI
    return model_class(
        spec.input_size, n_batch, n_cats_per_cov, n_hidden=model_kwargs['n_hidden'],
        latent_size=model_kwargs['latent_size'], n_layers=model_kwargs['n_layers'], dropout_rate=model_kwargs['dropout_rate'],
        distribution=model_kwargs['distribution'], n_continuous_cov=spec.n_continuous_covariate_dims,
        dispersion=spec.dispersion, has_batch_column=spec.has_batch_column,
    )


class ModePreset(NamedTuple):
    """What a mode builds: build_model(spec) returns a new model, its initial weights drawn from torch's current RNG."""
    build_model: Callable[[ModelSpec], torch.nn.Module]


# Each mode's preset, by the canonical mode name. A Composer stores only that name (Composer.mode) and looks its preset up
# when it builds the model, so a Composer pickle holds no factory (see _COMPOSER_PICKLE_GLOBALS)
MODE_PRESETS = {
    'piano': ModePreset(build_model=build_etude),
    'scvi': ModePreset(build_model=build_etude_scvi),
}

# Each variant's training plan (a class of piano.utils.training_plans, which holds no state), by variant name
# (piano.core.config.variant_name). A Composer looks its plan up from its settings when it trains, so a Composer pickle
# holds no plan
TRAINING_PLANS = {
    'piano-ksi-psi': PianoTrainingPlan,
    'piano-mu-theta': PianoTrainingPlan,
    'scvi': ScviTrainingPlan,
    'scvi-exact': ExactScviTrainingPlan,
}

# Each variant's extra AnnData checks (piano.core.adata_checks), by variant name; a variant not listed has none. Exact
# scVI mode needs one training AnnData and a label in every cell at creation (ADATA_CHECKS), and a label in every cell
# of the training AnnDatas before each training of the model classes (TRAINING_LABEL_CHECKS)
ADATA_CHECKS = {'scvi-exact': (check_one_adata, check_exact_categorical_labels)}
TRAINING_LABEL_CHECKS = {'scvi-exact': (check_exact_categorical_labels,)}


class _Encodings(NamedTuple):
    """
    The training encodings the AnnData checks read (piano.core.adata_checks): categorical (the Composer's
    obs_encoding_dict) and sparse (its sparse_continuous_covariates_dict).
    """
    categorical: dict
    sparse: dict


class Composer():
    # Private output settings of the model classes (piano.model): the folder under outdir that training writes its
    # files to (None: outdir itself, their checkpoint_dir), whether each epoch shows a progress bar over its minibatches
    # (their show_minibatch_progress), and the file each epoch's line goes to in the model classes' form,
    # "Epoch n/N: <losses>, Time: <seconds> s" (_write_epoch_line). With None, a plain Composer's default, no such line
    # is written and the progress bars count epochs from 0, as before; the model classes set a file only during
    # train() and remove it afterwards, so it never reaches a pickle
    _checkpoint_subfolder = 'checkpoints'
    _show_progress_bar = True
    _epoch_line_file = None
    # The losses of PIANO mode's training epochs, which early stopping can monitor
    LOSS_KEYS = LOSS_KEYS

    # Settings are read and written as attributes (composer.lr, composer.lr = 1e-3): properties over the Config,
    # added below the class (_add_setting_properties); a write is checked as configure_training checks it
    @property
    def categorical_covariate_keys(self):
        """The categorical covariates the model sees, in order: in scVI mode the batch (batch_key) first. Read-only."""
        return list(self._config.categorical_covariate_keys)

    @categorical_covariate_keys.setter
    def categorical_covariate_keys(self, value):
        _raise_fixed_at_creation('categorical_covariate_keys')

    @property
    def model_kwargs(self):
        """
        The model's settings (n_hidden, ..., distribution): a read-only mapping, not a dict (copy it with dict()).
        Change them by setting the attributes (pianist.n_hidden = 128), or for one model with prepare_model(**kwargs).
        """
        return self._config.model_kwargs

    # ======================
    # Construction & I/O
    # ======================
    def __init__(
        self,

        # Training data: AnnData objects (read with read_h5ad(path, backed='r') for memory_mode='backed'). adata.X (or the
        # layer given by layer) holds raw counts, which must be finite and non-negative: in-memory counts are checked here,
        # backed counts are not (see piano.core.adata_checks)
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
        # Every setting by name, as configure_training collects its arguments. Must come first: locals() holds only the
        # arguments here. The removed gene arguments are taken out and checked first
        settings = {name: value for name, value in locals().items() if name not in ('self', 'adata')}
        _check_no_removed_gene_arguments({name: settings.pop(name) for name in REMOVED_GENE_ARGUMENTS})
        adatas = self._get_adata_list(adata)
        # The memory mode this machine can use: without a CUDA GPU, a GPU memory mode falls back with a warning, before
        # the settings are checked (num_workers is checked against the memory mode used)
        memory_mode = available_memory_mode(canonical_memory_mode(memory_mode), MEMORY_MODE_FALLBACK_WARNING)
        # Every setting, checked by value alone, with the mode's defaults for those left as None. The creation notes
        # are warned after the AnnData checks below, so a creation that fails a data check does not warn first
        self._config, notes = build_config(sum(one.n_obs for one in adatas), **{**settings, 'memory_mode': memory_mode})
        # The device prepare_model() builds the model on, as given (available_device), so creation does not
        # initialize CUDA
        self._request_device(available_device(default_device()))
        # Without a GPU training runs on the CPU, so compiling it needs a C++ compiler
        if self.compile_model and self._requested_device.type == 'cpu':
            check_cpp_compiler()
        self._init_pipeline_flags()
        check_training_adatas(adatas, self._config, ADATA_CHECKS.get(variant_name(self._config.model), ()))
        self._init_data_config(adatas)
        self._init_results()
        warn_creation_notes(notes)
        self._check_settings_fit_cells(self._config)
        self.set_determinism()

    def _get_training_plan(self):
        """The training plan of the Composer's variant (TRAINING_PLANS), looked up rather than stored."""
        return TRAINING_PLANS[variant_name(self._config.model)]

    @staticmethod
    def _get_adata_list(adata):
        """The training AnnDatas as a list, raising unless adata is an AnnData or a non-empty list (or tuple) of them."""
        adatas = list(adata) if isinstance(adata, (list, tuple)) else [adata]
        assert len(adatas) > 0, 'adata must be an AnnData or non-empty list of AnnDatas'
        for index, one in enumerate(adatas):
            check_is_anndata(one, index)
        return adatas

    def _init_pipeline_flags(self):
        self.initialized_features = False
        self.prepared_data = False
        self.prepared_model = False
        self.trained_model = False

    def _init_data_config(self, adatas):
        """Set the training AnnDatas (already checked) and empty encodings."""
        self.adata = adatas
        # The caller's AnnDatas, until initialize_features replaces them by the Composer's own (counts in X)
        self._holds_own_training_adatas = False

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

    def _init_results(self):
        """Set what building and training the model fill in: none yet."""
        self.model = None
        self.var_names = None  # Set by initialize_features
        self.checkpoint_path = None
        self.best_epoch = None  # Set by training: the best epoch, as a number of epochs trained (1-based)
        # Set by training in scVI mode: each epoch's metrics as scvi-tools' model.history_ names them, {name: [value per
        # epoch]} (Python floats holding float32 values); the validation metrics only when the validation set was scored
        self.history = None

    def _check_settings_fit_cells(self, config):
        """
        Raise if the training settings of config do not fit the training AnnDatas' cells (check_settings_fit_cells). Run
        at creation, at every change of settings while the AnnDatas are held, and when training starts.
        """
        n_cells = sum(adata.n_obs for adata in self.adata)
        # Classes are counted only for stratified sampling, the only reader of their sizes
        sizes = None
        if config.data.samples_per_class is not None:
            sizes = class_sizes(self.adata, config.data.stratify_column)
        check_settings_fit_cells(config, n_cells, sizes)

    def _get_encodings(self):
        """The Composer's training encodings (from initialize_features) as the AnnData checks read them."""
        return _Encodings(categorical=self.obs_encoding_dict, sparse=self.sparse_continuous_covariates_dict)

    def _state_without_data(self):
        """
            Returns a shallow copy of the Composer's attributes without the training AnnDatas and their dataset and
            loader. Used for both pickling (__getstate__) and copying (__copy__, __deepcopy__).
        """
        state = self.__dict__.copy()

        # Remove large adata objects to reduce pickle size
        for _ in ['adata', 'train_adataset', 'train_adata_loader']:
            state[_] = None

        # Model weights are already and only saved in model_checkpoint.pt
        # state['model'] = None  # Not removing model to improve user convenience

        return state

    def __getstate__(self):
        state = self._state_without_data()

        # Pickle a CPU copy of the model, so the pickle loads without a GPU even with a plain pickle.load. The model is
        # the only CUDA state: the optimizer and the compiled train step are locals of train, and only the train step is
        # compiled, never the model, so the deepcopy is safe. It briefly holds a second copy of the model on the GPU,
        # which is fine for piano's small VAE. The live model is untouched and stays on its device. Copies of a Composer
        # do not come here (see __copy__ and __deepcopy__), so they keep the model on its device.
        if state['model'] is not None:
            state['model'] = copy.deepcopy(state['model']).to('cpu')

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
        device = available_device(default_device() if device is None else device)
        # Unpickle the tensors straight to the device, so a Composer pickled with its model on a GPU loads without one
        with open(path, 'rb') as f:
            pianist = _ComposerUnpickler(f, device).load()
        if not torch.cuda.is_available() and has_cpu_fallback(pianist.memory_mode):
            # Without a CUDA GPU, the CPU memory mode with the same data layout, with a warning; compile_model is kept
            memory_mode = available_memory_mode(pianist.memory_mode, LOAD_MEMORY_MODE_FALLBACK_WARNING)
            pianist._config = pianist._config.replace(memory_mode=memory_mode)
            # The pickled dataset builder was made for the GPU memory mode
            pianist._set_adataset_builder()
        # Without a model, the device it will be built on; a model's tensors were unpickled to the device already, so
        # load_model does not warn about moving it to another device
        if pianist.model is None:
            pianist._request_device(device)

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
        requested_device = device
        device = available_device(self._target_device() if device is None else device)
        # Only a device the user passed can differ from the model's device, so only it gets this warning
        if requested_device is not None and canonical_device(device) != self.device:
            warn(
                f"load_model moves the model from device='{self.device}' to device='{device}'. Leave device empty to "
                f"keep the model on the Composer's device."
            )

        self.model.load_state_dict(torch.load(model_checkpoint_path, map_location=device, weights_only=True))
        self.trained_model = True  # Loaded weights count as trained: inference does not warn about random weights
        self._prepare_model_for_inference(device)

        return self.model

    def _prepare_model_for_inference(self, device):
        """
            Moves the model to the device and sets it to eval mode, after loading.
        """
        self._move_model_to_device(device)
        self.model.eval()

    def _move_model_to_device(self, device):
        """
            Moves the model's weights to the device in place; the model's device (and the Composer's) is where they are.
        """
        self.model.to(device)

    @property
    def device(self):
        """
        The Composer's device: the device of the model's weights, a torch.device such as torch.device('cuda', 0), or
        None before prepare_model() builds the model. Move it with configure_training(device=...).
        """
        if self.model is None:
            return None
        return self.model.device

    @device.setter
    def device(self, value):
        raise AttributeError("The Composer's device is its model's: move it with configure_training(device=...)")

    def _request_device(self, device):
        """
        Set the device (a torch.device from available_device) that prepare_model() builds the model on;
        prepare_model() clears it to None once the model exists.
        """
        self._requested_device = device

    def _target_device(self):
        """The device the model is on, or, before prepare_model() builds it, the device it will be built on."""
        if self.model is None:
            return self._requested_device
        return self.model.device

    # ======================
    # Porcelain: Public API
    # ======================
    def run_pipeline(self):
        self.initialize_features()
        self.prepare_data()
        self.prepare_model(**self.model_kwargs)
        self.train()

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
            check_query_adata(adata, self._config, self.var_names, memory_mode)
            warn_unseen_sparse_categories(
                unseen_sparse_categories(adata, self._config, self._get_encodings()),
                "their cells are encoded as zeros in every column of this covariate, i.e. as untreated; the latent "
                "representation does not use covariates, so it is not affected",
            )
            # E.g. the batch of a new dataset mapped onto a trained reference: the encoder sees the counts alone
            warn_unseen_categorical_values(
                unseen_categorical_values(query_obs(adata, memory_mode), self._config, self._get_encodings()),
                self._config,
                f"their cells are encoded as unlabeled ('{self.unlabeled}': zeros in every column of this covariate); the "
                "latent representation does not use covariates, so it is not affected",
            )

        adataset = self._get_adataset(adata, memory_mode, checked=True)
        adata_loader = DataLoader(
            adataset, batch_size=None, num_workers=inference_num_workers(self.num_workers, memory_mode),
            sampler=self._get_sampler(adataset, batch_size=batch_size, samples_per_class=None, shuffle=False, drop_last=False, memory_mode=memory_mode),
        )
        # Only the model's passes run matmuls
        # Exact scVI mode also with scvi-tools' cuDNN settings, as its inference runs after training
        backend_settings = scvi_tools_backend_settings() if self.exact else nullcontext()
        with matmul_precision(self.matmul_precision), backend_settings:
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
        devices.available_memory_mode).
        """
        if memory_mode is None:
            return self.memory_mode
        return available_memory_mode(canonical_memory_mode(memory_mode), MEMORY_MODE_FALLBACK_WARNING)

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
            warn(
                "This Composer's model was neither trained nor loaded, so its output comes from random weights: train it "
                "with train() (or run_pipeline()), or load trained weights with load_model(model_checkpoint_path) or "
                "Composer.load(path, model_checkpoint_path=...)"
            )

    @staticmethod
    def _check_mc_samples(mc_samples):
        """Raise unless mc_samples is 0 (use each cell's posterior mean) or a positive number of posterior draws."""
        if mc_samples < 0:
            raise ValueError(f"mc_samples must be 0 (posterior mean) or a positive number of posterior draws, not {mc_samples}")

    def _check_unseen_categorical_values_not_used(self, unseen, covariates):
        """
        Raise if the counterfactual would decode cells with a categorical value not seen in training (unseen, from
        unseen_categorical_values). The decoder would see those cells as unlabeled, not as their own category.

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
                f"adata.obs {format_unseen_values(column, unseen_values, categorical_argument(self._config, column))}, "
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
        check_sparse_continuous_covariate_keys(self.sparse_continuous_covariate_keys, memory_mode)  # The decoder needs the covariates the model was trained with
        if adata is not None:
            # The query checks (type, genes, covariate columns) first, so a query that raises does not also warn below
            check_query_adata(adata, self._config, self.var_names, memory_mode)
            encodings = self._get_encodings()
            unseen = unseen_sparse_categories(adata, self._config, encodings)
            unseen_categorical = unseen_categorical_values(query_obs(adata, memory_mode), self._config, encodings)
            # Both checks raise before any warning, and before the query dataset is built (e.g. copied to the GPU)
            self._check_unseen_sparse_categories_not_used(unseen, covariates)
            self._check_unseen_categorical_values_not_used(unseen_categorical, covariates)
            warn_unseen_sparse_categories(
                unseen, "their original category is replaced by the counterfactual values in covariates, so it is not used",
            )
            warn_unseen_categorical_values(
                unseen_categorical, self._config,
                "their original value is replaced by the counterfactual values in covariates, so it is not used",
            )

        adataset = self._get_adataset(adata, memory_mode, checked=True)
        adata_loader = DataLoader(
            adataset, batch_size=None, num_workers=inference_num_workers(self.num_workers, memory_mode),
            sampler=self._get_sampler(adataset, batch_size=batch_size, samples_per_class=None, shuffle=False, drop_last=False, memory_mode=memory_mode),
        )
        mask, counterfactuals = None, None  # Get reconstruction if covariates set to None
        if covariates == 'marginal':
            mask, counterfactuals = self.categorical_mask, self.counterfactual_covariates
        elif isinstance(covariates, dict):
            mask, counterfactuals = self._encode_counterfactual_covariates(covariates)
        # Only the model's passes run matmuls
        with matmul_precision(self.matmul_precision):
            counterfactual_counts = self.model.get_counterfactuals(
                adata_loader, mask=mask, counterfactuals=counterfactuals, mc_samples=mc_samples,
            )
        print(f'Retrieving counterfactual gene counts with shape {counterfactual_counts.shape}', flush=True)

        return counterfactual_counts

    def _check_unseen_sparse_categories_not_used(self, unseen, covariates):
        """
        Raise if a column of unseen (from unseen_sparse_categories) keeps the cells' original covariate: covariates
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
                f"adata.obs {format_unseen_values(column, unseen_values)}, and covariates does not replace this "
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
        """
        Reseed and set torch's determinism flags from deterministic and random_seed (each None: the Composer's own
        setting; given: stored as the setting). Returns the DataLoader's (worker_init_fn, generator): (None, None)
        without determinism.
        """
        if random_seed is None:
            random_seed = self.random_seed
        else:
            self.random_seed = random_seed
        if random_seed is not None:
            seed_everything(random_seed)

        if deterministic is None:
            deterministic = self.deterministic
        else:
            self.deterministic = deterministic

        # set_deterministic sets CUBLAS_WORKSPACE_CONFIG only if the user had not; torch reads it at the first GPU
        # matrix product in the process, so warn if CUDA already started (it may be too late)
        if set_deterministic(deterministic).set_cublas_workspace_config:
            print("Note: deterministic=True sets the environment variable CUBLAS_WORKSPACE_CONFIG=':4096:8', which deterministic GPU training needs (set it yourself to choose another value)", flush=True)
            if torch.cuda.is_initialized():
                warn("CUDA is already in use in this process: if it already ran GPU matrix products, deterministic GPU training fails; set CUBLAS_WORKSPACE_CONFIG=':4096:8' before starting Python, or use deterministic=False")

        if not deterministic:
            return None, None
        return seed_worker, loader_generator(random_seed)

    # ======================
    # Plumbing: Internal API
    # ======================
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
        Build the model and put it on the device asked for (configure_training(device=...); by default a CUDA GPU if
        there is one), or, when rebuilding, on the current model's device, so inference works before training too.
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

        # The device to build on: the current model's, when rebuilding, else the requested one
        device = self._target_device()
        # The mode's model factory draws the initial weights from torch's current RNG; its spec draws nothing
        spec = self._get_model_spec(model_kwargs)
        build_model = MODE_PRESETS[self.mode].build_model
        # Parameters are created on the CPU and moved to the device below, so only the CPU generator is seeded (a fork
        # with a random_seed; the caller's generator with random_seed=None)
        with seeded_cpu_generator(self.random_seed) as cpu_generator_state:
            self.model = build_model(spec)
            if self.exact:
                # A numpy copy, which a Composer pickle may hold (see _COMPOSER_PICKLE_GLOBALS); exact mode needs a
                # random_seed, so this is the seeded fork's state
                self.exact_training_rng_state = cpu_generator_state()
        # The weights are built on the CPU above and moved afterwards, so they do not depend on the device
        self._move_model_to_device(device)
        # From here on the model's weights hold the device (the device property), so no separate copy is kept
        self._requested_device = None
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
          covariates. On a Composer without training AnnDatas (loaded by Composer.load, or a copy) the checks against
          them (cells and memory mode) are not run; the cells are checked again when train() starts.
        - Everything is checked before anything changes, so a call that raises leaves the Composer as it was.
        - memory_mode is taken in any case and, without a CUDA GPU, a GPU memory mode falls back to the CPU one with a
          warning, as at creation. It cannot change after prepare_data() (which built the training data in the old memory
          mode), nor to or from 'backed' after initialize_features() (which kept other AnnDatas for backed mode).
        - device: a CUDA device without a GPU falls back to the CPU, with a warning, as in Composer.load; a CUDA index
          this machine does not have raises a ValueError. A built model moves to the new device, also after
          prepare_data() (a GPU memory mode keeps its data on the GPU and moves each batch to the device). With
          compile_model, a move to the CPU needs a C++ compiler, as at creation.
        - Nothing is reseeded and no random state changes: exact scVI mode still trains from the random state of
          prepare_model().
        - Setting an attribute (e.g. pianist.max_epochs = 100) checks and sets that setting the same way (None as a
          value too). mode, exact, batch_key and categorical_covariate_keys are fixed at creation.
        """
        # The settings given, by name: locals() holds only the arguments here
        given = {name: value for name, value in locals().items() if name != 'self' and value is not _NOT_GIVEN}
        self._check_training_settings_have_values(given)
        # The device is the live model's, not a setting
        device = available_device(given.pop('device')) if 'device' in given else self._target_device()

        # Check everything before anything changes
        config = self._build_checked_config(given)
        self._check_training_device(device)

        # The model first, so a move that fails sets no setting
        # A built model moves if the device is another than its own (compared canonically: 'cuda' is the current
        # 'cuda:<index>'); without a model, prepare_model() builds it there
        if self.model is None:
            self._request_device(device)
        elif canonical_device(device) != self.device:
            self._move_model_to_device(device)
        self._set_config(config)

    def _build_checked_config(self, changes):
        """
        The Composer's Config with changes (settings by name) applied, checked as configure_training checks them, for
        configure_training and attribute writes: a memory mode in any case (falling back without a CUDA GPU, with a
        warning) that the pipeline steps so far allow, every value check (Config), and, with training AnnDatas, their
        fit to the cells and the memory mode. Changes nothing.
        """
        if 'memory_mode' in changes:
            memory_mode = available_memory_mode(canonical_memory_mode(changes['memory_mode']),
                                                MEMORY_MODE_FALLBACK_WARNING)
            self._check_training_settings_order(memory_mode)
            changes = {**changes, 'memory_mode': memory_mode}
        config = self._config.replace(**changes)
        if self.adata is not None:
            self._check_settings_fit_cells(config)
            for index, adata in enumerate(self.adata):
                check_adata_memory_mode(adata, index, config.data.memory_mode)
        return config

    def _set_config(self, config):
        """Set the Composer's Config, already checked; the dataset builder follows a new memory mode (as after load)."""
        changes_memory_mode = config.data.memory_mode != self.memory_mode
        self._config = config
        if changes_memory_mode:
            self._set_adataset_builder()

    def _check_training_device(self, device):
        """
        Raise if device is a CUDA device this machine lacks, or if training would move to the CPU with compile_model
        and torch finds no C++ compiler (as at creation without a GPU).
        """
        check_cuda_device_exists(device)
        if self.compile_model and device.type == 'cpu' and self._target_device().type != 'cpu':
            check_cpp_compiler()

    @staticmethod
    def _check_training_settings_have_values(given):
        """Raise if a setting given to configure_training is None but needs a value (all but NONE_ACCEPTING_TRAINING_SETTINGS)."""
        for name, value in given.items():
            if value is None and _needs_a_value(name):
                raise ValueError(
                    f"{name}=None is not a value: configure_training changes only the settings given, so leave {name} out "
                    "to keep its current value, or give a value"
                )

    def _check_training_settings_order(self, new_memory_mode):
        """
        Raise if new_memory_mode changes the memory mode after a pipeline step that fixed it: the training dataset
        (prepare_data) is built in one memory mode, and initialize_features keeps other AnnDatas for backed mode than for
        the in-memory ones. The device may change at any time: training moves each batch to the device.
        """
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

    def _has_training_dataset(self):
        """Return True if prepare_data built the training dataset (a loaded or copied Composer has none)."""
        return self.train_adataset is not None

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
        # The settings may have changed where the cells were not checked (e.g. while no training AnnData was attached)
        if self.adata is not None:
            self._check_settings_fit_cells(self._config)
        with matmul_precision(self.matmul_precision):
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
        """Train in scVI mode (the plan's _train_epochs): called by the plan's train, inside its training_context."""
        return self._get_training_plan()._train_epochs(self)

    def _record_history(self, metrics):
        """Append an epoch's metrics (name: value) to self.history, which holds a list of per-epoch values per name."""
        for name, value in metrics.items():
            self.history.setdefault(name, []).append(value)

    def _get_subset_loader(self, indices, shuffle, drop_last, worker_init_fn, generator):
        """DataLoader over the given cells of the training dataset, in minibatches of batch_size."""
        subset = SubsetAnnDataset(self.train_adataset, indices, device=sampler_device(self.memory_mode))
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
        subset = SubsetAnnDataset(self.train_adataset, indices, device=sampler_device(self.memory_mode))
        order = RandomSampler(subset) if shuffle else SequentialSampler(subset)
        return DataLoader(
            subset, batch_size=None, num_workers=self.num_workers,
            sampler=BatchSampler(order, batch_size=self.batch_size, drop_last=drop_last),
            persistent_workers=False,
            pin_memory=(self.memory_mode not in ('GPU', 'SparseGPU')),  # speeds up host to device copy
        )

    def _scvi_optimizer(self):
        """scVI's optimizer for the model (the plan's _build_optimizer)."""
        return self._get_training_plan()._build_optimizer(self)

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
            cuda_devices = [self.device] if self.device.type == 'cuda' else []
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
            mode = TORCH_COMPILE_MODES[self.device.type]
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
        loss_text = ', '.join(f"{k.capitalize()}: {epoch_losses[k]:.3f}" for k in self.LOSS_KEYS)
        return f"{loss_text}, KLD weight: {kld_weight:.6f}, ADV weight: {adv_weight:.6f}"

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

    def _warn_unsaved_checkpoint_epochs(self, n_epochs_trained):
        """
        Warn about the checkpoint_epochs that training did not reach, so had no weights to save: early stopping stopped
        it first (every checkpoint epoch is at most max_epochs).
        """
        if self.checkpoint_epochs is None:
            return
        unsaved = sorted(epoch for epoch in self.checkpoint_epochs if epoch > n_epochs_trained)
        if not unsaved:
            return
        warn(
            f"checkpoint_epochs {unsaved} were not saved: training stopped after {n_epochs_trained} epochs (early "
            f"stopping). The last epoch's weights are in {self.checkpoint_path}/model_last.pt"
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
            warn(
                "model_best.pt was not saved: the validation ELBO was not finite (NaN or infinite) in any epoch, so there "
                f"is no best epoch (best_epoch stays None). The last epoch's weights are in {self.checkpoint_path}/model_last.pt"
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
        caller has already run with check_query_adata.
        """
        if not self.initialized_features:
            print("Warning: Features not initialized. Calling self.initialize_features()")
            self.initialize_features()

        if memory_mode is None:
            memory_mode = self.memory_mode
        if adata is None:
            return self._get_training_adataset(memory_mode)

        if not checked:
            check_query_adata(adata, self._config, self.var_names, memory_mode)
        # After the checks, so a query that raises does not also warn
        warn_missing_categorical_values(adata, 'query', self._config)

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
                warn("adata has other genes than the model's, or another order: only the model's genes "
                     "(var_names), in its order, are used")
                adata = adata[:, self.var_names]
            adataset = self._adataset_builder(adata, stratify_column=None)
        else:
            adataset = self._adataset_builder(adata, stratify_column=None)
            adataset.set_var_subset(self.var_names)

        # Reset memory mode
        self._set_adataset_builder(prev_memory_mode)

        return adataset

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
            check_adata_memory_mode(adata, index, memory_mode)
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
            device=sampler_device(memory_mode),
            shuffle=shuffle,
            drop_last=drop_last,
            samples_per_class=samples_per_class,
        )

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


# The settings configure_training takes (all its arguments but self)
CONFIGURE_TRAINING_SETTINGS = tuple(inspect.signature(Composer.configure_training).parameters)[1:]


def _needs_a_value(name):
    """
    Return True if None is no value for the configure_training setting name: it is one only for the names in
    NONE_ACCEPTING_TRAINING_SETTINGS.
    """
    return name in CONFIGURE_TRAINING_SETTINGS and name not in NONE_ACCEPTING_TRAINING_SETTINGS


def _raise_fixed_at_creation(name):
    """Raise for an attribute write of name, a setting fixed at creation."""
    raise ValueError(f"{name} is fixed at creation: create a new Composer with {name}=... to change it")


def _check_write(name, value):
    """
    Raise if an attribute write of value to the setting name is refused before any value check: a setting fixed at
    creation, or None for a configure_training setting that needs a value (as configure_training refuses it).
    """
    if name in CREATION_ONLY_SETTINGS:
        _raise_fixed_at_creation(name)
    if value is None and _needs_a_value(name):
        raise ValueError(f"{name}=None is not a value: give a value")


def _setting_property(group, name):
    """
    A Composer property for the setting name of the Config group: it reads the Config (a tuple as a list, as the
    attributes were; the pairs of sparse_continuous_covariate_keys stay tuples) and writes a new Config, checked as
    configure_training checks it (_build_checked_config).
    """
    def get_setting(self):
        value = getattr(getattr(self._config, group), name)
        return list(value) if isinstance(value, tuple) else value

    def set_setting(self, value):
        _check_write(name, value)
        self._set_config(self._build_checked_config({name: value}))

    return property(
        get_setting, set_setting, doc=f"The setting {name} (Config.{group}); a write is checked as configure_training's."
    )


def _add_setting_properties(cls):
    """Add a property to cls for each setting of the Config, but those cls derives itself (categorical_covariate_keys)."""
    for group in fields(Config):
        for setting in fields(group.type):
            if setting.name not in vars(cls):
                setattr(cls, setting.name, _setting_property(group.name, setting.name))


_add_setting_properties(Composer)
