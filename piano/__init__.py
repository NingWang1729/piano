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

# piano/__init__.py

# Define package version
__version__ = '0.2.3'

# Import all modules
from ._settings import settings
from .models.base_models import Etude, EtudeMuTheta
from .models.base_modules import GradReverse, grad_reverse
from .models.scvi_models import EtudeSCVI, ExactEtudeSCVI
from .utils.composer import Composer
from .utils.covariates import encode_categorical_covariates, encode_continuous_covariates
from .utils.data import AnnDataset, SparseGPUAnnDataset, SparseCPUAnnDataset, BackedAnnDataset, ConcatAnnDataset, TensorBatchSampler
from .utils.preprocessing import highly_variable_genes, read_gene_set_genes
from .utils.timer import time_code
from . import model  # piano.model.SCVI and PIANO after `import piano`; it loads no further dependencies
from . import utils  # Provides the lazily loaded UMAP and KNN helpers below


def __getattr__(name):
    """Import the UMAP and KNN helpers on first access, as piano.utils does (PEP 562)."""
    # Names not imported above are piano.utils's lazily loaded names, which piano.utils imports on access
    if name in utils.__all__:
        return getattr(utils, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Specify all imports (i.e. `from piano import *`)
__all__ = [
    # ._settings
    'settings',
    # .model
    'model',
    # .models
    ## .base_models
    'Etude',
    'EtudeMuTheta',
    ## .base_modules
    'GradReverse',
    'grad_reverse',
    ## .scvi_models
    'EtudeSCVI',
    'ExactEtudeSCVI',
    # .utils
    ## .composer
    'Composer',
    ## .covariates
    'encode_categorical_covariates',
    'encode_continuous_covariates',
    ## .data
    'AnnDataset',
    'SparseGPUAnnDataset',
    'SparseCPUAnnDataset',
    'BackedAnnDataset',
    'ConcatAnnDataset',
    'TensorBatchSampler',
    ## .preprocessing
    'highly_variable_genes',
    'read_gene_set_genes',
    ## .timer
    'time_code',
    ## .triton_sparse
    'SparseTritonMatrix',
    ## .umap
    'faiss_knn',
    'faiss_knn_to_umap_graph',
    'pca_init',
    'optimize_embedding',
    'faiss_umap',
    'plot_umaps',
    ## .knn
    'FAISS_KNN',
]
