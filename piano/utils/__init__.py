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

import importlib

from .preprocessing import read_gene_set_genes
from .timer import time_code

# Load embedding helpers on demand to avoid importing UMAP and FAISS at startup.
_LAZY_IMPORTS = {
    'faiss_knn': '.umap',
    'faiss_knn_to_umap_graph': '.umap',
    'pca_init': '.umap',
    'optimize_embedding': '.umap',
    'faiss_umap': '.umap',
    'FAISS_KNN': '.knn',
}
__all__ = ['read_gene_set_genes', 'time_code', *_LAZY_IMPORTS]

def __getattr__(name):
    """Import the lazily loaded names in _LAZY_IMPORTS on first access (PEP 562)."""
    if name in _LAZY_IMPORTS:
        module = importlib.import_module(_LAZY_IMPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
