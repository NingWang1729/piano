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

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from piano import Composer
from piano.utils.data import BackedAnnDataset

N_CELLS = 200
N_GENES = 40
SMALL_MODEL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 8}  # Fast to train; the data path is what is tested
# 15 of the 40 genes, scrambled (not in the file's order), as a gene subset such as highly variable genes
GENES = [f'gene_{i}' for i in np.random.default_rng(1).permutation(N_GENES)[:15]]
VIEW_ERROR = 'write the subset to a new file'


# ---------------------------------------------------------------------------
# Helpers: counts with a batch covariate written to an .h5ad in tmp_path, read backed, and a small Composer
# ---------------------------------------------------------------------------
def make_adata():
    rng = np.random.default_rng(0)
    mu = 10 ** rng.uniform(-1.5, 1, N_GENES) * rng.uniform(0.5, 2.0, (N_CELLS, N_GENES))
    counts = rng.negative_binomial(2, 2 / (2 + mu)).astype(np.float32)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[f'cell_{i}' for i in range(N_CELLS)])
    return ad.AnnData(X=csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f'gene_{i}' for i in range(N_GENES)]))


def read_backed(tmp_path, name='adata.h5ad'):
    # Backed mode reads from disk; the .h5ad goes to tmp_path
    path = tmp_path / name
    if not path.exists():
        make_adata().write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


def make_composer(adata, outdir, memory_mode='backed', **kwargs):
    # n_top_genes=-1 trains on all genes of the AnnData given; outdir=tmp_path keeps the checkpoints out of the repo
    return Composer(
        adata, memory_mode=memory_mode, compile_model=False, categorical_covariate_keys=['batch'], n_top_genes=-1,
        max_epochs=1, batch_size=64, deterministic=False, outdir=str(outdir), **SMALL_MODEL, **kwargs,
    )


def views_that_drop_or_reorder_cells(backed):
    return {
        'first_cells': backed[:N_CELLS // 2],
        'reversed_cells': backed[::-1],
        'cells_and_genes': backed[:N_CELLS // 2, GENES],
    }


# ---------------------------------------------------------------------------
# Views that keep every cell in order are read from the file, with only their genes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('selection', ['gene_subset', 'all_cells'])
def test_backed_view_keeping_all_cells_trains(selection, tmp_path):
    # Previously any backed view raised "Backed AnnData views are not supported" when the training data was prepared
    backed = read_backed(tmp_path)
    view = backed[:, GENES] if selection == 'gene_subset' else backed[backed.obs_names]
    assert view.is_view
    pianist = make_composer(view, tmp_path)
    pianist.run_pipeline()
    assert list(pianist.var_names) == list(view.var_names)

    # The backed latents equal those of the same model on the same genes in memory, so the right genes were read, in order
    in_memory = make_adata()[:, list(view.var_names)].copy()
    np.testing.assert_allclose(pianist.get_latent_representation(),
                               pianist.get_latent_representation(in_memory, memory_mode='CPU'), rtol=1e-5, atol=1e-6)


def test_backed_gene_subset_view_as_query(tmp_path):
    # A query view with the model's genes (and only those) is read in backed mode too
    pianist = make_composer(read_backed(tmp_path)[:, GENES], tmp_path)
    pianist.run_pipeline()
    query = read_backed(tmp_path, 'query.h5ad')[:, GENES[::-1]]  # The same genes in another order
    latent = pianist.get_latent_representation(query)
    np.testing.assert_allclose(latent, pianist.get_latent_representation(make_adata(), memory_mode='CPU'), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Views that drop or reorder cells cannot be read from the file: ValueError, when the Composer is created
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('view_name', ['first_cells', 'reversed_cells', 'cells_and_genes'])
def test_backed_view_dropping_or_reordering_cells_raises_at_creation(view_name, tmp_path):
    view = views_that_drop_or_reorder_cells(read_backed(tmp_path))[view_name]
    with pytest.raises(ValueError, match=f'adata 0 .*{VIEW_ERROR}'):
        make_composer(view, tmp_path)


@pytest.mark.parametrize('view_name', ['first_cells', 'reversed_cells', 'cells_and_genes'])
def test_backed_query_view_dropping_or_reordering_cells_raises(view_name, tmp_path):
    pianist = make_composer(read_backed(tmp_path)[:, GENES], tmp_path)
    pianist.run_pipeline()
    view = views_that_drop_or_reorder_cells(read_backed(tmp_path, 'query.h5ad'))[view_name]
    with pytest.raises(ValueError, match=f'adata query .*{VIEW_ERROR}'):
        pianist.get_latent_representation(view)


def test_backed_dataset_refuses_view_dropping_cells(tmp_path):
    # The dataset, used on its own, refuses it too rather than reading every cell of the file
    with pytest.raises(ValueError, match=VIEW_ERROR):
        BackedAnnDataset(read_backed(tmp_path)[:N_CELLS // 2])


def test_subset_written_to_new_file_is_accepted(tmp_path):
    # Coverage (passes before backed views were accepted): the fix the error suggests, copying the cells to a new file
    # read back in backed mode, trains
    subset = read_backed(tmp_path)[:N_CELLS // 2].copy(filename=tmp_path / 'subset.h5ad')
    assert subset.isbacked and not subset.is_view
    pianist = make_composer(subset, tmp_path)
    pianist.run_pipeline()
    assert pianist.get_latent_representation().shape == (N_CELLS // 2, SMALL_MODEL['latent_size'])
