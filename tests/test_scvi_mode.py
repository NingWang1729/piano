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

import contextlib
import fractions

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from piano import Composer
from piano.models import EtudeSCVI
from piano.utils.scvi_mode import ScviEarlyStopping, scvi_kl_weight, scvi_max_epochs, scvi_split_sizes

N_CELLS = 200
N_GENES = 50

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


# ---------------------------------------------------------------------------
# Helpers: small count matrix with a batch and a donor covariate, and a small scVI-mode Composer
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS, seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(
        {
            'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells)),
            'donor': pd.Categorical(rng.choice(['d1', 'd2', 'd3'], n_cells)),
            'depth': rng.normal(size=n_cells),
        },
        index=[str(i) for i in range(n_cells)],
    )
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(tmp_path, adata=None, **kwargs):
    kwargs = {
        'mode': 'scvi', 'batch_key': 'batch', 'categorical_covariate_keys': ['donor'], 'memory_mode': 'CPU',
        'compile_model': False, 'n_hidden': 16, 'latent_size': 4, 'max_epochs': 2, 'batch_size': 64,
        'deterministic': False, 'outdir': str(tmp_path), **kwargs,
    }
    return Composer(make_adata() if adata is None else adata, **kwargs)


# ---------------------------------------------------------------------------
# scVI's defaults in scVI mode, PIANO's in PIANO mode, explicit values in both
# ---------------------------------------------------------------------------
def test_scvi_mode_uses_scvi_defaults(tmp_path):
    pianist = Composer(make_adata(), mode='scvi', batch_key='batch', memory_mode='CPU', outdir=str(tmp_path))
    assert {k: pianist.model_kwargs[k] for k in ('n_hidden', 'n_layers', 'latent_size', 'adversarial')} == {
        'n_hidden': 256, 'n_layers': 3, 'latent_size': 32, 'adversarial': False,  # Not scvi-tools' 1 x 128 / 10
    }
    assert (pianist.lr, pianist.weight_decay, pianist.min_kld_weight, pianist.max_kld_weight) == (1e-3, 1e-6, 0.0, 1.0)
    assert (pianist.n_annealing_epochs, pianist.batch_size, pianist.drop_last) == (400, 512, False)  # scvi-tools: 128
    assert (pianist.early_stopping, pianist.min_delta, pianist.patience) == (False, 0.0, 45)
    assert pianist.max_epochs == 400  # scVI's heuristic for 200 cells
    pianist.initialize_features()
    assert list(pianist.var_names) == list(make_adata().var_names)  # scVI uses every gene it is given
    assert pianist.matmul_precision == 'high'  # TF32; scvi-tools trains in FP32


def test_piano_mode_keeps_its_own_defaults(tmp_path):
    # With a categorical covariate, since PIANO turns adversarial training off without one, and more cells than the
    # default batch of 512
    pianist = Composer(make_adata(n_cells=600), categorical_covariate_keys=['batch'], memory_mode='CPU', outdir=str(tmp_path))
    assert {k: pianist.model_kwargs[k] for k in ('n_hidden', 'n_layers', 'latent_size', 'adversarial')} == {
        'n_hidden': 256, 'n_layers': 3, 'latent_size': 32, 'adversarial': True,
    }
    assert (pianist.lr, pianist.weight_decay, pianist.max_kld_weight, pianist.max_epochs) == (2e-4, 0.0, 1.0, 50)
    assert (pianist.n_annealing_epochs, pianist.batch_size, pianist.drop_last) == (400, 512, True)
    assert (pianist.early_stopping, pianist.min_delta, pianist.patience) == (False, 1.0, 5)
    assert pianist.matmul_precision == 'high'


@pytest.mark.parametrize('mode, expected', [('piano', (400, 512, 'high')), ('scvi', (400, 512, 'high'))])
def test_none_gives_the_modes_default(tmp_path, mode, expected):
    # None passed explicitly means the mode's default, as when the setting is left out
    kwargs = {'mode': mode, 'batch_key': 'batch'} if mode == 'scvi' else {'categorical_covariate_keys': ['batch']}
    pianist = Composer(make_adata(n_cells=600), memory_mode='CPU', outdir=str(tmp_path), n_annealing_epochs=None,
                       batch_size=None, matmul_precision=None, **kwargs)
    assert (pianist.n_annealing_epochs, pianist.batch_size, pianist.matmul_precision) == expected


def test_explicit_values_override_scvi_defaults(tmp_path):
    # Also a value equal to PIANO's default, which scVI mode must not replace by scVI's
    pianist = Composer(
        make_adata(), mode='scvi', batch_key='batch', memory_mode='CPU', outdir=str(tmp_path),
        n_hidden=256, n_layers=2, latent_size=8, lr=2e-4, max_epochs=7, early_stopping=True, patience=3, drop_last=True,
        batch_size=64,  # 200 cells: a smaller batch than the default 512, so drop_last=True leaves training batches
    )
    assert (pianist.model_kwargs['n_hidden'], pianist.model_kwargs['n_layers'], pianist.model_kwargs['latent_size']) == (256, 2, 8)
    assert (pianist.lr, pianist.max_epochs, pianist.early_stopping, pianist.patience, pianist.drop_last) == (2e-4, 7, True, 3, True)


# ---------------------------------------------------------------------------
# Training schedule and split as scvi-tools 1.4.2 (scvi-tools is only the reference; skipped without it)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('n_cells', [1, 100, 20_000, 20_001, 535_123, 10_000_000])
def test_max_epochs_heuristic_matches_scvi(n_cells):
    # Both warn when the heuristic gives a single epoch
    model_utils = pytest.importorskip('scvi.model._utils')
    with pytest.warns(UserWarning, match='1') if n_cells == 10_000_000 else contextlib.nullcontext():
        assert scvi_max_epochs(n_cells) == model_utils.get_max_epochs_heuristic(n_cells)


@pytest.mark.parametrize('n_cells', [5, 9, 10, 129, 141, 200, 1000, 1424, 535_123])
@pytest.mark.parametrize('batch_size', [64, 128, 512])
@pytest.mark.parametrize('drop_last', [False, True])
def test_split_sizes_match_scvi(n_cells, batch_size, drop_last):
    # 90% of cells train; without drop_last, a last training batch of 1 or 2 cells moves to the validation set (or is
    # left out when there is no validation set)
    splitting = pytest.importorskip('scvi.dataloaders._data_splitting')
    expected = splitting.validate_data_split(n_cells, 0.9, None, batch_size, drop_last, True)
    assert scvi_split_sizes(n_cells, None, batch_size, drop_last) == tuple(expected)


# (n_cells, train_size, batch_size, drop_last, training and validation cells), observed with scvi-tools 1.4.2: None
# trains on ceil(0.9 * n_cells) cells and, without drop_last, moves a last training minibatch of 1 or 2 cells to the
# validation cells; a number trains on ceil(train_size * n_cells) cells, in float64 arithmetic, and moves none (0.9
# given explicitly included)
OBSERVED_SPLITS = [
    (200, None, 64, False, (180, 20)),
    (72, None, 64, False, (64, 8)),
    (73, None, 64, False, (64, 9)),
    (144, None, 128, False, (128, 16)),
    (144, None, 128, True, (130, 14)),
    (73, 0.9, 64, False, (66, 7)),
    (144, 0.9, 128, False, (130, 14)),
    (200, 0.9, 64, False, (180, 20)),
    (200, 0.8, 64, False, (160, 40)),
    (11, 0.7, 64, False, (8, 3)),
    (129, 0.7, 128, False, (91, 38)),
    (141, 0.8, 64, False, (113, 28)),
    (10, 0.95, 64, False, (10, 0)),
    (1000, 0.5, 64, False, (500, 500)),
    (200, 1.0, 64, False, (200, 0)),
    (200, 1, 64, False, (200, 0)),
    # Float rounding: 0.07 * 100 = 7.000000000000001, 0.55 * 100 = 55.00000000000001, 0.7 * 90 = 62.99999999999999
    (100, 0.07, 64, False, (8, 92)),
    (100, 0.55, 64, False, (56, 44)),
    (90, 0.7, 64, False, (63, 27)),
    # np.float32(0.8) as the Composer stores it, a float64 just above 0.8
    (200, float(np.float32(0.8)), 64, False, (161, 39)),
    # A last training minibatch of 2 cells stays
    (131, 0.5, 64, False, (66, 65)),
    (82, 0.8, 64, False, (66, 16)),
    (66, 1.0, 64, False, (66, 0)),
    (130, 1.0, 128, False, (130, 0)),
    # drop_last
    (129, 0.5, 64, True, (65, 64)),
    (161, 0.8, 64, True, (129, 32)),
]


@pytest.mark.parametrize('n_cells, train_size, batch_size, drop_last, expected', OBSERVED_SPLITS)
def test_split_sizes_follow_train_size_as_observed_in_scvi_tools(n_cells, train_size, batch_size, drop_last, expected):
    assert scvi_split_sizes(n_cells, train_size, batch_size, drop_last) == expected


@pytest.mark.parametrize('n_annealing_epochs', [400, 5, 7])
@pytest.mark.parametrize('min_kl_weight, max_kl_weight', [(0.0, 1.0), (0.1, 0.7)])
def test_kl_weight_matches_scvi(n_annealing_epochs, min_kl_weight, max_kl_weight):
    # Constant within an epoch, linear in the epoch index, then the maximum; to the bit, also for weights whose float
    # rounding depends on the order of operations
    trainingplans = pytest.importorskip('scvi.train._trainingplans')
    for epoch in range(12):
        expected = trainingplans._compute_kl_weight(epoch, 0, n_annealing_epochs, None, max_kl_weight, min_kl_weight)
        assert scvi_kl_weight(epoch, n_annealing_epochs, min_kl_weight, max_kl_weight) == expected


# ---------------------------------------------------------------------------
# Options that cannot apply in scVI mode raise when the Composer is created
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('kwargs, error, match', [
    ({'categorical_covariate_keys': ['batch', 'donor']}, ValueError, 'batch_key'),
    ({'adversarial': True}, ValueError, 'adversarial'),
    ({'parameterization': 'mu-theta'}, ValueError, 'parameterization'),
    ({'sparse_continuous_covariate_keys': [('donor', 'depth')]}, NotImplementedError, 'sparse_continuous'),
    ({'stratify_column': 'donor', 'samples_per_class': 10}, NotImplementedError, 'stratif'),
    ({'batchnorm_eps': 1e-3}, ValueError, 'batchnorm_eps'),
    ({'max_adv_weight': 2.0}, ValueError, 'max_adv_weight'),
    ({'decoder_dropout_rate': 0.2}, ValueError, 'decoder_dropout_rate'),
    ({'decoder_dropout_rate': None}, ValueError, 'decoder_dropout_rate'),  # None (same as dropout_rate) is not scVI's
    ({'mode': 'scVI-tools'}, ValueError, 'mode'),
    # scvi-tools' other dispersions could exist later; anything else is a ValueError
    ({'dispersion': 'gene-cell'}, NotImplementedError, 'dispersion'),
    ({'dispersion': 'gene-label'}, NotImplementedError, 'dispersion'),
    ({'dispersion': 'per-gene'}, ValueError, "'gene-batch'"),
    ({'dispersion': None}, ValueError, 'dispersion'),
])
def test_options_that_cannot_apply_raise(kwargs, error, match, tmp_path):
    with pytest.raises(error, match=match):
        make_composer(tmp_path, **kwargs)


@pytest.mark.parametrize('dispersion', ['gene', 'gene-label', 'per-gene'])
def test_dispersion_other_than_the_default_in_piano_mode_raises(tmp_path, dispersion):
    # PIANO's model has its own dispersion: the setting is scVI mode's, and any other value (even one scVI mode may
    # have later) raises PIANO's error at creation, naming the fix
    with pytest.raises(ValueError, match="dispersion is for mode='scvi'.*'gene-batch'"):
        Composer(make_adata(), dispersion=dispersion, categorical_covariate_keys=['batch'], memory_mode='CPU',
                 batch_size=64, outdir=str(tmp_path))


@pytest.mark.parametrize('mode, dispersion, expected', [('scvi', 'GENE', 'gene'), ('scvi', 'Gene-Batch', 'gene-batch'),
                                                        ('piano', 'GENE-BATCH', 'gene-batch')])
def test_dispersion_accepts_any_case(tmp_path, mode, dispersion, expected):
    kwargs = {'batch_key': None, 'categorical_covariate_keys': ['batch']} if mode == 'piano' else {}
    pianist = make_composer(tmp_path, mode=mode, dispersion=dispersion, **kwargs)
    assert pianist.dispersion == expected


def test_early_stopping_without_validation_cells_raises(tmp_path):
    # 5 cells: scVI's 90% split leaves none for validation, which early stopping scores
    with pytest.raises(ValueError, match='validation'):
        make_composer(tmp_path, adata=make_adata(n_cells=5), early_stopping=True, batch_size=2)


def test_batch_key_in_piano_mode_warns(tmp_path):
    with pytest.warns(UserWarning, match='batch_key'):
        Composer(make_adata(), batch_key='batch', categorical_covariate_keys=['batch'], memory_mode='CPU', batch_size=64,
                 outdir=str(tmp_path))


def test_batch_key_in_piano_mode_warning_points_at_the_composer_call(tmp_path):
    # Coverage: the warning names the user's Composer(...) line (here, in this file)
    with pytest.warns(UserWarning, match='batch_key has no effect') as record:
        Composer(make_adata(), batch_key='batch', categorical_covariate_keys=['batch'], memory_mode='CPU', batch_size=64,
                 outdir=str(tmp_path))
    assert [warning.filename for warning in record if 'batch_key has no effect' in str(warning.message)] == [__file__]


def test_counterfactuals_not_available_in_scvi_mode(tmp_path):
    pianist = make_composer(tmp_path)
    pianist.run_pipeline()
    with pytest.raises(NotImplementedError, match='scVI mode'):
        pianist.get_counterfactual()


def test_early_stopping_metric_cannot_be_chosen_in_scvi_mode(tmp_path):
    # scVI's early stopping always monitors the validation ELBO
    pianist = make_composer(tmp_path)
    with pytest.raises(ValueError, match='early_stopping_metric'):
        pianist.train(early_stopping_metric='nll')


# ---------------------------------------------------------------------------
# Training in scVI mode
# ---------------------------------------------------------------------------
def test_model_is_etude_scvi_with_batch_first(tmp_path):
    pianist = make_composer(tmp_path)
    model = pianist.prepare_model()
    assert isinstance(model, EtudeSCVI)
    assert (model.n_batch, model.n_cats_per_cov) == (2, (3,))
    assert (model.n_hidden, model.latent_size) == (16, 4)
    assert model.distribution == 'nb'  # scVI mode's default likelihood
    assert model.dispersion == 'gene-batch' and model.log_dispersion.shape == (N_GENES, 2)  # The Composer's default


@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_end_to_end_with_gene_dispersion(tmp_path, distribution):
    # One inverse dispersion per gene, shared by both batches, trained with early stopping (the validation passes too)
    pianist = make_composer(tmp_path, dispersion='gene', distribution=distribution, early_stopping=True)
    pianist.run_pipeline()
    assert pianist.model.dispersion == 'gene' and pianist.model.log_dispersion.shape == (N_GENES,)
    assert np.isfinite(pianist.history['elbo_validation']).all()
    latent = pianist.get_latent_representation()
    assert latent.shape == (N_CELLS, 4) and np.isfinite(latent).all()


# ---------------------------------------------------------------------------
# Without batch_key: all cells are one batch, as in scvi-tools when setup_anndata gets no batch_key
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('dispersion', ['gene-batch', 'gene'])
def test_model_without_batch_key_has_one_batch(tmp_path, dispersion):
    # The donor is the only decoder covariate; 'gene-batch' keeps one column of inverse dispersions, scvi-tools' shape
    pianist = make_composer(tmp_path, batch_key=None, dispersion=dispersion)
    model = pianist.prepare_model()
    assert (model.n_batch, model.n_cats_per_cov) == (1, (3,))
    assert model.log_dispersion.shape == ((N_GENES, 1) if dispersion == 'gene-batch' else (N_GENES,))


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'backed', pytest.param('GPU', marks=GPU),
                                         pytest.param('SparseGPU', marks=GPU)])
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_end_to_end_without_batch_key(tmp_path, memory_mode, distribution):
    # With a continuous covariate, whose column follows the categorical ones, and early stopping (validation passes);
    # backed mode reads an h5ad written to tmp_path
    adata = adata_with_genes_expressed()
    if memory_mode == 'backed':
        adata.write_h5ad(tmp_path / 'counts.h5ad')
        adata = ad.read_h5ad(tmp_path / 'counts.h5ad', backed='r')
    pianist = make_composer(tmp_path, adata=adata, batch_key=None, memory_mode=memory_mode, distribution=distribution,
                            continuous_covariate_keys=['gene.counts'], early_stopping=True)
    pianist.run_pipeline()
    assert np.isfinite(pianist.history['elbo_validation']).all()
    latent = pianist.get_latent_representation()
    assert latent.shape == (N_CELLS, 4) and np.isfinite(latent).all()


def test_end_to_end_without_batch_key_or_covariates(tmp_path):
    # No covariate at all: the decoder reads the latent alone
    pianist = make_composer(tmp_path, batch_key=None, categorical_covariate_keys=None)
    pianist.run_pipeline()
    assert pianist.model.n_covariate_dims == 0
    assert np.isfinite(pianist.get_latent_representation()).all()


def test_without_batch_key_leaves_the_anndata_unchanged(tmp_path):
    # No batch column is added to obs (nor anything else to the AnnData), before or after training and inference
    adata = make_adata()
    pianist = make_composer(tmp_path, adata=adata, batch_key=None)
    pianist.run_pipeline()
    pianist.get_latent_representation(adata)
    expected = make_adata()
    assert list(adata.obs.columns) == list(expected.obs.columns) and adata.obs.equals(expected.obs)
    assert (list(adata.layers), list(adata.obsm), list(adata.uns)) == ([], [], [])


def test_query_without_batch_key_embeds_its_cells(tmp_path):
    # A query AnnData of other cells, even one without the training batch column, as nothing reads it
    pianist = make_composer(tmp_path, batch_key=None)
    pianist.run_pipeline()
    query = make_adata(n_cells=30, seed=1)
    del query.obs['batch']
    latent = pianist.get_latent_representation(query)
    assert latent.shape == (30, 4) and np.isfinite(latent).all()


def test_save_load_round_trip_without_batch_key(tmp_path):
    pianist = make_composer(tmp_path, batch_key=None)
    pianist.run_pipeline()
    latent = pianist.get_latent_representation()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', model_checkpoint_path=f'{pianist.checkpoint_path}/model_checkpoint.pt')
    assert loaded.batch_key is None and loaded.model.n_batch == 1
    assert np.allclose(loaded.get_latent_representation(make_adata()), latent, atol=1e-5)


def test_pickled_model_round_trip_without_batch_key(tmp_path):
    # Loaded without a checkpoint, the Composer keeps the model pickled with it rather than rebuilding it
    pianist = make_composer(tmp_path, batch_key=None)
    pianist.run_pipeline()
    latent = pianist.get_latent_representation()
    pianist.save(tmp_path / 'pianist.pkl')
    unpickled = Composer.load(tmp_path / 'pianist.pkl')
    assert unpickled.batch_key is None and unpickled.model.n_batch == 1
    assert np.allclose(unpickled.get_latent_representation(make_adata()), latent, atol=1e-5)


@GPU
def test_compiled_gpu_training_without_batch_key(tmp_path):
    pianist = make_composer(tmp_path, memory_mode='GPU', compile_model=True, batch_key=None)
    pianist.run_pipeline()
    assert np.isfinite(pianist.get_latent_representation()).all()


@GPU
def test_compiled_gpu_training_with_single_category_batch_key(tmp_path):
    # A batch_key with one category is also a model with one batch
    adata = make_adata()
    adata.obs['batch'] = pd.Categorical(['a'] * N_CELLS)
    pianist = make_composer(tmp_path, adata=adata, memory_mode='GPU', compile_model=True)
    pianist.run_pipeline()
    assert pianist.model.n_batch == 1
    assert np.isfinite(pianist.get_latent_representation()).all()


@GPU
def test_compiled_gpu_training_with_gene_dispersion(tmp_path):
    # The compiled training step with one dispersion per gene
    pianist = make_composer(tmp_path, memory_mode='GPU', compile_model=True, dispersion='gene')
    pianist.run_pipeline()
    assert np.isfinite(pianist.get_latent_representation()).all()


def adata_with_genes_expressed(seed=0):
    """make_adata's cells with gene.counts, the number of genes expressed in each cell (a raw continuous covariate)."""
    adata = make_adata(seed=seed)
    adata.obs['gene.counts'] = np.asarray((adata.X > 0).sum(axis=1)).ravel().astype(np.float32)
    return adata


@pytest.mark.parametrize('memory_mode', ['CPU', 'GPU', 'SparseCPU'])
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_end_to_end_with_continuous_covariates(tmp_path, memory_mode, distribution):
    if memory_mode == 'GPU' and not torch.cuda.is_available():
        pytest.skip('needs a CUDA GPU')
    pianist = make_composer(tmp_path, adata=adata_with_genes_expressed(), continuous_covariate_keys=['gene.counts'],
                            memory_mode=memory_mode, distribution=distribution, early_stopping=True)
    pianist.run_pipeline()
    assert pianist.model.n_continuous_cov == 1
    latent = pianist.get_latent_representation()
    assert latent.shape == (N_CELLS, 4) and np.isfinite(latent).all()


def test_continuous_covariates_reach_the_decoder(tmp_path):
    # The augmented matrix ends with gene.counts' raw values, which the training step reads: other values, another loss
    adata = adata_with_genes_expressed()
    pianist = make_composer(tmp_path, adata=adata, continuous_covariate_keys=['gene.counts'])
    x_aug = pianist.prepare_data()[np.arange(8)]
    model = pianist.prepare_model()
    assert torch.equal(x_aug[:, -1].cpu(), torch.from_numpy(adata.obs['gene.counts'].to_numpy()[:8]))

    model.eval()
    with torch.no_grad():
        torch.manual_seed(0)
        loss = model.training_step(x_aug.to(model.device), torch.tensor(1.0))['loss']
        shifted = x_aug.clone()
        shifted[:, -1] += 10.0
        torch.manual_seed(0)
        shifted_loss = model.training_step(shifted.to(model.device), torch.tensor(1.0))['loss']
    assert not torch.isclose(loss, shifted_loss)


def test_end_to_end_with_zinb(tmp_path):
    pianist = make_composer(tmp_path, distribution='zinb')
    pianist.run_pipeline()
    assert pianist.model.distribution == 'zinb'
    latent = pianist.get_latent_representation()
    assert latent.shape == (N_CELLS, 4) and np.isfinite(latent).all()


def test_trains_on_scvi_split(tmp_path):
    pianist = make_composer(tmp_path, random_seed=3)
    pianist.run_pipeline()
    train, validation = pianist.train_indices, pianist.validation_indices
    assert (len(train), len(validation)) == (180, 20)
    assert sorted(np.concatenate([train, validation]).tolist()) == list(range(N_CELLS))

    # The split depends only on the random seed
    other = make_composer(tmp_path / 'other', random_seed=3)
    other.run_pipeline()
    assert (other.train_indices == train).all() and (other.validation_indices == validation).all()


@pytest.mark.parametrize('memory_mode', [
    'CPU', 'SparseCPU', 'backed',
    pytest.param('GPU', marks=GPU), pytest.param('SparseGPU', marks=GPU),
])
def test_end_to_end_with_early_stopping(tmp_path, memory_mode):
    # Every memory mode, since scVI's split adds a dataset subset; backed mode reads an h5ad written to tmp_path
    adata = make_adata()
    if memory_mode == 'backed':
        adata.write_h5ad(tmp_path / 'counts.h5ad')
        adata = ad.read_h5ad(tmp_path / 'counts.h5ad', backed='r')
    pianist = make_composer(tmp_path, adata=adata, memory_mode=memory_mode, early_stopping=True)
    pianist.run_pipeline()
    latent = pianist.get_latent_representation()
    assert latent.shape == (N_CELLS, 4) and np.isfinite(latent).all()


def test_epochs_heuristic_only_without_max_epochs(tmp_path, monkeypatch):
    # The heuristic can warn about a 1-epoch default, which would be wrong when max_epochs is given
    def fail(n_cells):
        raise AssertionError('scvi_max_epochs called although max_epochs was given')
    monkeypatch.setattr('piano.utils.composer.scvi_max_epochs', fail)
    assert make_composer(tmp_path, max_epochs=3).max_epochs == 3


def test_early_stopping_stops_after_patience(tmp_path):
    # The first epoch improves on no previous score; with an unreachable min_delta no later one does
    pianist = make_composer(
        tmp_path, max_epochs=10, early_stopping=True, patience=2, min_delta=1e9, checkpoint_every_n_epochs=1,
    )
    pianist.run_pipeline()
    # Epoch checkpoints, after the initial weights (epoch -1): epoch 0 improves, 1 and 2 do not, so training stops after 2
    checkpoints = sorted(p.name for p in (tmp_path / 'checkpoints').glob('model_epoch=*.pt'))
    assert checkpoints == ['model_epoch=-1.pt', 'model_epoch=0.pt', 'model_epoch=1.pt', 'model_epoch=2.pt']


def test_keeps_last_epoch_weights(tmp_path):
    # As scvi-tools, the trained model is the last epoch's, not the best epoch's
    pianist = make_composer(tmp_path, max_epochs=3, checkpoint_every_n_epochs=1)
    pianist.run_pipeline()
    last = torch.load(tmp_path / 'checkpoints' / 'model_epoch=2.pt')
    final = torch.load(tmp_path / 'checkpoints' / 'model_checkpoint.pt')
    assert final.keys() == last.keys() and all(torch.equal(final[k], last[k]) for k in final)


def test_optimizer_has_scvi_settings(tmp_path):
    pianist = make_composer(tmp_path, lr=3e-3)
    pianist.prepare_model()
    optimizer = pianist._scvi_optimizer()
    assert isinstance(optimizer, torch.optim.Adam) and not isinstance(optimizer, torch.optim.AdamW)
    group = optimizer.param_groups[0]
    assert (group['lr'], group['eps'], group['weight_decay']) == (3e-3, 0.01, 1e-6)


@pytest.mark.parametrize('matmul_precision', [None, 'highest'])
def test_training_runs_at_the_composers_matmul_precision(tmp_path, matmul_precision, monkeypatch):
    # scVI training, like PIANO's, runs inside the Composer's precision scope (TF32 by default, FP32 when asked); the
    # caller's setting is restored afterwards
    pianist = make_composer(tmp_path, matmul_precision=matmul_precision)
    pianist.prepare_data()
    pianist.prepare_model()
    seen = []
    monkeypatch.setattr(pianist, '_train_scvi', lambda: seen.append(torch.get_float32_matmul_precision()))
    # A caller setting different from both choices, so the scope is visible either way
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('medium')
    try:
        pianist.train()
        assert seen == [matmul_precision or 'high']
        assert torch.get_float32_matmul_precision() == 'medium'
    finally:
        torch.set_float32_matmul_precision(previous)


# ---------------------------------------------------------------------------
# Per-epoch metrics as scvi-tools computes and names them (Composer.history), and its early stopping
# ---------------------------------------------------------------------------
TRAINING_METRICS = {'train_loss', 'elbo_train', 'reconstruction_loss_train', 'kl_local_train', 'kl_global_train'}
VALIDATION_METRICS = {'validation_loss', 'elbo_validation', 'reconstruction_loss_validation', 'kl_local_validation',
                      'kl_global_validation'}


@pytest.mark.parametrize('early_stopping, expected', [(False, TRAINING_METRICS),
                                                      (True, TRAINING_METRICS | VALIDATION_METRICS)])
def test_history_has_each_epochs_metrics(tmp_path, early_stopping, expected):
    # The validation metrics only when the validation set is scored (with early stopping), as in scvi-tools
    pianist = make_composer(tmp_path, max_epochs=3, early_stopping=early_stopping, patience=10)
    assert pianist.history is None  # Before training
    pianist.run_pipeline()
    assert set(pianist.history) == expected
    assert all(len(values) == 3 and all(np.isfinite(values)) for values in pianist.history.values())
    # The ELBO is the mean reconstruction loss plus the mean KL divergence (float32), the global KL term is 0
    for name in ('train', 'validation') if early_stopping else ('train',):
        rec, kl = (np.float32(pianist.history[f'{k}_{name}']) for k in ('reconstruction_loss', 'kl_local'))
        assert (np.float32(pianist.history[f'elbo_{name}']) == rec + kl).all()
        assert pianist.history[f'kl_global_{name}'] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize('name, training, n_cells', [('train', True, 180), ('validation', False, 20)])
def test_history_holds_float32_means_over_cells(tmp_path, name, training, n_cells):
    # Each minibatch's summed losses (and its mean loss, weighted by the batch size) are added up in float32 in
    # minibatch order and divided by the number of cells of the set (scVI's split), as scvi-tools does
    pianist = make_composer(tmp_path, max_epochs=1, early_stopping=True, patience=10)
    pianist.prepare_data()
    pianist.prepare_model()
    batches = []
    training_step = pianist.model.training_step
    def recording_training_step(batch, kld_weight, adv_weight=None):
        losses = training_step(batch, kld_weight, adv_weight)
        if pianist.model.training == training:
            batches.append((batch.shape[0], {k: v.detach().cpu().numpy() for k, v in losses.items()}))
        return losses
    pianist.model.training_step = recording_training_step
    pianist.train()

    sums = {k: np.float32(0) for k in ('reconstruction', 'kl', 'loss')}
    for batch_size, losses in batches:
        sums['reconstruction'] += losses['reconstruction']
        sums['kl'] += losses['kl']
        sums['loss'] += losses['loss'] * np.float32(batch_size)
    assert sum(n for n, _ in batches) == n_cells
    assert pianist.history[f'reconstruction_loss_{name}'] == [sums['reconstruction'] / np.float32(n_cells)]
    assert pianist.history[f'kl_local_{name}'] == [sums['kl'] / np.float32(n_cells)]
    assert pianist.history[f'{name}_loss'] == [sums['loss'] / np.float32(n_cells)]


def test_history_is_none_in_a_composer_pickled_before_it_existed(tmp_path):
    # Such a Composer has no history attribute of its own: it reads the class default
    pianist = make_composer(tmp_path)
    del pianist.history
    assert pianist.history is None


def test_early_stopping_compares_in_float32():
    # An ELBO one float32 step below the best improves on it by 2**-24, less than min_delta = 4e-8 in float64, but
    # adding min_delta in float32 rounds back to the best: no improvement, as in scvi-tools
    early_stopping = ScviEarlyStopping(min_delta=4e-8, patience=2)
    for elbo in (1.0, float(np.float32(1) - np.float32(2**-24))):
        early_stopping.record(elbo)
        assert not early_stopping.should_stop()
    assert early_stopping.n_epochs_no_improvement == 1


def test_early_stopping_waits_patience_epochs_after_the_last_improvement():
    # The count of epochs without improvement restarts at each improvement; training stops when it reaches patience
    early_stopping = ScviEarlyStopping(min_delta=0.5, patience=2)
    stops = []
    for elbo in [10.0, 9.8, 9.0, 8.9, 8.8]:
        early_stopping.record(elbo)
        stops.append(early_stopping.should_stop())
    assert stops == [False, False, False, False, True]


def test_early_stopping_stops_at_a_non_finite_validation_elbo(tmp_path):
    # As scvi-tools: a NaN validation ELBO stops training at once, not after patience epochs
    pianist = make_composer(tmp_path, max_epochs=5, early_stopping=True, patience=3)
    pianist.prepare_data()
    pianist.prepare_model()
    training_step = pianist.model.training_step
    def training_step_with_nan_validation(batch, kld_weight, adv_weight=None):
        losses = training_step(batch, kld_weight, adv_weight)
        if not pianist.model.training:
            losses['reconstruction'] = losses['reconstruction'] + float('nan')
        return losses
    pianist.model.training_step = training_step_with_nan_validation
    pianist.train()
    assert len(pianist.history['elbo_validation']) == 1


def test_save_load_round_trip_with_continuous_covariates(tmp_path):
    pianist = make_composer(tmp_path, adata=adata_with_genes_expressed(), continuous_covariate_keys=['gene.counts'])
    pianist.run_pipeline()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', model_checkpoint_path=f'{pianist.checkpoint_path}/model_checkpoint.pt')
    assert loaded.model.n_continuous_cov == 1
    state, loaded_state = pianist.model.state_dict(), loaded.model.state_dict()
    assert state.keys() == loaded_state.keys() and all(torch.equal(state[k].cpu(), loaded_state[k].cpu()) for k in state)


@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_save_load_round_trip(tmp_path, distribution):
    pianist = make_composer(tmp_path, distribution=distribution)
    pianist.run_pipeline()
    latent = pianist.get_latent_representation()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', model_checkpoint_path=f'{pianist.checkpoint_path}/model_checkpoint.pt')
    assert isinstance(loaded.model, EtudeSCVI) and loaded.model.distribution == distribution
    assert np.allclose(loaded.get_latent_representation(make_adata()), latent, atol=1e-5)


def test_save_load_round_trip_with_gene_dispersion(tmp_path):
    # The loaded Composer rebuilds its model with one dispersion per gene and loads the trained weights
    pianist = make_composer(tmp_path, dispersion='gene')
    pianist.run_pipeline()
    latent = pianist.get_latent_representation()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', model_checkpoint_path=f'{pianist.checkpoint_path}/model_checkpoint.pt')
    assert loaded.dispersion == 'gene' and loaded.model.log_dispersion.shape == (N_GENES,)
    assert np.allclose(loaded.get_latent_representation(make_adata()), latent, atol=1e-5)


def test_composer_pickled_before_dispersion_existed_builds_one_per_gene_and_batch(tmp_path):
    # A Composer pickled by an older version of piano has no dispersion attribute: Composer.load (through its
    # allowlisted unpickler) fills in 'gene-batch', the only dispersion then, and rebuilds its model with it
    pianist = make_composer(tmp_path)
    pianist.run_pipeline()
    latent = pianist.get_latent_representation()
    del pianist.dispersion
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', model_checkpoint_path=f'{pianist.checkpoint_path}/model_checkpoint.pt')
    assert 'dispersion' in loaded.__dict__ and loaded.dispersion == 'gene-batch'
    assert loaded.model.dispersion == 'gene-batch' and loaded.model.log_dispersion.shape == (N_GENES, 2)
    assert np.allclose(loaded.get_latent_representation(make_adata()), latent, atol=1e-5)


@GPU
def test_compiled_gpu_training(tmp_path):
    # PIANO's fast path: data on the GPU and a compiled training step, with scVI's last partial batch (180 = 2 x 64 + 52)
    pianist = make_composer(tmp_path, memory_mode='GPU', compile_model=True, early_stopping=True)
    pianist.run_pipeline()
    latent = pianist.get_latent_representation()
    assert latent.shape == (N_CELLS, 4) and np.isfinite(latent).all()


# ---------------------------------------------------------------------------
# train_size: scVI's training fraction, None (scVI's default split, the default) or a number in (0, 1]
# ---------------------------------------------------------------------------
def make_piano_mode_composer(tmp_path, **kwargs):
    return Composer(make_adata(), categorical_covariate_keys=['batch'], memory_mode='CPU', batch_size=64,
                    outdir=str(tmp_path), **kwargs)


def test_train_size_is_none_by_default(tmp_path):
    assert make_composer(tmp_path).train_size is None
    assert make_piano_mode_composer(tmp_path).train_size is None


@pytest.mark.parametrize('train_size, expected', [(0.8, (160, 40)), (np.float32(0.8), (161, 39))])
def test_trains_on_the_split_of_train_size(tmp_path, train_size, expected):
    # np.float32(0.8) is stored as the Python float 0.800000011920929, so it trains on 161 cells, as in scvi-tools
    pianist = make_composer(tmp_path, train_size=train_size, random_seed=3)
    pianist.run_pipeline()
    train, validation = pianist.train_indices, pianist.validation_indices
    assert (len(train), len(validation)) == expected
    assert sorted(np.concatenate([train, validation]).tolist()) == list(range(N_CELLS))


@pytest.mark.parametrize('train_size', [1, np.int64(1), 0.8, np.float32(0.8)])
def test_train_size_numbers_are_stored_as_floats(tmp_path, train_size):
    pianist = make_composer(tmp_path, train_size=train_size)
    assert type(pianist.train_size) is float and pianist.train_size == float(train_size)


@pytest.mark.parametrize('train_size', [
    0, 0.0, -0.1, 1.5, 2, True, False, np.bool_(True), '0.8', float('nan'), float('inf'), np.array([0.8]),
    fractions.Fraction(4, 5),
])
def test_invalid_train_size_raises(tmp_path, train_size):
    # Stricter than scvi-tools, which reads 0, 0.0 and False as its default split, True as 1.0 and '0.8' as 0.8
    with pytest.raises(ValueError, match='train_size'):
        make_composer(tmp_path, train_size=train_size)


@pytest.mark.parametrize('train_size', [True, 1.5])
def test_invalid_train_size_error_shows_the_value(tmp_path, train_size):
    with pytest.raises(ValueError, match=rf'train_size.*{train_size}'):
        make_composer(tmp_path, train_size=train_size)


def test_train_size_in_piano_mode_raises(tmp_path):
    # PIANO mode trains on all cells and holds none out for validation
    with pytest.raises(ValueError, match=r"train_size.*mode='scvi'"):
        make_piano_mode_composer(tmp_path, train_size=0.8)


@pytest.mark.parametrize('kwargs', [{'early_stopping': True}, {'checkpoint_epochs': [1]}])
def test_train_size_without_validation_cells_raises(tmp_path, kwargs):
    # train_size=1.0 leaves no validation cells of 200, which early stopping and checkpoint_epochs score
    with pytest.raises(ValueError, match='train_size'):
        make_composer(tmp_path, train_size=1.0, **kwargs)


def test_train_size_leaving_a_one_cell_minibatch_raises(tmp_path):
    # 0.5 of 129 cells gives 65 training cells, minibatches of 64 and 1: scvi-tools 1.4.2 fails in its first training
    # step on such a split (batch normalization on one cell), so piano raises at creation
    with pytest.raises(ValueError) as error:
        make_composer(tmp_path, adata=make_adata(n_cells=129), train_size=0.5, batch_size=64, drop_last=False)
    assert 'train_size' in str(error.value) and 'batch_size' in str(error.value)


def test_train_size_one_cell_check_lets_drop_last_drop_it(tmp_path):
    # With drop_last=True the 1-cell minibatch is not trained on, so the same split is fine
    pianist = make_composer(tmp_path, adata=make_adata(n_cells=129), train_size=0.5, batch_size=64, drop_last=True)
    assert pianist.train_size == 0.5


def test_train_size_leaving_a_two_cell_minibatch_trains(tmp_path):
    # 0.5 of 131 cells gives 66 training cells, minibatches of 64 and 2, which train, as in scvi-tools
    pianist = make_composer(tmp_path, adata=make_adata(n_cells=131), train_size=0.5, batch_size=64, drop_last=False)
    pianist.run_pipeline()
    assert (len(pianist.train_indices), len(pianist.validation_indices)) == (66, 65)
    assert np.isfinite(pianist.get_latent_representation()).all()


def test_no_batches_error_in_scvi_mode_names_train_size(tmp_path):
    # The default split's 180 training cells hold no minibatch of 190 with drop_last=True, but train_size=1.0 (200
    # training cells) would hold one, so the message names train_size among the fixes
    with pytest.raises(ValueError, match='no batches.*train_size'):
        make_composer(tmp_path, batch_size=190, drop_last=True)


def test_composer_pickled_before_train_size_existed_trains_on_the_default_split(tmp_path):
    # A Composer pickled by an older version lacks train_size: it loads as None, scVI's default split, as it trained.
    # The state keeps its training AnnDatas (which pickles drop), so it can train
    state = dict(make_composer(tmp_path, random_seed=3).__dict__)
    del state['train_size']
    state['_init_params'] = {name: value for name, value in state['_init_params'].items() if name != 'train_size'}
    trainable = Composer.__new__(Composer)
    trainable.__setstate__(state)
    trainable.run_pipeline()
    assert (len(trainable.train_indices), len(trainable.validation_indices)) == (180, 20)
