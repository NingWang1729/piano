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

import os

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from piano import Composer
from piano.models import EtudeSCVI

N_CELLS = 200
N_GENES = 40
SEED = 3
# Small settings shared by scvi-tools and PIANO: 200 cells give scVI's split 180 training cells, so batches of 64, 64
# and a last partial batch of 52, and 20 validation cells
SETTINGS = {'n_hidden': 16, 'latent_size': 4, 'n_layers': 2, 'dropout_rate': 0.1, 'batch_size': 64}

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')

# Covariate setups: the batch alone, or the batch with a categorical covariate (strings, not a pandas Categorical, so
# both encode their categories sorted) and two continuous covariates (float64 and int64 columns, raw values)
COVARIATES = {
    'batch': {'categorical_covariate_keys': [], 'continuous_covariate_keys': []},
    'covariates': {'categorical_covariate_keys': ['donor'], 'continuous_covariate_keys': ['depth', 'n_genes']},
}


# Environment variables scvi.settings.seed sets (Lightning's seed records, JAX's flags)
SCVI_TOOLS_ENVIRONMENT = ('PL_GLOBAL_SEED', 'PL_SEED_WORKERS', 'XLA_FLAGS')


@pytest.fixture(autouse=True)
def restore_process_settings():
    """Undo the process-wide settings scvi.settings.seed and scvi-tools' training change, so later tests do not see them."""
    cudnn_flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    environment = {key: os.environ.get(key) for key in SCVI_TOOLS_ENVIRONMENT}
    yield
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_flags
    for key, value in environment.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


# ---------------------------------------------------------------------------
# Helpers: small counts, scvi-tools' SCVI trained on them, and PIANO's exact scVI mode with the same settings
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS, seed=0):
    """
    Poisson counts with a batch column (a pandas Categorical whose category order is not sorted and which has an unused
    category, both of which scvi-tools keeps), a donor column of strings and two continuous covariates.
    """
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)
    obs = pd.DataFrame(
        {
            'batch': pd.Categorical(rng.choice(['b', 'a'], n_cells), categories=['b', 'a', 'unused']),
            'donor': rng.choice(['d2', 'd1', 'd3'], n_cells),
            'depth': rng.normal(size=n_cells),
            'n_genes': (counts > 0).sum(axis=1).astype(np.int64),
        },
        index=[str(i) for i in range(n_cells)],
    )
    adata = ad.AnnData(X=csr_matrix(counts), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def train_scvi_tools(adata, distribution, covariates, max_epochs, early_stopping, accelerator, dispersion='gene-batch',
                     batch_key='batch', **early_stopping_kwargs):
    """
    scvi-tools' SCVI seeded with SEED and trained with SETTINGS (scvi-tools is only the reference here); batch_key=None
    leaves the batch out of setup_anndata, so all cells are one batch.
    """
    scvi = pytest.importorskip('scvi')
    scvi.settings.seed = SEED
    adata = adata.copy()  # setup_anndata adds its fields to the AnnData
    scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key, **COVARIATES[covariates])
    model = scvi.model.SCVI(
        adata, n_hidden=SETTINGS['n_hidden'], n_latent=SETTINGS['latent_size'], n_layers=SETTINGS['n_layers'],
        dropout_rate=SETTINGS['dropout_rate'], dispersion=dispersion, gene_likelihood=distribution,
    )
    model.train(
        max_epochs=max_epochs, batch_size=SETTINGS['batch_size'], accelerator=accelerator, devices=1,
        early_stopping=early_stopping, enable_progress_bar=False, **early_stopping_kwargs,
    )
    return model


def train_exact(adata, tmp_path, distribution, covariates, max_epochs, early_stopping, memory_mode, batch_key='batch',
                **kwargs):
    """PIANO's exact scVI mode with SETTINGS, seeded with SEED."""
    pianist = Composer(
        adata, mode='scvi', exact=True, batch_key=batch_key, memory_mode=memory_mode, distribution=distribution,
        max_epochs=max_epochs, early_stopping=early_stopping, random_seed=SEED, outdir=str(tmp_path / 'piano'),
        **COVARIATES[covariates], **SETTINGS, **kwargs,
    )
    pianist.run_pipeline()
    return pianist


def assert_same_as_scvi_tools(pianist, reference):
    """Trained weights, every per-epoch metric and the latent bit-identical to scvi-tools'."""
    # Weights after training, in EtudeSCVI's names
    expected = EtudeSCVI.state_dict_from_scvi(reference.module.state_dict(), pianist.model.distribution,
                                              pianist.model.dispersion)
    state = {k: v.cpu() for k, v in pianist.model.state_dict().items()}
    assert state.keys() == expected.keys()
    different = [k for k in state if not torch.equal(state[k], expected[k].cpu())]
    assert not different, f'weights differ: {different}'

    # Every epoch metric (kl_weight is a step log of the KL weight, not an epoch metric), so also the stopping epoch
    expected_history = {k: v[k].tolist() for k, v in reference.history_.items() if k != 'kl_weight'}
    assert pianist.history.keys() == expected_history.keys()
    different = [k for k in expected_history if pianist.history[k] != expected_history[k]]
    assert not different, f'metrics differ: {different}'

    assert np.array_equal(pianist.get_latent_representation(), reference.get_latent_representation())


def assert_trains_as_scvi_tools(tmp_path, monkeypatch, distribution='nb', covariates='batch', max_epochs=3,
                                early_stopping=False, memory_mode='CPU', adata=None, dispersion='gene-batch',
                                batch_key='batch', **early_stopping_kwargs):
    # scvi-tools may write logs to the working directory, so it runs in tmp_path; it trains first, and PIANO reseeds
    monkeypatch.chdir(tmp_path)
    adata = make_adata() if adata is None else adata
    # PIANO trains on the GPU whenever there is one, whatever the memory mode (which only says where the data live)
    accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'
    reference = train_scvi_tools(adata, distribution, covariates, max_epochs, early_stopping, accelerator, dispersion,
                                 batch_key, **{f'early_stopping_{k}': v for k, v in early_stopping_kwargs.items()})
    if memory_mode == 'backed':
        adata.write_h5ad(tmp_path / 'counts.h5ad')
        adata = ad.read_h5ad(tmp_path / 'counts.h5ad', backed='r')
    pianist = train_exact(adata, tmp_path, distribution, covariates, max_epochs, early_stopping, memory_mode,
                          batch_key=batch_key, dispersion=dispersion, **early_stopping_kwargs)
    assert_same_as_scvi_tools(pianist, reference)
    return pianist


# ---------------------------------------------------------------------------
# Bit for bit as scvi-tools 1.4.2 (on the GPU when there is one): weights, per-epoch metrics, stopping epoch and latent
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('covariates', COVARIATES)
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_trains_as_scvi_tools(tmp_path, monkeypatch, distribution, covariates):
    # Without early stopping scvi-tools never validates, so the history has training metrics only
    pianist = assert_trains_as_scvi_tools(tmp_path, monkeypatch, distribution, covariates)
    assert 'elbo_validation' not in pianist.history


@pytest.mark.parametrize('covariates', COVARIATES)
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_trains_as_scvi_tools_with_early_stopping(tmp_path, monkeypatch, distribution, covariates):
    # A large min_delta, so training stops before max_epochs: the validation passes draw random numbers, which later
    # epochs see, and the stopping epoch must be scvi-tools'
    pianist = assert_trains_as_scvi_tools(tmp_path, monkeypatch, distribution, covariates, max_epochs=20,
                                          early_stopping=True, patience=2, min_delta=5.0)
    assert len(pianist.history['elbo_validation']) < 20


def test_trains_as_scvi_tools_when_the_last_batch_moves_to_validation(tmp_path, monkeypatch):
    # 143 cells: scVI's split gives 129 training cells, a last batch of one, which moves to the validation set
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, adata=make_adata(n_cells=143), max_epochs=4, early_stopping=True)


def test_trains_as_scvi_tools_with_numeric_batch_labels(tmp_path, monkeypatch):
    # Batches 1 to 10 as integers: scvi-tools numbers them in numeric order (pandas' categories), 10 last, not as text
    adata = make_adata()
    adata.obs['batch'] = np.random.default_rng(1).integers(1, 11, N_CELLS)
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, adata=adata, max_epochs=2)


@pytest.mark.parametrize('memory_mode', ['SparseCPU', 'backed'])
def test_trains_as_scvi_tools_in_cpu_memory_modes(tmp_path, monkeypatch, memory_mode):
    # Each memory mode builds the same minibatches; backed mode reads an h5ad written to tmp_path
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, covariates='covariates', early_stopping=True,
                                memory_mode=memory_mode)


@GPU
@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU'])
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_trains_as_scvi_tools_on_gpu(tmp_path, monkeypatch, distribution, memory_mode):
    # On the GPU, dropout and the latent draws come from the GPU's generator, as in scvi-tools
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, distribution, 'covariates', max_epochs=20, early_stopping=True,
                                memory_mode=memory_mode, patience=2, min_delta=5.0)


@pytest.mark.parametrize('covariates', COVARIATES)
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_trains_as_scvi_tools_with_gene_dispersion(tmp_path, monkeypatch, distribution, covariates):
    # One inverse dispersion per gene for all batches (scvi-tools' SCVI default), with early stopping, so the
    # validation passes and the stopping epoch are compared too
    pianist = assert_trains_as_scvi_tools(tmp_path, monkeypatch, distribution, covariates, max_epochs=20,
                                          early_stopping=True, dispersion='gene', patience=2, min_delta=5.0)
    assert pianist.model.log_dispersion.shape == (N_GENES,)


@pytest.mark.parametrize('memory_mode', ['SparseCPU', 'backed'])
def test_trains_as_scvi_tools_with_gene_dispersion_in_cpu_memory_modes(tmp_path, monkeypatch, memory_mode):
    # One dispersion per gene in the other CPU memory modes; backed mode reads an h5ad written to tmp_path
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, covariates='covariates', early_stopping=True,
                                memory_mode=memory_mode, dispersion='gene')


@GPU
@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU'])
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_trains_as_scvi_tools_with_gene_dispersion_on_gpu(tmp_path, monkeypatch, distribution, memory_mode):
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, distribution, 'covariates', max_epochs=20, early_stopping=True,
                                memory_mode=memory_mode, dispersion='gene', patience=2, min_delta=5.0)


@pytest.mark.parametrize('covariates', COVARIATES)
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_trains_as_scvi_tools_without_batch_key(tmp_path, monkeypatch, distribution, covariates):
    # Without batch_key all cells are one batch, as in scvi-tools when setup_anndata gets none (with 'batch', no
    # covariates at all); early stopping, so the validation passes and the stopping epoch are compared too
    pianist = assert_trains_as_scvi_tools(tmp_path, monkeypatch, distribution, covariates, max_epochs=20,
                                          early_stopping=True, batch_key=None, patience=2, min_delta=5.0)
    assert pianist.model.n_batch == 1 and pianist.model.log_dispersion.shape == (N_GENES, 1)


def test_trains_as_scvi_tools_without_batch_key_with_gene_dispersion(tmp_path, monkeypatch):
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, covariates='covariates', early_stopping=True, batch_key=None,
                                dispersion='gene')


@pytest.mark.parametrize('memory_mode', ['SparseCPU', 'backed'])
def test_trains_as_scvi_tools_without_batch_key_in_cpu_memory_modes(tmp_path, monkeypatch, memory_mode):
    # Backed mode reads an h5ad written to tmp_path
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, covariates='covariates', early_stopping=True,
                                memory_mode=memory_mode, batch_key=None)


@GPU
@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU'])
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_trains_as_scvi_tools_without_batch_key_on_gpu(tmp_path, monkeypatch, distribution, memory_mode):
    assert_trains_as_scvi_tools(tmp_path, monkeypatch, distribution, 'covariates', max_epochs=20, early_stopping=True,
                                memory_mode=memory_mode, batch_key=None, patience=2, min_delta=5.0)


# ---------------------------------------------------------------------------
# Settings: exact defaults to False; exact=True turns compilation and TF32 off by default
# ---------------------------------------------------------------------------
def make_composer(tmp_path, **kwargs):
    kwargs = {'mode': 'scvi', 'batch_key': 'batch', 'memory_mode': 'CPU', 'outdir': str(tmp_path), **SETTINGS, **kwargs}
    return Composer(make_adata(), **kwargs)


@pytest.mark.parametrize('exact, expected', [(False, (False, True, 'high')), (True, (True, False, 'highest'))])
def test_exact_settings_defaults(tmp_path, exact, expected):
    # scVI mode without exact keeps compiling with TF32; exact=True needs uncompiled FP32 training, as scvi-tools'
    pianist = make_composer(tmp_path, **({'exact': True} if exact else {}))
    assert (pianist.exact, pianist.compile_model, pianist.matmul_precision) == expected


def test_exact_accepts_its_own_settings_passed_explicitly(tmp_path):
    pianist = make_composer(tmp_path, exact=True, compile_model=False, matmul_precision='HIGHEST')
    assert (pianist.compile_model, pianist.matmul_precision) == (False, 'highest')


@pytest.mark.parametrize('kwargs, match', [
    ({'mode': 'piano', 'batch_key': None, 'categorical_covariate_keys': ['batch']}, "mode='scvi'"),
    ({'compile_model': True}, 'compile_model=False'),
    ({'matmul_precision': 'high'}, "matmul_precision='highest'"),
    ({'matmul_precision': 'HIGH'}, "matmul_precision='highest'"),
    ({'random_seed': None}, 'random_seed'),
    ({'random_seed': -1}, 'random_seed'),
    ({'random_seed': 2**32}, 'random_seed'),
    ({'random_seed': True}, 'random_seed'),
    ({'shuffle': False}, 'shuffle=True'),
])
def test_exact_settings_that_cannot_be_honoured_raise(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_composer(tmp_path, exact=True, **kwargs)


def test_exact_outside_scvi_mode_names_only_the_mode(tmp_path):
    # scVI mode needs no batch_key, so the message asks for the mode alone
    with pytest.raises(ValueError, match=r"so it needs mode='scvi': set mode='scvi', or leave exact=False"):
        make_composer(tmp_path, exact=True, mode='piano', batch_key=None, categorical_covariate_keys=['batch'])


def test_exact_needs_one_anndata(tmp_path):
    # scvi-tools trains on one AnnData; several would need their own category order
    with pytest.raises(ValueError, match='one AnnData'):
        Composer([make_adata(), make_adata(seed=1)], mode='scvi', exact=True, batch_key='batch', memory_mode='CPU',
                 outdir=str(tmp_path), **SETTINGS)


@pytest.mark.parametrize('column, value', [('batch', np.nan), ('donor', None), ('donor', 'Unknown')])
def test_exact_refuses_unlabeled_categorical_values(tmp_path, column, value):
    # PIANO encodes missing and unlabeled values as zeros, scvi-tools as a category (or fails), so they cannot match
    adata = make_adata()
    values = adata.obs[column].astype(object)
    values.iloc[0] = value
    adata.obs[column] = values.astype('category') if column == 'batch' else values
    with pytest.raises(ValueError, match=column):
        Composer(adata, mode='scvi', exact=True, batch_key='batch', categorical_covariate_keys=['donor'],
                 memory_mode='CPU', outdir=str(tmp_path), **SETTINGS)


def process_settings():
    """The process-wide settings exact training and inference change while they run."""
    return (torch.get_rng_state(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
            torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision())


def test_exact_training_and_inference_restore_the_callers_settings(tmp_path):
    # The random state, cuDNN flags, deterministic algorithms and matmul precision the caller had before train(), and
    # the latter after get_latent_representation() (set at creation by deterministic=True, unlike scvi-tools' settings)
    pianist = make_composer(tmp_path, exact=True, max_epochs=1)
    pianist.prepare_data()
    pianist.prepare_model()
    before = process_settings()
    pianist.train()
    after_training = process_settings()
    pianist.get_latent_representation()
    after_inference = process_settings()
    # Training draws from the state prepare_model() left, not the caller's; inference draws as scvi-tools' does (each
    # DataLoader takes a seed), so only the other settings are restored there
    assert torch.equal(after_training[0], before[0])
    assert after_training[1:] == before[1:] and after_inference[1:] == before[1:]


def test_exact_composer_round_trips_through_save_and_load(tmp_path):
    # The loaded Composer is still exact and embeds as before, with scvi-tools' inference minibatches
    pianist = train_exact(make_adata(), tmp_path, 'nb', 'covariates', max_epochs=2, early_stopping=False,
                          memory_mode='CPU')
    latent = pianist.get_latent_representation()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', model_checkpoint_path=f'{pianist.checkpoint_path}/model_checkpoint.pt',
                           device=pianist.device)
    assert loaded.exact and loaded.model.exact
    assert np.array_equal(loaded.exact_training_rng_state, pianist.exact_training_rng_state)
    assert np.array_equal(loaded.get_latent_representation(make_adata()), latent)


def test_exact_refuses_the_unlabeled_value_as_an_unused_category(tmp_path):
    # A pandas Categorical keeps unused categories, which scvi-tools numbers; PIANO would also map the value to zeros
    adata = make_adata()
    adata.obs['batch'] = adata.obs['batch'].cat.add_categories(['Unknown'])
    with pytest.raises(ValueError, match="'batch'"):
        Composer(adata, mode='scvi', exact=True, batch_key='batch', memory_mode='CPU', outdir=str(tmp_path), **SETTINGS)


# ---------------------------------------------------------------------------
# End to end without scvi-tools: exact training runs in every memory mode, and the same seed gives the same model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'backed', pytest.param('GPU', marks=GPU),
                                         pytest.param('SparseGPU', marks=GPU)])
def test_exact_end_to_end(tmp_path, memory_mode):
    # Backed mode reads an h5ad written to tmp_path
    adata = make_adata()
    if memory_mode == 'backed':
        adata.write_h5ad(tmp_path / 'counts.h5ad')
        adata = ad.read_h5ad(tmp_path / 'counts.h5ad', backed='r')
    latents = []
    for run in ('first', 'second'):
        pianist = train_exact(adata, tmp_path / run, 'nb', 'covariates', max_epochs=2, early_stopping=True,
                              memory_mode=memory_mode)
        latents.append(pianist.get_latent_representation())
    assert latents[0].shape == (N_CELLS, SETTINGS['latent_size']) and np.isfinite(latents[0]).all()
    assert np.array_equal(latents[0], latents[1])
    assert len(pianist.history['train_loss']) == 2


# ---------------------------------------------------------------------------
# Data loading workers, which the command-line scripts use in every memory mode not on the GPU (CPU, SparseCPU and
# backed), do not change exact training
# ---------------------------------------------------------------------------
# Coverage only (passes before the command-line scripts had an exact mode)
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'backed'])
def test_exact_training_with_workers_is_bit_identical_to_without(tmp_path, memory_mode):
    # Early stopping scores the validation cells every epoch, so its loader runs with workers too
    adata = make_adata()
    if memory_mode == 'backed':
        adata.write_h5ad(tmp_path / 'counts.h5ad')
        adata = ad.read_h5ad(tmp_path / 'counts.h5ad', backed='r')
    runs = {}
    for num_workers in (0, 2):
        runs[num_workers] = train_exact(adata, tmp_path / f'workers_{num_workers}', 'nb', 'covariates', max_epochs=2,
                                        early_stopping=True, memory_mode=memory_mode, num_workers=num_workers)
    without, with_workers = runs[0], runs[2]
    for key, value in without.model.state_dict().items():
        assert torch.equal(value, with_workers.model.state_dict()[key]), key
    assert without.history == with_workers.history
    assert np.array_equal(without.get_latent_representation(), with_workers.get_latent_representation())
