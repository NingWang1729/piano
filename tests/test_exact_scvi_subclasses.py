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
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix

import piano
from piano import Composer
from piano.models import EtudeSCVI

N_CELLS = 64
N_GENES = 30
SEED = 3
# A small network, a categorical covariate besides the batch and one continuous covariate
ARCH = {'n_hidden': 16, 'latent_size': 4, 'n_layers': 2, 'n_continuous_cov': 1}
N_CATS_PER_COV = (4,)
# Small Composer settings: one epoch on 64 cells (scVI's split gives 58 training cells: batches of 32 and 26)
COMPOSER_SETTINGS = {'n_hidden': 16, 'latent_size': 4, 'n_layers': 2, 'batch_size': 32, 'max_epochs': 1,
                     'memory_mode': 'CPU', 'compile_model': False, 'random_seed': SEED}

# Float tolerance: the same model computed with a different order of operations (the differences seen are a few float32
# ulps, about 2e-7 relative)
TOLERANCE = {'rtol': 1e-5, 'atol': 1e-5}


@pytest.fixture(autouse=True)
def restore_process_settings():
    """Undo the process-wide settings that deterministic or exact training change, so later tests do not see them."""
    cudnn_flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    algorithms, precision = torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision()
    yield
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_flags
    torch.use_deterministic_algorithms(algorithms)
    torch.set_float32_matmul_precision(precision)


# ---------------------------------------------------------------------------
# Helpers. The exact classes are imported inside the tests, so this file is collected (and its other tests run) where
# they do not exist
# ---------------------------------------------------------------------------
def exact_module_class():
    from piano.models.scvi_models import ExactEtudeSCVI
    return ExactEtudeSCVI


def exact_plan_class():
    from piano.core.training_plans import ExactScviTrainingPlan
    return ExactScviTrainingPlan


def make_module(module_class, n_batch, distribution='nb', dispersion='gene-batch', seed=0):
    """A module of the small network, its initial weights drawn from the given seed."""
    torch.manual_seed(seed)
    return module_class(N_GENES, n_batch, N_CATS_PER_COV, distribution=distribution, dispersion=dispersion, **ARCH)


def augmented_matrix(n_batch, seed=1):
    """
    PIANO's augmented matrix of N_CELLS cells: [counts | one-hot batch | one-hot covariate | continuous covariate].
    Counts at rate 0.7 have both zeros and positive counts, so both ZINB cases are used.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.poisson(torch.full((N_CELLS, N_GENES), 0.7), generator=g)
    categories = [torch.randint(0, n, (N_CELLS,), generator=g) for n in (n_batch, *N_CATS_PER_COV)]
    one_hots = [F.one_hot(c, n).float() for c, n in zip(categories, (n_batch, *N_CATS_PER_COV))]
    continuous = torch.randn(N_CELLS, 1, generator=g)
    return torch.cat([x, *one_hots, continuous], dim=1)


def make_adata(n_cells=N_CELLS, seed=0):
    """Poisson counts with a batch column and a donor column."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)
    obs = pd.DataFrame({'batch': rng.choice(['b', 'a'], n_cells), 'donor': rng.choice(['d2', 'd1', 'd3'], n_cells)},
                       index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(counts), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(tmp_path, exact, **kwargs):
    """A scVI-mode Composer of the small settings, its model built; fast or exact."""
    pianist = Composer(make_adata(), mode='scvi', exact=exact, batch_key='batch', categorical_covariate_keys=['donor'],
                       outdir=str(tmp_path), **COMPOSER_SETTINGS, **kwargs)
    pianist.prepare_data()
    pianist.prepare_model()
    return pianist


def make_model(exact, **kwargs):
    """Return an SCVI model of the small settings, with donor as a categorical covariate; fast or exact."""
    import piano.model  # Here, so this file is collected where the module does not exist
    return piano.model.SCVI(make_adata(), batch_key='batch', categorical_covariate_keys=['donor'], exact=exact,
                            n_hidden=16, n_latent=4, n_layers=2, memory_mode='CPU', compile_model=False,
                            random_seed=SEED, **kwargs)


def train_one_epoch(model):
    """Train model for one epoch on the CPU: scVI's split gives 58 training cells, batches of 32 and 26."""
    model.train(max_epochs=1, batch_size=32, accelerator='cpu')


def backend_settings():
    """The process-wide torch settings the exact training sets to scvi-tools' (cuDNN flags, deterministic algorithms)."""
    return (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
            torch.are_deterministic_algorithms_enabled())


# ---------------------------------------------------------------------------
# The fast and exact modules: the same weights, so the same losses up to the order of float operations
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('distribution, dispersion, n_batch', [
    ('nb', 'gene-batch', 3), ('zinb', 'gene-batch', 3), ('zinb', 'gene-batch', 1), ('nb', 'gene', 3),
])
def test_fast_and_exact_modules_hold_the_same_weights_and_give_the_same_losses(distribution, dispersion, n_batch):
    # The exact module draws other initial weights (it also draws scvi-tools' unused layers), but holds the same
    # tensors, so each loads the other's weights
    exact_class = exact_module_class()
    fast = make_module(EtudeSCVI, n_batch, distribution, dispersion)
    exact = make_module(exact_class, n_batch, distribution, dispersion)
    assert {k: v.shape for k, v in fast.state_dict().items()} == {k: v.shape for k, v in exact.state_dict().items()}
    fast.load_state_dict(exact.state_dict())

    # In eval mode the latent draw is the only random step: the same draw for both
    x_aug, kl_weight = augmented_matrix(n_batch), torch.tensor(0.5)
    fast.eval()
    exact.eval()
    with torch.no_grad():
        torch.manual_seed(3)
        fast_losses = fast.training_step(x_aug, kl_weight)
        torch.manual_seed(3)
        exact_losses = exact.training_step(x_aug, kl_weight)
    for key in ('loss', 'reconstruction', 'kl'):
        assert torch.allclose(fast_losses[key], exact_losses[key], **TOLERANCE), key


@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_fast_and_exact_modules_load_the_same_scvi_tools_weights(distribution):
    # One scvi-tools VAE's weights load into both classes (strictly), giving the same tensors
    exact_class = exact_module_class()
    vae_module = pytest.importorskip('scvi.module')
    torch.manual_seed(0)
    reference = vae_module.VAE(
        N_GENES, n_batch=3, n_labels=1, n_cats_per_cov=list(N_CATS_PER_COV), n_layers=ARCH['n_layers'],
        n_hidden=ARCH['n_hidden'], n_latent=ARCH['latent_size'], gene_likelihood=distribution, dispersion='gene-batch',
        n_continuous_cov=ARCH['n_continuous_cov'],
    )
    fast = make_module(EtudeSCVI, 3, distribution, seed=1)
    exact = make_module(exact_class, 3, distribution, seed=2)
    fast.load_scvi_state_dict(reference.state_dict())
    exact.load_scvi_state_dict(reference.state_dict())
    fast_state, exact_state = fast.state_dict(), exact.state_dict()
    assert fast_state.keys() == exact_state.keys()
    assert all(torch.equal(fast_state[k], exact_state[k]) for k in fast_state)


# ---------------------------------------------------------------------------
# Which classes exact and fast scVI mode build and train with
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('exact', [False, True])
def test_composer_builds_the_module_of_its_mode(tmp_path, exact):
    # Exact mode builds the exact subclass, fast mode the base class itself; exact is a class constant of each
    exact_class = exact_module_class()
    model = make_composer(tmp_path, exact).model
    assert type(model) is (exact_class if exact else EtudeSCVI)
    assert model.exact is exact and type(model).exact is exact


@pytest.mark.parametrize('exact', [False, True])
def test_scvi_model_class_builds_the_module_of_its_mode(monkeypatch, exact):
    # piano.model.SCVI builds its module at creation. It does not expose it yet, so the test reads it from the model's
    # private state (the torch module the class holds)
    import piano.model
    exact_class = exact_module_class()
    monkeypatch.setattr(piano.settings, 'seed', SEED)
    model = piano.model.SCVI(make_adata(), batch_key='batch', exact=exact, compile_model=False, n_hidden=16,
                             n_latent=4, n_layers=2)
    assert type(model._model_state.network) is (exact_class if exact else EtudeSCVI)


@pytest.mark.parametrize('exact', [False, True])
def test_only_exact_models_train_with_the_exact_plan(monkeypatch, exact):
    # The exact plan's two hooks are wrapped to record their calls (and do what they did): exact training calls each
    # once, fast training neither
    plan = exact_plan_class()
    calls = {'training_context': 0, 'loaders': 0}

    def recording(name):
        original = getattr(plan, name)

        # A plain function: it forwards whatever the caller passes, for class or instance hooks
        def hook(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)
        return hook

    for name in calls:
        monkeypatch.setattr(plan, name, recording(name))
    model = make_model(exact)
    train_one_epoch(model)
    expected = int(exact)
    assert calls == {'training_context': expected, 'loaders': expected}
    assert len(model.history['train_loss']) == 1


# Coverage only (passes before the exact training plan was a subclass)
def test_fast_training_leaves_the_backend_settings_alone(monkeypatch):
    # Every training step of fast scVI mode sees the settings of the model's deterministic option, not the cuDNN
    # settings of scvi-tools that exact training sets. With deterministic=False train() leaves cudnn.benchmark alone, so
    # a step inside scvi-tools' settings would see benchmark on (the autouse fixture restores it). The expected settings
    # are those deterministic=False sets, as train() sets them
    from piano.core.torch_settings import set_deterministic
    model = make_model(exact=False, deterministic=False)
    torch.backends.cudnn.benchmark = False
    set_deterministic(False)
    expected = backend_settings()
    seen = []
    training_step = EtudeSCVI.training_step

    def recording_training_step(self, *args, **kwargs):
        seen.append(backend_settings())
        return training_step(self, *args, **kwargs)

    monkeypatch.setattr(EtudeSCVI, 'training_step', recording_training_step)
    train_one_epoch(model)
    assert seen and all(settings == expected for settings in seen)


def test_exact_composer_loads_with_the_exact_module(tmp_path):
    # Composer.load unpickles the saved model (no checkpoint given), so the exact class must be on its allowlist
    exact_class = exact_module_class()
    pianist = make_composer(tmp_path, exact=True)
    pianist.train()
    pianist.save(tmp_path / 'pianist.pkl')
    # Loaded on the device it trained on, so both latents come from the same kernels
    loaded = Composer.load(tmp_path / 'pianist.pkl', device=pianist.device)
    assert type(loaded.model) is exact_class and loaded.model.exact
    assert np.array_equal(loaded.get_latent_representation(make_adata()), pianist.get_latent_representation())
