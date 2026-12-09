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

# Tests of the model classes' read-only properties for inspecting a model: its genes (var_names), its network (module)
# and the best epoch of its last training call (best_epoch).

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 64
N_GENES = 12
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
TRAINING = {'max_epochs': 2, 'batch_size': 16, 'accelerator': 'cpu'}
CLASSES = {'SCVI': piano.model.SCVI, 'PIANO': piano.model.PIANO}


def make_adata(seed=0, genes=None):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': np.resize(['a', 'b'], N_CELLS)}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    # Gene names in no sorted order, so an order change would show
    adata.var_names = genes if genes is not None else [f'gene_{(7 * i) % N_GENES}' for i in range(N_GENES)]
    return adata


@pytest.fixture(params=list(CLASSES))
def model_class(request):
    return CLASSES[request.param]


def make_model(model_class, adata=None, **kwargs):
    return model_class(make_adata() if adata is None else adata, batch_key='batch', **{**SMALL, **kwargs})


# ---------------------------------------------------------------------------
# var_names: the model's genes, in order
# ---------------------------------------------------------------------------
def test_var_names_are_the_training_genes_in_order(model_class):
    adata = make_adata()
    var_names = make_model(model_class, adata).var_names

    assert isinstance(var_names, pd.Index)
    assert list(var_names) == list(adata.var_names)


def test_var_names_of_several_anndatas_are_their_genes(model_class):
    # Every training AnnData holds the same genes in the same order
    adatas = [make_adata(0), make_adata(1)]
    assert list(make_model(model_class, adatas).var_names) == list(adatas[0].var_names)


def test_var_names_are_kept_by_save_and_load_without_adata(model_class, tmp_path):
    model = make_model(model_class)
    model.save(tmp_path / 'model')
    loaded = model_class.load(tmp_path / 'model', accelerator='cpu')

    assert loaded.adata is None
    assert list(loaded.var_names) == list(model.var_names)


def test_var_names_are_a_new_index_at_each_read(model_class):
    model = make_model(model_class)
    first = model.var_names
    # Changing one read in place leaves the next read as it was
    first.name = 'genes'

    assert model.var_names is not first
    assert model.var_names.name is None


def test_var_names_cannot_be_set(model_class):
    model = make_model(model_class)
    with pytest.raises(AttributeError):
        model.var_names = ['other']


def test_var_names_subset_a_query_for_the_model(model_class):
    # End to end: a query with extra genes in another order is subset to the model's genes, then queried silently
    model = make_model(model_class)
    model.train(**TRAINING)
    rng = np.random.default_rng(3)
    genes = ['extra'] + [f'gene_{i}' for i in range(N_GENES)]
    query = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, len(genes))).astype(np.float32)),
                       obs=make_adata().obs.copy())
    query.var_names = genes

    latent = model.get_latent_representation(query[:, model.var_names].copy())
    assert latent.shape == (N_CELLS, 4) and np.isfinite(latent).all()


# ---------------------------------------------------------------------------
# module: the live torch network
# ---------------------------------------------------------------------------
def test_module_is_the_torch_network_on_the_models_device(model_class):
    model = make_model(model_class)

    assert isinstance(model.module, torch.nn.Module)
    # The model stays on the CPU until train()
    assert next(model.module.parameters()).device == torch.device('cpu')
    assert model.module is model.module


def test_module_is_the_network_that_trains(model_class):
    model = make_model(model_class)
    module = model.module
    before = {key: value.clone() for key, value in module.state_dict().items()}
    model.train(**TRAINING)

    assert model.module is module
    assert any(not torch.equal(before[key], value) for key, value in module.state_dict().items())


def test_module_cannot_be_set(model_class):
    model = make_model(model_class)
    with pytest.raises(AttributeError):
        model.module = torch.nn.Linear(1, 1)


# ---------------------------------------------------------------------------
# best_epoch: the best epoch of the last train() call, from 1
# ---------------------------------------------------------------------------
def weights_epoch(folder, n_epochs, name):
    """The epoch (1-based) whose model_epochs=N.pt holds the same weights as the file name in folder."""
    weights = torch.load(folder / name, weights_only=True)
    return [epoch for epoch in range(1, n_epochs + 1)
            if all(torch.equal(weights[key], value)
                   for key, value in torch.load(folder / f'model_epochs={epoch}.pt', weights_only=True).items())]


def test_best_epoch_is_none_before_training(model_class):
    assert make_model(model_class).best_epoch is None


def test_piano_best_epoch_is_the_epoch_of_the_final_weights(tmp_path):
    # A fast KL warm-up to a large weight, so that the monitors pick different epochs: the weighted total rises with
    # the KL weight, so it picks an epoch before the last
    n_epochs = 4
    best_epochs = {}
    for monitor in ('unweighted_loss_train', 'train_loss'):
        model = make_model(piano.model.PIANO)
        model.train(**{**TRAINING, 'max_epochs': n_epochs}, checkpoint_dir=str(tmp_path / monitor),
                    checkpoint_epochs=list(range(1, n_epochs + 1)), early_stopping_monitor=monitor,
                    plan_kwargs={'n_epochs_kl_warmup': 3, 'max_kl_weight': 20.0})
        assert weights_epoch(tmp_path / monitor, n_epochs, 'model_checkpoint.pt') == [model.best_epoch]
        best_epochs[monitor] = model.best_epoch

    assert best_epochs['train_loss'] < n_epochs
    assert best_epochs['train_loss'] != best_epochs['unweighted_loss_train']


def test_scvi_best_epoch_is_the_epoch_of_model_best(tmp_path):
    n_epochs = 4
    model = make_model(piano.model.SCVI)
    model.train(**{**TRAINING, 'max_epochs': n_epochs}, checkpoint_dir=str(tmp_path),
                checkpoint_epochs=list(range(1, n_epochs + 1)))

    assert weights_epoch(tmp_path, n_epochs, 'model_best.pt') == [model.best_epoch]


def test_scvi_best_epoch_is_none_without_checkpoint_epochs():
    # Without checkpoint_epochs no epoch is scored on the validation cells
    model = make_model(piano.model.SCVI)
    model.train(**TRAINING)
    assert model.best_epoch is None


def test_best_epoch_counts_within_the_last_call():
    model = make_model(piano.model.PIANO)
    model.train(**{**TRAINING, 'max_epochs': 3})
    # Every loss falls over these 3 epochs, so the first call's best epoch is its last
    assert model.best_epoch == 3

    model.train(**{**TRAINING, 'max_epochs': 1})
    assert model.best_epoch == 1


def test_best_epoch_is_kept_by_save_and_load(model_class, tmp_path):
    model = make_model(model_class)
    model.train(**TRAINING, checkpoint_dir=str(tmp_path / 'files'), checkpoint_epochs=[1, 2])
    model.save(tmp_path / 'model')

    assert model.best_epoch in (1, 2)
    assert model_class.load(tmp_path / 'model', accelerator='cpu').best_epoch == model.best_epoch


def test_best_epoch_cannot_be_set(model_class):
    model = make_model(model_class)
    with pytest.raises(AttributeError):
        model.best_epoch = 1
