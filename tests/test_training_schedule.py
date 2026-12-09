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

import dataclasses

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano.utils.data import TensorBatchSampler
from test_trainer import training_run

CLASS_SIZES = {'x': 200, 'y': 80, 'z': 20}  # Uneven, so a cap of 50 cells per class trims x and y but not z
N_GENES = 50
# A tiny network on the CPU, uncompiled
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False}


# ---------------------------------------------------------------------------
# Helper: small count matrix with a batch covariate and uneven cell type classes
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    cell_types = np.repeat(list(CLASS_SIZES), list(CLASS_SIZES.values()))
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], len(cell_types))),
        'cell_type': pd.Categorical(cell_types),
    }, index=[str(i) for i in range(len(cell_types))])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(len(cell_types), N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(adata, **kwargs):
    """Return a small PIANO model on adata (or a list of AnnDatas) with the batch as its categorical covariate."""
    return piano.model.PIANO(adata, categorical_covariate_keys=['batch'], **SMALL, **kwargs)


def with_drop_last(run, drop_last):
    """
    Return the training run run with the setting drop_last (PIANO's train() drops an epoch's last incomplete minibatch
    by default): a core-level run of the training plan, with the settings build_config gives.
    """
    return dataclasses.replace(run, config=run.config.replace(drop_last=drop_last))


def warmup_weight(*args, **kwargs):
    """The plans' warmup_weight, imported here so this file is collected where it does not exist yet."""
    from piano.core.training_plans import warmup_weight
    return warmup_weight(*args, **kwargs)


@pytest.mark.parametrize('epoch, expected', [(0, 0.0), (100, 0.125), (200, 0.25), (300, 0.25), (399, 0.25)])
def test_annealed_weight_stops_at_its_maximum(epoch, expected):
    # Annealing over 200 epochs from 0 to 0.25; training may run longer, e.g. --max_epochs 400 with the CLI's default 200
    weight = warmup_weight(epoch, batch_idx=0, n_batches=10, min_weight=0.0, max_weight=0.25, n_annealing_epochs=200)
    # Previously the weight kept growing after annealing (0.499 at epoch 399)
    assert weight == pytest.approx(expected)


@pytest.mark.parametrize('stratified, drop_last, expected', [
    (False, True, (9, 288)),    # 300 cells in batches of 32, last partial batch dropped
    (False, False, (10, 300)),
    (True, True, (3, 96)),      # 50 + 50 + 20 = 120 cells per epoch with a cap of 50 per class
    (True, False, (4, 120)),
], ids=['all_cells', 'all_cells_keep_last', 'stratified', 'stratified_keep_last'])
def test_epoch_counts_follow_the_sampler(stratified, drop_last, expected):
    # n_batches drives annealing progress and n_samples turns summed losses into per-cell losses
    stratification = {'stratify_column': 'cell_type', 'samples_per_class': 50} if stratified else {}
    run = with_drop_last(training_run(make_model(make_adata(), **stratification), batch_size=32), drop_last)
    from piano.core.training_plans import PianoTrainingPlan  # Here, so this file is collected where it does not exist
    plan = PianoTrainingPlan(run, 'ref')
    setup = plan.setup()
    # Previously these came from the total cell count, so stratified epochs were counted as 300 cells
    assert (plan.n_batches, plan.n_cells) == expected
    assert plan.n_batches == len(list(setup.train_loader))


@pytest.mark.parametrize('drop_last, expected', [(True, 0), (False, 1)])
def test_sampler_yields_no_empty_batch(drop_last, expected):
    # 10 cells and batches of 32: dropping the partial batch leaves none
    sampler = TensorBatchSampler(list(range(10)), batch_size=32, shuffle=False, drop_last=drop_last)
    batches = list(sampler)
    # Previously yielded one empty batch with drop_last=True, though len(sampler) was 0
    assert len(batches) == len(sampler) == expected
    assert all(len(batch) > 0 for batch in batches)


@pytest.mark.parametrize('stratification, n_cells_per_epoch', [
    ({}, 20),
    ({'stratify_column': 'cell_type', 'samples_per_class': 5}, 5),
], ids=['all_cells', 'stratified'])
def test_training_without_batches_raises_before_training(stratification, n_cells_per_epoch):
    # 20 cells (all of type x), or 5 with 5 per class, are fewer than one batch of 32, which PIANO drops.
    # Previously accepted until training, which failed with "ZeroDivisionError: division by zero" in the annealing schedule
    model = make_model(make_adata()[:20].copy(), **stratification)
    with pytest.raises(ValueError, match=f'Training would have no batches: an epoch draws {n_cells_per_epoch} cells'):
        model.train(max_epochs=1, batch_size=32, accelerator='cpu')
    assert not model.is_trained


def test_stratified_classes_are_counted_across_anndatas():
    # Two AnnDatas with 3 cells of type x each: the training dataset has one class of 6 cells, so 5 per class gives
    # 5 cells, fewer than a batch of 6 (counting each AnnData's class on its own would give 3 + 3 = 6 cells, one batch)
    model = make_model([make_adata()[:3].copy(), make_adata(seed=1)[:3].copy()], stratify_column='cell_type',
                       samples_per_class=5)
    with pytest.raises(ValueError, match='Training would have no batches: an epoch draws 5 cells'):
        model.train(max_epochs=1, batch_size=6, accelerator='cpu')


def test_model_with_one_batch_trains():
    # Exactly one full batch
    model = make_model(make_adata()[:32].copy())
    model.train(max_epochs=1, batch_size=32, accelerator='cpu')
    assert model.is_trained


def test_one_incomplete_batch_that_drop_last_false_keeps_trains():
    # The core training loop with drop_last=False keeps the one incomplete batch of 20 cells and trains on it. PIANO
    # itself refuses a batch of 32 for 20 cells, so the run is captured with a batch of 16 and given 32
    from piano.core.trainer import Trainer  # Here, so this file is collected where the module does not exist
    from piano.core.training_plans import PianoTrainingPlan
    model = make_model(make_adata()[:20].copy())
    run = training_run(model, max_epochs=1, batch_size=16, accelerator='cpu')
    run = dataclasses.replace(run, config=run.config.replace(batch_size=32, drop_last=False))
    before = {name: weights.clone() for name, weights in run.network.state_dict().items()}

    trainer = Trainer(run, PianoTrainingPlan, 'ref')
    trainer.fit()

    assert trainer.plan.n_batches == 1
    assert any(not torch.equal(weights, before[name]) for name, weights in run.network.state_dict().items())


@pytest.mark.parametrize('epoch, batch_idx', [(0, 0), (0, 5), (3, 0)])
def test_no_annealing_epochs_gives_maximum_weight_from_the_start(epoch, batch_idx):
    # Previously failed with "ZeroDivisionError: float division by zero"
    weight = warmup_weight(epoch, batch_idx=batch_idx, n_batches=10, min_weight=0.0, max_weight=0.25,
                           n_annealing_epochs=0)
    assert weight == 0.25


def test_training_without_annealing_uses_maximum_weights(capsys):
    model = make_model(make_adata())
    model.train(max_epochs=1, batch_size=32, accelerator='cpu',
                plan_kwargs={'n_epochs_kl_warmup': 0, 'max_kl_weight': 0.25, 'n_adv_annealing_epochs': 0,
                             'min_adv_weight': 0.0, 'max_adv_weight': 1.0})
    assert 'KLD weight: 0.250000, ADV weight: 1.000000' in capsys.readouterr().out


def test_negative_annealing_epochs_raise_before_training():
    # Previously accepted silently, giving weights outside the range from min to max weight
    model = make_model(make_adata())
    with pytest.raises(ValueError, match='n_annealing_epochs must be 0'):
        model.train(max_epochs=1, batch_size=32, accelerator='cpu', plan_kwargs={'n_epochs_kl_warmup': -1})
    assert not model.is_trained
