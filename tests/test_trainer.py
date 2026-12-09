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

The shared training loop (piano.core.trainer.Trainer) and what training leaves behind in both modes: the order in which
the Trainer calls a plan's hooks, early stopping, the order of the printed epoch lines and checkpoint notes, the files
training writes, the results a model keeps after a failed call, and exact scVI training starting from the random state
of building the model, also after a save and load.
"""

import copy
import math
import os
import re
from contextlib import contextmanager

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix
from torch.utils.data import DataLoader

import piano
import piano.model
from piano import Composer
from piano.utils.data import TensorBatchSampler
from settings_helpers import turn_notes_on

N_CELLS = 200
N_GENES = 30
BATCH_SIZE = 64
SEED = 3
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
# Every implementation a Composer trains with: PIANO mode, and scVI mode fast and exact
IMPLEMENTATION_SETTINGS = [
    pytest.param({}, id='piano'),
    pytest.param({'mode': 'scvi', 'batch_key': 'batch'}, id='scvi'),
    pytest.param({'mode': 'scvi', 'batch_key': 'batch', 'exact': True}, id='scvi-exact'),
]
# Every implementation a model class trains with: PIANO, and SCVI fast and exact
MODEL_SETTINGS = [
    pytest.param('PIANO', {}, id='PIANO'),
    pytest.param('SCVI', {}, id='SCVI'),
    pytest.param('SCVI', {'exact': True}, id='SCVI-exact'),
]
# The training settings of every train() call here: two epochs of minibatches of BATCH_SIZE cells on the CPU
TRAIN = {'max_epochs': 2, 'batch_size': BATCH_SIZE, 'accelerator': 'cpu'}


# ---------------------------------------------------------------------------
# Helpers: small counts, a small Composer, and a plan that records the Trainer's calls of its hooks
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    batches = pd.Categorical(rng.choice(['a', 'b'], N_CELLS))
    obs = pd.DataFrame({'batch': batches}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(class_name='PIANO', **kwargs):
    """
    A small model of the class class_name on the CPU without torch.compile, so models with the same seed train
    identically: PIANO with the batch as its covariate, SCVI with the batch as batch_key.
    """
    covariates = {'PIANO': {'categorical_covariate_keys': ['batch']}, 'SCVI': {'batch_key': 'batch'}}[class_name]
    settings = {'memory_mode': 'CPU', 'compile_model': False, 'n_hidden': 16, 'n_layers': 1, 'n_latent': 4,
                'random_seed': SEED, **covariates, **kwargs}
    return getattr(piano.model, class_name)(make_adata(), **settings)


def make_composer(tmp_path, **kwargs):
    """
    A small Composer on the CPU without torch.compile, so runs with the same seed train identically, writing its files
    to tmp_path. PIANO mode unless kwargs give scVI mode (then batch_key is the batch column).
    """
    covariates = {} if kwargs.get('mode') == 'scvi' else {'categorical_covariate_keys': ['batch']}
    kwargs = {
        'memory_mode': 'CPU', 'compile_model': False, 'n_hidden': 16, 'n_layers': 1, 'latent_size': 4,
        'batch_size': BATCH_SIZE, 'max_epochs': 2, 'deterministic': False, 'random_seed': SEED,
        'outdir': str(tmp_path), **covariates, **kwargs,
    }
    return Composer(make_adata(), **kwargs)


def trainer_api():
    """The Trainer and the plan contract, imported here so this file is collected where they do not exist yet."""
    from piano.core.trainer import Trainer
    from piano.core.training_plans import EpochSummary, TrainingPlan, TrainingSetup
    return Trainer, TrainingPlan, TrainingSetup, EpochSummary


class CellCount:
    """Epoch sums of a recording plan: the cells of the epoch's minibatches, as the Trainer reports them."""

    def __init__(self):
        self.n_cells = 0

    def add(self, losses, n_cells):
        self.n_cells += n_cells


def recording_plan_class(stop_after=None, checkpoint_before_epoch_end=False):
    """
    A plan class whose instances record each hook call of the Trainer (in self.calls), train the network over all cells
    in order with a learning rate of 0, count every epoch as the best so far, report the epoch's cells for its epoch
    line ("Epoch n Cells: <cells>" in the Composer's form) and ask to stop after epoch stop_after (None: never).
    """
    _, TrainingPlan, TrainingSetup, EpochSummary = trainer_api()

    class RecordingPlan(TrainingPlan):
        def __init__(self, run, early_stopping_metric):
            super().__init__(run, early_stopping_metric)
            self.calls = []
            self.loader = None
            self.last_epoch_idx = None

        @classmethod
        def check_early_stopping_metric(cls, early_stopping_metric):
            pass

        @contextmanager
        def training_context(self):
            self.calls.append('enter training_context')
            yield
            self.calls.append('exit training_context')

        def setup(self):
            self.calls.append('setup')
            sampler = TensorBatchSampler(self.run.dataset, batch_size=BATCH_SIZE, shuffle=False)
            self.loader = DataLoader(self.run.dataset, batch_size=None, sampler=sampler)
            return TrainingSetup(self.loader, torch.optim.SGD(self.run.network.parameters(), lr=0.0))

        def start_epoch(self, epoch_idx):
            self.calls.append(f'start_epoch {epoch_idx}')

        def new_epoch_sums(self):
            self.calls.append('new_epoch_sums')
            return CellCount()

        def step_weights(self, epoch_idx, batch_idx):
            self.calls.append(f'step_weights {epoch_idx} {batch_idx}')
            return 1.0, 0.0

        def epoch_metrics(self, epoch_idx, sums):
            self.calls.append(f'epoch_metrics {epoch_idx}')
            return {'cells': sums.n_cells}

        def end_epoch(self, epoch_idx, metrics):
            self.calls.append(f'end_epoch {epoch_idx}')
            cells = f"Cells: {metrics['cells']}"
            return EpochSummary(composer_text=f'{epoch_idx} {cells}', model_class_text=cells, metrics=metrics)

        def track_best(self, epoch_idx, summary):
            self.calls.append(f'track_best {epoch_idx}')
            self.best_epoch = epoch_idx + 1

        def record_epoch_for_early_stopping(self, summary):
            self.calls.append('record_epoch_for_early_stopping')

        def should_stop_early(self):
            self.calls.append('should_stop_early')
            return False

        def final_weights(self):
            # Zeros, unlike the trained weights, so a test can tell where the network got its weights from
            self.calls.append('final_weights')
            return {name: torch.zeros_like(weights) for name, weights in self.run.network.state_dict().items()}

        def describe_final_weights(self, last_epoch_idx):
            self.calls.append(f'describe_final_weights {last_epoch_idx}')
            return f'Model of epoch {last_epoch_idx}'

        def best_weights(self):
            self.calls.append('best_weights')
            return copy.deepcopy(self.run.network.state_dict())

    # The stop is decided from the epochs ended so far, so should_stop_early stays a question without arguments
    class StoppingPlan(RecordingPlan):
        def track_best(self, epoch_idx, summary):
            super().track_best(epoch_idx, summary)
            self.last_epoch_idx = epoch_idx

        def should_stop_early(self):
            super().should_stop_early()
            return stop_after is not None and self.last_epoch_idx >= stop_after

    StoppingPlan.checkpoint_before_epoch_end = checkpoint_before_epoch_end
    return StoppingPlan


def composer_training_run(pianist):
    """
    The prepared Composer's training run, with its own output settings and the epoch lines on stdout: the one place
    that names the Composer internals building it (other test files import it until their tests leave the Composer).
    """
    return pianist._training_run()


class StopBeforeFitting(Exception):
    """Raised in place of training, once the training run a model's train() call built is captured."""


def training_run(model, **train_kwargs):
    """
    Return the TrainingRun that model.train(**train_kwargs) hands to the Trainer, without training.

    The model's data, network and settings are prepared as for training, so the run holds this call's settings
    (run.config), network and dataset. Other test files import it.
    """
    captured = []

    # The one private hook of these tests: the model classes train through piano.model._base's Trainer, which this
    # replaces for the call by a stand-in that keeps the run and stops. A renamed or moved Trainer fails here loudly
    class CapturingTrainer:
        def __init__(self, run, plan_class, early_stopping_metric):
            captured.append(run)
            raise StopBeforeFitting

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr('piano.model._base.Trainer', CapturingTrainer)
        with pytest.raises(StopBeforeFitting):
            model.train(**train_kwargs)
    return captured[0]


def call_at_each_epoch_end(monkeypatch, plan_name, callback):
    """
    Call callback(metrics) at the end of each epoch that a plan of the class plan_name (piano.core.training_plans)
    trains, with the epoch's means, before its line, checkpoint and best epoch: through the plan's end_epoch hook.
    Other test files import it to see each epoch's end.
    """
    from piano.core import training_plans  # Here, so this file is collected where the module does not exist
    plan_class = getattr(training_plans, plan_name)
    end_epoch = plan_class.end_epoch

    def call_and_end_epoch(plan, epoch_idx, metrics):
        callback(metrics)
        return end_epoch(plan, epoch_idx, metrics)

    monkeypatch.setattr(plan_class, 'end_epoch', call_and_end_epoch)


def fit(model, plan_class, **train_kwargs):
    """
    Run the Trainer with plan_class on the training run of model.train(**TRAIN, **train_kwargs); return the Trainer and
    its result.
    """
    Trainer = trainer_api()[0]
    trainer = Trainer(training_run(model, **{**TRAIN, **train_kwargs}), plan_class, 'ref')
    return trainer, trainer.fit()


def diverge(network):
    """
    Make network's training steps return NaN losses. NaN is added, not multiplied in: the gradients stay finite, so the
    weights do too and an epoch reaches its end instead of failing on NaN weights in the next minibatch.
    """
    training_step = network.training_step

    def diverging_training_step(batch, kld_weight, adv_weight):
        return {key: value + float('nan') for key, value in training_step(batch, kld_weight, adv_weight).items()}

    network.training_step = diverging_training_step


def expected_epoch_calls(epoch_idx, n_batches):
    """The hook calls of one epoch of a recording plan that does not stop."""
    return [
        f'start_epoch {epoch_idx}', 'new_epoch_sums',
        *[f'step_weights {epoch_idx} {batch_idx}' for batch_idx in range(n_batches)],
        f'epoch_metrics {epoch_idx}', f'end_epoch {epoch_idx}', f'track_best {epoch_idx}',
        'record_epoch_for_early_stopping', 'should_stop_early',
    ]


def output_lines(capsys):
    return capsys.readouterr().out.splitlines()


def index_of_line(lines, pattern):
    """The index of the first line matching the regular expression pattern."""
    return next(index for index, line in enumerate(lines) if re.search(pattern, line))


# ---------------------------------------------------------------------------
# The Trainer and a plan's hooks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', ['PIANO', 'SCVI'])
def test_training_run_holds_the_calls_settings_and_the_models_network(class_name):
    # The run training_run captures (for the tests that use it) is that of the call: its settings and the model's own
    # network, with nothing trained
    covariates = {'PIANO': {'categorical_covariate_keys': ['batch']}, 'SCVI': {'batch_key': 'batch'}}[class_name]
    model = getattr(piano.model, class_name)(make_adata(), n_hidden=16, n_layers=1, n_latent=4, compile_model=False,
                                             **covariates)

    run = training_run(model, max_epochs=3, batch_size=32, accelerator='cpu')

    assert (run.config.training.max_epochs, run.config.training.batch_size) == (3, 32)
    assert run.network is model.module
    assert not model.is_trained


def test_trainer_calls_the_plan_hooks_in_order(tmp_path):
    model = make_model()
    n_batches = math.ceil(N_CELLS / BATCH_SIZE)

    trainer, result = fit(model, recording_plan_class(), checkpoint_dir=str(tmp_path))

    assert trainer.plan.calls == [
        'enter training_context', 'setup',
        *expected_epoch_calls(0, n_batches), *expected_epoch_calls(1, n_batches),
        'final_weights', 'describe_final_weights 1', 'best_weights', 'exit training_context',
    ]
    assert result.best_epoch == 2 and result.history is None


def test_trainer_passes_every_cell_of_an_epoch_to_the_sums(capsys):
    model = make_model()
    capsys.readouterr()

    fit(model, recording_plan_class())

    cells = [int(n) for n in re.findall(r'^Epoch \d/2: Cells: (\d+), Time', capsys.readouterr().out, flags=re.MULTILINE)]
    assert cells == [N_CELLS, N_CELLS]


def test_trainer_stops_after_the_epoch_the_plan_asks_to_stop_at(tmp_path, capsys, monkeypatch):
    turn_notes_on(monkeypatch)
    model = make_model()
    n_batches = math.ceil(N_CELLS / BATCH_SIZE)
    capsys.readouterr()

    trainer, _ = fit(model, recording_plan_class(stop_after=1), max_epochs=4, checkpoint_dir=str(tmp_path))

    assert trainer.plan.calls == [
        'enter training_context', 'setup',
        *expected_epoch_calls(0, n_batches), *expected_epoch_calls(1, n_batches),
        'final_weights', 'describe_final_weights 1', 'best_weights', 'exit training_context',
    ]
    # The last epoch's weights are saved after the epoch it stopped at
    assert f'Model of the last epoch, after 2 epochs, saved to {tmp_path}/model_last.pt' in capsys.readouterr().out
    assert os.path.exists(f'{tmp_path}/model_last.pt')


@pytest.mark.parametrize('checkpoint_before_epoch_end', [False, True])
def test_the_epoch_checkpoint_comes_where_the_plan_says(tmp_path, capsys, monkeypatch, checkpoint_before_epoch_end):
    turn_notes_on(monkeypatch)
    model = make_model()
    capsys.readouterr()

    fit(model, recording_plan_class(checkpoint_before_epoch_end=checkpoint_before_epoch_end), max_epochs=1,
        checkpoint_dir=str(tmp_path), checkpoint_epochs=[1])

    lines = output_lines(capsys)
    checkpoint_note = index_of_line(lines, r'^Model after 1 epochs saved to')
    epoch_line = index_of_line(lines, r'^Epoch 1/1: Cells: ')
    assert (checkpoint_note < epoch_line) == checkpoint_before_epoch_end


def test_trainer_saves_the_final_weights_and_describes_them(tmp_path, capsys, monkeypatch):
    turn_notes_on(monkeypatch)
    model = make_model()
    capsys.readouterr()

    fit(model, recording_plan_class(), checkpoint_dir=str(tmp_path))

    # The plan's final weights are all zeros: both the saved file and the model's network hold them
    assert f'Model of epoch 1 saved to {tmp_path}/model_checkpoint.pt' in capsys.readouterr().out
    saved = torch.load(f'{tmp_path}/model_checkpoint.pt', map_location='cpu', weights_only=True)
    assert saved.keys() == model.module.state_dict().keys()
    assert all(not torch.any(weights) for weights in saved.values())
    assert all(not torch.any(weights) for weights in model.module.state_dict().values())
    assert os.path.exists(f'{tmp_path}/var_names.csv')


# ---------------------------------------------------------------------------
# Early stopping, through the model classes
# ---------------------------------------------------------------------------
def test_piano_stops_after_patience_epochs_without_improvement(tmp_path, capsys, monkeypatch):
    # min_delta is far above any change of the loss: the first epoch improves on infinity, the second does not
    turn_notes_on(monkeypatch)
    model = make_model()
    capsys.readouterr()

    model.train(**{**TRAIN, 'max_epochs': 5}, early_stopping=True, early_stopping_patience=1,
                early_stopping_min_delta=1e9, checkpoint_dir=str(tmp_path))

    out = capsys.readouterr().out
    assert len(re.findall(r'^Epoch \d/5: Total: ', out, flags=re.MULTILINE)) == 2
    assert 'Model of the last epoch, after 2 epochs, saved to' in out
    assert model.best_epoch in (1, 2)


def test_scvi_stops_after_patience_epochs_and_keeps_their_history():
    # The early stopping notes are training_output's tests; here, where training stops and what it keeps
    model = make_model('SCVI')

    model.train(**{**TRAIN, 'max_epochs': 5}, early_stopping=True, early_stopping_patience=1,
                early_stopping_min_delta=1e9)

    assert {len(frame) for frame in model.history.values()} == {2}
    assert {'elbo_train', 'elbo_validation', 'train_loss', 'validation_loss'} <= set(model.history)
    # Without checkpoint_epochs SCVI keeps no best epoch
    assert model.best_epoch is None


# ---------------------------------------------------------------------------
# What training prints and writes, in both modes (coverage: the same before the Trainer)
# ---------------------------------------------------------------------------
def test_piano_prints_the_epoch_line_before_the_checkpoint_note(tmp_path, capsys, monkeypatch):
    turn_notes_on(monkeypatch)
    model = make_model()
    capsys.readouterr()

    model.train(**{**TRAIN, 'max_epochs': 1}, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1])

    lines = output_lines(capsys)
    assert index_of_line(lines, r'^Epoch 1/1: Total: ') < index_of_line(lines, r'^Model after 1 epochs saved to')


def test_scvi_prints_the_checkpoint_note_before_the_epoch_line(tmp_path, capsys, monkeypatch):
    turn_notes_on(monkeypatch)
    model = make_model('SCVI')
    capsys.readouterr()

    model.train(**{**TRAIN, 'max_epochs': 1}, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1])

    lines = output_lines(capsys)
    assert index_of_line(lines, r'^Model after 1 epochs saved to') < index_of_line(lines, r'^Epoch 1/1: Loss: ')


@pytest.mark.parametrize('class_name, settings', MODEL_SETTINGS)
def test_training_writes_its_files(tmp_path, class_name, settings):
    model = make_model(class_name, **settings)

    model.train(**TRAIN, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1, 2])

    assert set(os.listdir(tmp_path)) == {
        'model_epochs=1.pt', 'model_epochs=2.pt', 'model_last.pt', 'model_best.pt', 'model_checkpoint.pt',
        'var_names.csv',
    }
    assert model.is_trained and model.best_epoch in (1, 2)


def test_scvi_raises_on_divergence_before_saving_the_epoch(tmp_path):
    # Every loss is NaN, so the first epoch diverges: its weights are not saved, nor are any others
    model = make_model('SCVI')
    diverge(model.module)

    with pytest.raises(RuntimeError, match='Training diverged in epoch 1:'):
        model.train(**TRAIN, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1, 2])

    assert os.listdir(tmp_path) == []
    assert not model.is_trained


# ---------------------------------------------------------------------------
# The results a Composer keeps (Composer only; the model classes' round trip is in test_model_class_save_load.py)
# ---------------------------------------------------------------------------
def test_scvi_mode_results_are_those_of_the_last_call(tmp_path):
    # A second train() call splits and scores again: its history replaces the first call's
    pianist = make_composer(tmp_path, mode='scvi', batch_key='batch', max_epochs=3, checkpoint_epochs=[1])
    pianist.run_pipeline()
    pianist.configure_training(max_epochs=2, checkpoint_epochs=[2])

    pianist.train()

    assert {len(values) for values in pianist.history.values()} == {2}


# ---------------------------------------------------------------------------
# Exact scVI mode trains on from the random state of building the model, also after a save and load
# ---------------------------------------------------------------------------
def make_exact_model(adata, monkeypatch):
    monkeypatch.setattr(piano.settings, 'seed', SEED)
    return piano.model.SCVI(adata, batch_key='batch', exact=True, compile_model=False, n_hidden=16,
                            n_latent=4, n_layers=1)


@pytest.mark.parametrize('accelerator', ['cpu', pytest.param('gpu', marks=GPU)])
def test_exact_training_of_a_loaded_model_matches_the_saved_one(tmp_path, monkeypatch, accelerator):
    # The model is built at creation, so the save holds the generator state right after building it; training the
    # loaded model on the accelerator then draws the same random numbers as training the saved one there
    adata = make_adata()
    model = make_exact_model(adata, monkeypatch)
    model.save(str(tmp_path / 'model'))
    monkeypatch.setattr(piano.settings, 'seed', SEED + 1)
    loaded = piano.model.SCVI.load(str(tmp_path / 'model'), adata=adata, accelerator=accelerator)
    train_settings = {'max_epochs': 2, 'batch_size': BATCH_SIZE, 'accelerator': accelerator, 'early_stopping': True}

    model.train(**train_settings)
    loaded.train(**train_settings)

    assert set(loaded.history) == set(model.history)
    for name, frame in model.history.items():
        pd.testing.assert_frame_equal(loaded.history[name], frame, check_exact=True)
    assert np.array_equal(loaded.get_latent_representation(), model.get_latent_representation())


def test_exact_training_repeats_from_the_build_state(tmp_path, monkeypatch):
    # Two exact models built with the same seed train identically, whatever the caller drew in between: training
    # starts from the generator state of building the model, not from the caller's
    adata = make_adata()
    first = make_exact_model(adata, monkeypatch)
    second = make_exact_model(adata, monkeypatch)
    train_settings = {'max_epochs': 2, 'batch_size': BATCH_SIZE, 'accelerator': 'cpu'}

    first.train(**train_settings)
    torch.rand(100)
    second.train(**train_settings)

    for name, frame in first.history.items():
        pd.testing.assert_frame_equal(second.history[name], frame, check_exact=True)


# ---------------------------------------------------------------------------
# What changes with the move (fail before it)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('settings', IMPLEMENTATION_SETTINGS[:2])
def test_a_new_composer_has_no_split(tmp_path, settings):
    pianist = make_composer(tmp_path, **settings)
    assert pianist.train_indices is None and pianist.validation_indices is None


def test_a_failed_piano_call_keeps_the_previous_results(tmp_path):
    # No epoch has a finite loss, so the call raises at its end: the model keeps what it had before the call (a new
    # model's None and False), and writes no final weights
    model = make_model()
    diverge(model.module)

    with pytest.raises(RuntimeError, match='no best model'):
        model.train(**{**TRAIN, 'max_epochs': 1}, checkpoint_dir=str(tmp_path))

    assert model.best_epoch is None and model.history is None
    assert not model.is_trained
    assert not os.path.exists(f'{tmp_path}/model_checkpoint.pt')


def test_scvi_mode_keeps_its_training_loader(tmp_path):
    # Its minibatches hold the training cells of scVI's split, each once
    pianist = make_composer(tmp_path, mode='scvi', batch_key='batch', max_epochs=1, drop_last=False)
    pianist.run_pipeline()

    assert pianist.train_adata_loader is not None
    assert sum(batch.shape[0] for batch in pianist.train_adata_loader) == len(pianist.train_indices)


def test_a_failed_call_keeps_the_previous_calls_results(tmp_path):
    # The second call diverges in its first epoch: the first call's history, best epoch and split stay. The second call
    # asks for another split (train_size), so a split the failed call wrote would differ from the first
    model = make_model('SCVI')
    model.train(**TRAIN, checkpoint_dir=str(tmp_path / 'first'), checkpoint_epochs=[1, 2])
    history, best_epoch = copy.deepcopy(model.history), model.best_epoch
    train_indices, validation_indices = np.copy(model.train_indices), np.copy(model.validation_indices)
    diverge(model.module)

    with pytest.raises(RuntimeError, match='Training diverged'):
        model.train(**TRAIN, train_size=0.5, checkpoint_dir=str(tmp_path / 'second'), checkpoint_epochs=[1, 2])

    assert set(model.history) == set(history)
    for name, frame in history.items():
        pd.testing.assert_frame_equal(model.history[name], frame)
    assert model.best_epoch == best_epoch
    assert np.array_equal(model.train_indices, train_indices)
    assert np.array_equal(model.validation_indices, validation_indices)
