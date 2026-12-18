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

# Tests of what one training call writes, decided by that call's output settings: the output fields of the settings
# object (OutputConfig: the files' folder, checkpoint epochs, epoch lines, the minibatch progress bar and piano's
# notes) and the package-private unit piano.core.training_output that writes epoch lines, the bar, notes and checkpoint
# files from them. The model classes' side (one line per epoch, the bar, settings that do not carry over between calls
# or into a saved model) is in test_model_class_training_output.py and test_model_class_save_load.py.

import io
import re
import time

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano.core.config import Config, OutputConfig, build_config
from piano.core.training_output import (CheckpointFiles, epoch_label, format_piano_losses, format_scvi_losses,
                                        minibatches, note, write_epoch_line)
from settings_helpers import config_arguments, turn_notes_on

N_CELLS = 200
N_GENES = 30
# Small explicit settings: a tiny network, uncompiled, CPU memory mode, two epochs of minibatches of 64 cells
SMALL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 4, 'batch_size': 64, 'max_epochs': 2, 'memory_mode': 'CPU',
         'compile_model': False, 'deterministic': False}
# The OutputConfig fields without a default, with plain values (no files) for direct construction
FILE_OUTPUT = {'outdir': None, 'checkpoint_epochs': None}


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, a small Config, an output group, a tiny network
# ---------------------------------------------------------------------------
def make_adata():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def small_piano_config():
    """Return the Config of a small PIANO-mode model, from build_config, with the output settings' field defaults."""
    config, _ = build_config(N_CELLS, **config_arguments(categorical_covariate_keys=['batch'], **SMALL))
    return config


def make_output(**changes):
    """Return an OutputConfig of FILE_OUTPUT's values and the field defaults, updated by changes."""
    return OutputConfig(**{**FILE_OUTPUT, **changes})


def quiet_output(**changes):
    """Return the output of a call with epoch lines but no bar and no notes, as the model classes train by default."""
    return make_output(show_minibatch_progress=False, print_notes=False, **changes)


def tiny_network():
    return torch.nn.Linear(2, 1)


def same_weights(saved, network):
    return all(torch.equal(saved[name], value) for name, value in network.state_dict().items())


# ---------------------------------------------------------------------------
# The output settings are fields of the settings object
# ---------------------------------------------------------------------------
def test_replace_sets_a_calls_output_settings_and_leaves_the_config():
    config = small_piano_config()
    replaced = config.replace(show_minibatch_progress=False, print_notes=False)

    assert not replaced.output.show_minibatch_progress and not replaced.output.print_notes
    # The other groups are kept, and the Config that was replaced is unchanged
    assert (replaced.model, replaced.data, replaced.training) == (config.model, config.data, config.training)
    assert config.output.show_minibatch_progress and config.output.print_notes


# Bad values of the per-call output settings: each raises a ValueError naming the setting and the value
INVALID_OUTPUT = {
    'print_epoch_lines': 'False',
    'show_minibatch_progress': 1,
    'print_notes': None,
}


@pytest.mark.parametrize('name', INVALID_OUTPUT)
def test_per_call_output_settings_are_checked(name):
    value = INVALID_OUTPUT[name]
    config = small_piano_config()
    with pytest.raises(ValueError, match=name) as raised:
        config.replace(**{name: value})
    assert repr(value) in str(raised.value)
    with pytest.raises(ValueError, match=name):
        make_output(**{name: value})


def test_output_settings_round_trip_as_plain_values():
    config = small_piano_config().replace(show_minibatch_progress=False, print_notes=False)
    assert Config.from_dict(config.as_dict()) == config


# ---------------------------------------------------------------------------
# Epoch labels and lines
# ---------------------------------------------------------------------------
def test_epoch_label_counts_from_one():
    assert epoch_label(0, 3) == 'Epoch 1/3'
    assert epoch_label(2, 3) == 'Epoch 3/3'


def test_epoch_line_is_numbered_from_one_and_timed():
    stream = io.StringIO()
    write_epoch_line(make_output(), stream, 1, 3, time.perf_counter(), 'Loss: 2.000, KL: 0.500')
    assert re.fullmatch(r'Epoch 2/3: Loss: 2\.000, KL: 0\.500, Time: \d+\.\d s\n', stream.getvalue())


def test_no_epoch_line_without_print_epoch_lines(capsys):
    stream = io.StringIO()
    write_epoch_line(make_output(print_epoch_lines=False), stream, 0, 3, 0.0, 'Loss: 2.000')
    assert stream.getvalue() == ''
    assert capsys.readouterr().out == ''


def test_epoch_line_is_flushed():
    class FlushCountingStringIO(io.StringIO):
        flushes = 0

        def flush(self):
            self.flushes += 1
            super().flush()

    stream = FlushCountingStringIO()
    write_epoch_line(make_output(), stream, 0, 3, 0.0, 'Loss: 2.000')
    assert stream.flushes >= 1


def test_loss_texts_show_each_loss_and_weight():
    losses = {key: torch.tensor(value) for key, value in
              {'total': 1.0, 'elbo': 2.0, 'nll': 3.0, 'kld': 4.0, 'adv': 5.0, 'ref': 6.0}.items()}
    assert format_piano_losses(losses, torch.tensor(0.25), torch.tensor(0.5)) == (
        'Total: 1.000, Elbo: 2.000, Nll: 3.000, Kld: 4.000, Adv: 5.000, Ref: 6.000, KLD weight: 0.250000, '
        'ADV weight: 0.500000')
    metrics = {'reconstruction_loss_train': 7.0, 'kl_local_train': 8.0, 'train_loss': 9.0}
    assert format_scvi_losses(metrics, torch.tensor(0.125)) == 'Reconstruction: 7.000, KL: 8.000, KLD weight: 0.125000'


# ---------------------------------------------------------------------------
# The minibatch progress bar and piano's notes
# ---------------------------------------------------------------------------
def test_minibatches_shows_a_labeled_bar_on_stderr(capsys):
    assert list(minibatches([10, 20, 30], 'Epoch 1/3', make_output())) == [10, 20, 30]
    captured = capsys.readouterr()
    assert 'Epoch 1/3: ' in captured.err and '3/3' in captured.err
    assert captured.out == ''


def test_minibatches_without_the_bar_shows_nothing(capsys):
    assert list(minibatches([10, 20, 30], 'Epoch 1/3', make_output(show_minibatch_progress=False))) == [10, 20, 30]
    assert capsys.readouterr().err == ''


def test_note_prints_only_with_print_notes(capsys):
    note(make_output(), 'Training started')
    note(quiet_output(), 'Training started (quiet)')
    assert capsys.readouterr().out == 'Training started\n'


# ---------------------------------------------------------------------------
# Checkpoint files: where, which, and the notes about them
# ---------------------------------------------------------------------------
def test_checkpoint_folder_is_outdir(tmp_path):
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path / 'out')))
    assert checkpoints.folder == f'{tmp_path}/out'
    checkpoints.make_folder()
    assert (tmp_path / 'out').is_dir()


def test_no_outdir_writes_no_files_and_prints_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    checkpoints = CheckpointFiles(make_output())
    network = tiny_network()
    assert checkpoints.folder is None
    checkpoints.make_folder()
    checkpoints.save_epoch(0, network)
    checkpoints.save_last(0, network)
    checkpoints.save_final(network.state_dict(), pd.Index(['g1', 'g2']), 'Best model at epoch 1')
    checkpoints.save_best(network.state_dict(), best_epoch=1)
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ''


def test_epoch_checkpoints_follow_checkpoint_epochs(tmp_path, capsys):
    # Files are named by the number of epochs trained (1-based), each with a note
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path), checkpoint_epochs=(1, 3)))
    checkpoints.make_folder()
    network = tiny_network()
    for epoch_idx in range(4):
        checkpoints.save_epoch(epoch_idx, network)

    assert sorted(p.name for p in tmp_path.iterdir()) == ['model_epochs=1.pt', 'model_epochs=3.pt']
    assert capsys.readouterr().out == (f'Model after 1 epochs saved to {tmp_path}/model_epochs=1.pt\n'
                                       f'Model after 3 epochs saved to {tmp_path}/model_epochs=3.pt\n')


def test_last_final_and_best_files_and_their_notes(tmp_path, capsys):
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path), checkpoint_epochs=(1,)))
    checkpoints.make_folder()
    network = tiny_network()
    checkpoints.save_last(2, network)
    checkpoints.save_final(network.state_dict(), pd.Index(['g1', 'g2']), 'Best model at epoch 1')
    checkpoints.save_best(network.state_dict(), best_epoch=2)

    for name in ('model_last.pt', 'model_checkpoint.pt', 'model_best.pt'):
        assert same_weights(torch.load(f'{tmp_path}/{name}', weights_only=True), network), name
    assert (tmp_path / 'var_names.csv').read_text() == 'g1\ng2\n'
    assert capsys.readouterr().out == (
        f'Model of the last epoch, after 3 epochs, saved to {tmp_path}/model_last.pt\n'
        f'Best model at epoch 1 saved to {tmp_path}/model_checkpoint.pt\n'
        f'Best model, after 2 epochs, saved to {tmp_path}/model_best.pt\n'
    )


def test_final_model_is_noted_as_described(tmp_path, capsys):
    # scVI mode's final model is the last epoch's: the caller describes it, and the note says where it was saved
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path)))
    checkpoints.make_folder()
    checkpoints.save_final(tiny_network().state_dict(), pd.Index(['g1']), 'Model of the last epoch (2)')
    assert (tmp_path / 'model_checkpoint.pt').exists()
    assert capsys.readouterr().out == f'Model of the last epoch (2) saved to {tmp_path}/model_checkpoint.pt\n'


def test_best_model_needs_checkpoint_epochs_and_warns_without_best_weights(tmp_path):
    without = CheckpointFiles(make_output(outdir=str(tmp_path / 'without')))
    without.make_folder()
    without.save_best(tiny_network().state_dict(), best_epoch=1)
    assert not (tmp_path / 'without' / 'model_best.pt').exists()

    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path / 'with'), checkpoint_epochs=(1,)))
    checkpoints.make_folder()
    with pytest.warns(UserWarning, match='model_best.pt was not saved') as record:
        checkpoints.save_best(None, best_epoch=None)
    assert not (tmp_path / 'with' / 'model_best.pt').exists()
    assert record[0].filename == __file__


def test_unsaved_checkpoint_epochs_warn_after_early_stopping(tmp_path, recwarn):
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path), checkpoint_epochs=(2, 5)))
    checkpoints.warn_unsaved(n_epochs_trained=5)
    assert len(recwarn) == 0
    with pytest.warns(UserWarning, match=re.escape('checkpoint_epochs [5] were not saved')) as record:
        checkpoints.warn_unsaved(n_epochs_trained=3)
    assert record[0].filename == __file__


def test_quiet_output_writes_its_files_without_notes(tmp_path, capsys):
    checkpoints = CheckpointFiles(quiet_output(outdir=str(tmp_path), checkpoint_epochs=(1,)))
    checkpoints.make_folder()
    network = tiny_network()
    checkpoints.save_epoch(0, network)
    checkpoints.save_last(0, network)
    checkpoints.save_final(network.state_dict(), pd.Index(['g1', 'g2']), 'Best model at epoch 1')
    checkpoints.save_best(network.state_dict(), best_epoch=1)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        'model_best.pt', 'model_checkpoint.pt', 'model_epochs=1.pt', 'model_last.pt', 'var_names.csv']
    assert capsys.readouterr().out == ''


# ---------------------------------------------------------------------------
# The notes a model class prints with piano's notes on, in order
# ---------------------------------------------------------------------------
# The model classes' epoch lines, "Epoch n/N: ..."
EPOCH_LINE = re.compile(r'Epoch \d+/\d+: ')
# min_delta is out of reach, so with patience=1 training stops after its 2nd epoch
STOP_AFTER_2_EPOCHS = {'early_stopping': True, 'early_stopping_patience': 1, 'early_stopping_min_delta': 1e6}


def make_model(class_name, **kwargs):
    """A small model of the class class_name on the CPU, uncompiled, with seed 0 and the batch as its covariate."""
    covariates = {'PIANO': {'categorical_covariate_keys': ['batch']}, 'SCVI': {'batch_key': 'batch'}}[class_name]
    settings = {'n_hidden': 16, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False,
                'random_seed': 0, **covariates, **kwargs}
    return getattr(piano.model, class_name)(make_adata(), **settings)


def train_printing_notes(model, monkeypatch, capsys, **train_kwargs):
    """Train model on the CPU with minibatches of 64 cells and piano's notes on; return the lines printed, in order."""
    turn_notes_on(monkeypatch)
    capsys.readouterr()
    model.train(**{'max_epochs': 2, 'batch_size': 64, 'accelerator': 'cpu', **train_kwargs})
    return [line for line in capsys.readouterr().out.splitlines() if line.strip()]


def training_notes(lines):
    """The lines that are not epoch lines, in order."""
    return [line for line in lines if not EPOCH_LINE.match(line)]


def test_piano_training_prints_its_notes_in_order(tmp_path, capsys, monkeypatch):
    model = make_model('PIANO')
    lines = train_printing_notes(model, monkeypatch, capsys, checkpoint_dir=str(tmp_path), checkpoint_epochs=[2])

    best = model.best_epoch
    assert training_notes(lines) == [
        'Training started using device=cpu and memory_mode=CPU (num_workers=0) with up to 2 epochs and random seed 0',
        'Compilation turned off (compile_model=False)',
        f'Model after 2 epochs saved to {tmp_path}/model_epochs=2.pt',
        f'Model of the last epoch, after 2 epochs, saved to {tmp_path}/model_last.pt',
        f'Best model at epoch {best} saved to {tmp_path}/model_checkpoint.pt',
        f'Best model, after {best} epochs, saved to {tmp_path}/model_best.pt',
    ]
    # The two epoch lines come between the compiling note and the epoch checkpoint's note
    assert [index for index, line in enumerate(lines) if EPOCH_LINE.match(line)] == [2, 3]
    assert all(line.startswith(f'Epoch {n}/2: Total: ') for n, line in zip((1, 2), lines[2:4]))


def test_scvi_training_prints_its_notes_in_order(tmp_path, capsys, monkeypatch):
    model = make_model('SCVI')
    lines = train_printing_notes(model, monkeypatch, capsys, checkpoint_dir=str(tmp_path), checkpoint_epochs=[2])

    n_train, n_validation = len(model.train_indices), len(model.validation_indices)
    assert lines[:2] == [
        f'Training in scVI mode on {n_train} cells ({n_validation} for validation) using device=cpu and '
        'memory_mode=CPU (num_workers=0) with up to 2 epochs and random seed 0',
        'Compilation turned off (compile_model=False)',
    ]
    # SCVI saves an epoch's checkpoint before printing its line
    assert lines[2:] == [
        AnyEpochLine(1),
        f'Model after 2 epochs saved to {tmp_path}/model_epochs=2.pt',
        AnyEpochLine(2),
        f'Model of the last epoch, after 2 epochs, saved to {tmp_path}/model_last.pt',
        f'Model of the last epoch (2) saved to {tmp_path}/model_checkpoint.pt',
        f'Best model, after {model.best_epoch} epochs, saved to {tmp_path}/model_best.pt',
    ]


class AnyEpochLine:
    """Equal to SCVI's line of epoch n of 2 with the validation ELBO, whatever its numbers."""

    def __init__(self, n):
        self.pattern = (rf'Epoch {n}/2: Loss: \S+, Reconstruction: \S+, KL: \S+, KLD weight: \S+, '
                        r'Validation ELBO: \S+, Time: \S+ s')

    def __eq__(self, line):
        return isinstance(line, str) and re.fullmatch(self.pattern, line) is not None

    def __repr__(self):
        return f'<line matching {self.pattern!r}>'


def test_piano_early_stopping_notes(capsys, monkeypatch):
    # PIANO's early stopping prints its two notes: an improvement, then none for patience epochs
    model = make_model('PIANO')
    notes = training_notes(train_printing_notes(model, monkeypatch, capsys, max_epochs=4, **STOP_AFTER_2_EPOCHS))

    assert notes[2] == 'Epoch improvement of inf >= min_delta of 1000000.000'
    assert notes[3] == 'No improvement in the last 1 epochs. Early stopping'
    assert model.best_epoch is not None


def test_scvi_early_stopping_note(capsys, monkeypatch):
    # SCVI's early stopping cannot see an improvement after its first epoch (min_delta far above any change), so it
    # stops after patience 1 with its one note, after the last epoch line
    lines = train_printing_notes(make_model('SCVI'), monkeypatch, capsys, max_epochs=10, **STOP_AFTER_2_EPOCHS)

    stop_note = 'No improvement of the validation ELBO in the last 1 epochs. Early stopping'
    assert lines.count(stop_note) == 1
    n_epoch_lines = len([line for line in lines if EPOCH_LINE.match(line)])
    assert 1 <= n_epoch_lines < 10
    assert EPOCH_LINE.match(lines[lines.index(stop_note) - 1])


@pytest.mark.parametrize('class_name', ['PIANO', 'SCVI'])
def test_model_last_note_counts_epochs_trained(tmp_path, capsys, monkeypatch, class_name):
    # Epochs trained (counted from 1), as model_epochs=<N>.pt and best_epoch count them: early stopping ends training
    # after 2 of 5 epochs
    lines = train_printing_notes(make_model(class_name), monkeypatch, capsys, max_epochs=5,
                                 checkpoint_dir=str(tmp_path), **STOP_AFTER_2_EPOCHS)

    assert f'Model of the last epoch, after 2 epochs, saved to {tmp_path}/model_last.pt' in lines
