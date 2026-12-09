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

# Tests of what one training call writes, decided by that call's output settings: the per-call output fields of the
# settings object (OutputConfig: whether epoch lines show and in which form, the minibatch progress bar, the Composer's
# notes and the checkpoint subfolder), the package-private unit piano.core.training_output that writes epoch lines, the
# bar, notes and checkpoint files from them, and the Composer's printed notes and files, which must stay as they were.
# The model classes' side (one line per epoch, the bar, settings that do not carry over between calls or into a saved
# Composer) is in test_model_class_training_output.py and test_model_class_save_load.py.

import dataclasses
import io
import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano import Composer
from piano.core.config import Config, OutputConfig, build_config
from piano.core.training_output import (CheckpointFiles, epoch_label, format_piano_losses, format_scvi_losses,
                                        minibatches, note, write_epoch_line)
from settings_helpers import config_arguments, turn_notes_on

N_CELLS = 200
N_GENES = 30
# Small explicit settings: a tiny network, uncompiled, CPU memory mode, two epochs of minibatches of 64 cells
SMALL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 4, 'batch_size': 64, 'max_epochs': 2, 'memory_mode': 'CPU',
         'compile_model': False, 'deterministic': False}
COVARIATES = {'piano': {'categorical_covariate_keys': ['batch']}, 'scvi': {'batch_key': 'batch'}}

# The per-call output settings and the Composer's values of them, which every Config gets unless a call replaces them:
# composer-form epoch lines (0-based "Epoch 0/N" labels), the minibatch bar, the Composer's notes, files in
# outdir/checkpoints
COMPOSER_OUTPUT = {
    'print_epoch_lines': True, 'epoch_line_format': 'composer', 'show_minibatch_progress': True, 'print_notes': True,
    'checkpoint_subfolder': 'checkpoints',
}
# The fields OutputConfig had before the per-call ones, with plain values (no files) for direct construction
FILE_OUTPUT = {'outdir': None, 'run_name': 'output_test', 'save_initial_weights': False,
               'checkpoint_every_n_epochs': None, 'checkpoint_epochs': None}


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, a small Composer, an output group, a tiny network
# ---------------------------------------------------------------------------
def make_adata():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(mode='piano', **kwargs):
    return Composer(make_adata(), mode=mode, **COVARIATES[mode], **{**SMALL, 'outdir': None, **kwargs})


def small_piano_config():
    """Return the Config of a small PIANO-mode model, from build_config, with the output settings' field defaults."""
    config, _ = build_config(N_CELLS, **config_arguments(**COVARIATES['piano'], **SMALL))
    return config


def make_output(**changes):
    """An OutputConfig with FILE_OUTPUT's values and the Composer's per-call values, updated by changes."""
    return OutputConfig(**{**FILE_OUTPUT, **COMPOSER_OUTPUT, **changes})


def model_class_output(**changes):
    """The output of a model class's call: model-class lines (1-based), no bar, no notes, files in outdir itself."""
    return make_output(epoch_line_format='model class', show_minibatch_progress=False, print_notes=False,
                       checkpoint_subfolder=None, **changes)


def tiny_network():
    return torch.nn.Linear(2, 1)


def same_weights(saved, network):
    return all(torch.equal(saved[name], value) for name, value in network.state_dict().items())


# ---------------------------------------------------------------------------
# The per-call output settings are fields of the settings object
# ---------------------------------------------------------------------------
def test_new_config_has_the_composer_output_settings():
    # A Composer's Config holds the Composer's per-call output, as the plain Composer always printed and wrote
    config = small_piano_config()
    for name, value in COMPOSER_OUTPUT.items():
        assert getattr(config.output, name) == value, name
    # They are fields of the output group, with the Composer's values as their defaults
    defaults = {field.name: field.default for field in dataclasses.fields(OutputConfig)}
    assert {name: defaults[name] for name in COMPOSER_OUTPUT} == COMPOSER_OUTPUT


def test_replace_sets_a_calls_output_settings_and_leaves_the_config():
    config = small_piano_config()
    output = model_class_output()
    replaced = config.replace(**{name: getattr(output, name) for name in COMPOSER_OUTPUT})

    assert replaced.output.epoch_line_format == 'model class' and replaced.output.checkpoint_subfolder is None
    assert not replaced.output.show_minibatch_progress and not replaced.output.print_notes
    # The other groups are kept, and the Config that was replaced is unchanged
    assert (replaced.model, replaced.data, replaced.training) == (config.model, config.data, config.training)
    assert config.output.epoch_line_format == 'composer'


# Bad values of the per-call output settings: each raises a ValueError naming the setting and the value
INVALID_OUTPUT = {
    'print_epoch_lines': 'False',
    'show_minibatch_progress': 1,
    'print_notes': None,
    'epoch_line_format': 'scvi-tools',
    'checkpoint_subfolder': '',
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


def test_epoch_line_format_error_lists_the_formats():
    with pytest.raises(ValueError) as raised:
        make_output(epoch_line_format='scvi-tools')
    assert "'composer'" in str(raised.value) and "'model class'" in str(raised.value)


def test_per_call_output_settings_round_trip_as_plain_values():
    config = small_piano_config().replace(epoch_line_format='model class', checkpoint_subfolder=None,
                                       show_minibatch_progress=False)
    assert Config.from_dict(config.as_dict()) == config


@pytest.mark.parametrize('name', COMPOSER_OUTPUT)
def test_per_call_output_settings_are_not_composer_settings(name):
    # Coverage (passes before the change too): the Composer keeps its output; no argument, attribute or
    # configure_training setting of the Composer sets them, so no new public name appears
    pianist = make_composer()
    assert not hasattr(pianist, name)
    with pytest.raises(TypeError):
        pianist.configure_training(**{name: COMPOSER_OUTPUT[name]})
    with pytest.raises(TypeError):
        make_composer(**{name: COMPOSER_OUTPUT[name]})


# ---------------------------------------------------------------------------
# Epoch labels and lines
# ---------------------------------------------------------------------------
def test_epoch_label_counts_from_zero_for_the_composer_and_from_one_for_the_model_classes():
    assert epoch_label(0, 3, make_output()) == 'Epoch 0/3'
    assert epoch_label(0, 3, model_class_output()) == 'Epoch 1/3'
    assert epoch_label(2, 3, model_class_output()) == 'Epoch 3/3'


def test_composer_epoch_line_is_the_composers_text():
    stream = io.StringIO()
    write_epoch_line(make_output(), stream, 0, 3, 0.0, composer_text='0 Reconstruction: 1.000',
                     model_class_text='Loss: 2.000, Reconstruction: 1.000')
    assert stream.getvalue() == 'Epoch 0 Reconstruction: 1.000\n'


def test_model_class_epoch_line_is_numbered_from_one_and_timed():
    import time

    stream = io.StringIO()
    write_epoch_line(model_class_output(), stream, 1, 3, time.perf_counter(), composer_text='unused',
                     model_class_text='Loss: 2.000, KL: 0.500')
    assert re.fullmatch(r'Epoch 2/3: Loss: 2\.000, KL: 0\.500, Time: \d+\.\d s\n', stream.getvalue())


@pytest.mark.parametrize('output', [make_output, model_class_output], ids=['composer', 'model_class'])
def test_no_epoch_line_without_print_epoch_lines(output, capsys):
    stream = io.StringIO()
    write_epoch_line(output(print_epoch_lines=False), stream, 0, 3, 0.0, composer_text='a', model_class_text='b')
    assert stream.getvalue() == ''
    assert capsys.readouterr().out == ''


def test_epoch_line_is_flushed():
    class FlushCountingStringIO(io.StringIO):
        flushes = 0

        def flush(self):
            self.flushes += 1
            super().flush()

    stream = FlushCountingStringIO()
    write_epoch_line(model_class_output(), stream, 0, 3, 0.0, composer_text='a', model_class_text='b')
    assert stream.flushes >= 1


def test_loss_texts_are_the_composers():
    losses = {key: torch.tensor(value) for key, value in
              {'total': 1.0, 'elbo': 2.0, 'nll': 3.0, 'kld': 4.0, 'adv': 5.0, 'ref': 6.0}.items()}
    assert format_piano_losses(losses, torch.tensor(0.25), torch.tensor(0.5)) == (
        'Total: 1.000, Elbo: 2.000, Nll: 3.000, Kld: 4.000, Adv: 5.000, Ref: 6.000, KLD weight: 0.250000, '
        'ADV weight: 0.500000')
    metrics = {'reconstruction_loss_train': 7.0, 'kl_local_train': 8.0, 'train_loss': 9.0}
    assert format_scvi_losses(metrics, torch.tensor(0.125)) == 'Reconstruction: 7.000, KL: 8.000, KLD weight: 0.125000'


# ---------------------------------------------------------------------------
# The minibatch progress bar and the Composer's notes
# ---------------------------------------------------------------------------
def test_minibatches_shows_a_labeled_bar_on_stderr(capsys):
    assert list(minibatches([10, 20, 30], 'Epoch 1/3', make_output())) == [10, 20, 30]
    captured = capsys.readouterr()
    assert 'Epoch 1/3: ' in captured.err and '3/3' in captured.err
    assert captured.out == ''


def test_minibatches_without_the_bar_shows_nothing(capsys):
    assert list(minibatches([10, 20, 30], 'Epoch 1/3', make_output(show_minibatch_progress=False))) == [10, 20, 30]
    assert capsys.readouterr().err == ''


def test_note_prints_only_the_composers_notes(capsys):
    note(make_output(), 'Training started')
    note(model_class_output(), 'Training started (quiet)')
    assert capsys.readouterr().out == 'Training started\n'


# ---------------------------------------------------------------------------
# Checkpoint files: where, which, and the notes about them
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('subfolder', ['checkpoints', None])
def test_checkpoint_folder_is_outdir_or_its_subfolder(tmp_path, subfolder):
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path / 'out'), checkpoint_subfolder=subfolder))
    expected = f'{tmp_path}/out/checkpoints' if subfolder else f'{tmp_path}/out'
    assert checkpoints.folder == expected
    checkpoints.make_folder()
    assert (tmp_path / 'out').is_dir() and (subfolder is None or (tmp_path / 'out' / subfolder).is_dir())


def test_no_outdir_writes_no_files_and_prints_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    checkpoints = CheckpointFiles(make_output())
    network = tiny_network()
    assert checkpoints.folder is None
    checkpoints.make_folder()
    checkpoints.save_initial(network)
    checkpoints.save_epoch(0, network)
    checkpoints.save_last(0, network)
    checkpoints.save_final(network.state_dict(), pd.Index(['g1', 'g2']), 'Best model at epoch 0')
    checkpoints.save_best(network.state_dict(), best_epoch=1)
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ''


def test_initial_weights_are_saved_when_asked(tmp_path, capsys):
    network = tiny_network()
    folder = f'{tmp_path}/checkpoints'
    off = CheckpointFiles(make_output(outdir=str(tmp_path)))
    off.make_folder()
    off.save_initial(network)
    assert not (tmp_path / 'checkpoints' / 'model_epoch=-1.pt').exists()

    on = CheckpointFiles(make_output(outdir=str(tmp_path), save_initial_weights=True))
    on.make_folder()
    on.save_initial(network)
    assert same_weights(torch.load(f'{folder}/model_epoch=-1.pt', weights_only=True), network)
    assert capsys.readouterr().out == f'Model saved at {folder}/model_epoch=-1.pt\n'


def test_epoch_checkpoints_follow_both_options(tmp_path, capsys):
    # checkpoint_every_n_epochs names files by the 0-based epoch index, checkpoint_epochs by epochs trained (1-based);
    # only the latter prints a note
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path), checkpoint_every_n_epochs=2,
                                              checkpoint_epochs=(1, 3)))
    checkpoints.make_folder()
    network = tiny_network()
    for epoch_idx in range(4):
        checkpoints.save_epoch(epoch_idx, network)

    folder = f'{tmp_path}/checkpoints'
    assert sorted(p.name for p in (tmp_path / 'checkpoints').iterdir()) == [
        'model_epoch=1.pt', 'model_epoch=3.pt', 'model_epochs=1.pt', 'model_epochs=3.pt']
    assert capsys.readouterr().out == (f'Model after 1 epochs saved to {folder}/model_epochs=1.pt\n'
                                       f'Model after 3 epochs saved to {folder}/model_epochs=3.pt\n')


def test_last_final_and_best_files_and_their_notes(tmp_path, capsys):
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path), checkpoint_epochs=(1,)))
    checkpoints.make_folder()
    network = tiny_network()
    folder = f'{tmp_path}/checkpoints'
    checkpoints.save_last(2, network)
    checkpoints.save_final(network.state_dict(), pd.Index(['g1', 'g2']), 'Best model at epoch 1')
    checkpoints.save_best(network.state_dict(), best_epoch=2)

    for name in ('model_last.pt', 'model_checkpoint.pt', 'model_best.pt'):
        assert same_weights(torch.load(f'{folder}/{name}', weights_only=True), network), name
    assert (tmp_path / 'checkpoints' / 'var_names.csv').read_text() == 'g1\ng2\n'
    assert capsys.readouterr().out == (
        f'Model of the last epoch, after 3 epochs, saved to {folder}/model_last.pt\n'
        f'Best model at epoch 1 saved to {folder}/model_checkpoint.pt\n'
        f'Best model, after 2 epochs, saved to {folder}/model_best.pt\n'
    )


def test_final_model_is_noted_as_described(tmp_path, capsys):
    # scVI mode's final model is the last epoch's: the caller describes it, and the note says where it was saved
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path)))
    checkpoints.make_folder()
    checkpoints.save_final(tiny_network().state_dict(), pd.Index(['g1']), 'Model of the last epoch (2)')
    assert (tmp_path / 'checkpoints' / 'model_checkpoint.pt').exists()
    folder = f'{tmp_path}/checkpoints'
    assert capsys.readouterr().out == f'Model of the last epoch (2) saved to {folder}/model_checkpoint.pt\n'


def test_best_model_needs_checkpoint_epochs_and_warns_without_best_weights(tmp_path):
    without = CheckpointFiles(make_output(outdir=str(tmp_path / 'without')))
    without.make_folder()
    without.save_best(tiny_network().state_dict(), best_epoch=1)
    assert not (tmp_path / 'without' / 'checkpoints' / 'model_best.pt').exists()

    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path / 'with'), checkpoint_epochs=(1,)))
    checkpoints.make_folder()
    with pytest.warns(UserWarning, match='model_best.pt was not saved') as record:
        checkpoints.save_best(None, best_epoch=None)
    assert not (tmp_path / 'with' / 'checkpoints' / 'model_best.pt').exists()
    assert record[0].filename == __file__


def test_unsaved_checkpoint_epochs_warn_after_early_stopping(tmp_path, recwarn):
    checkpoints = CheckpointFiles(make_output(outdir=str(tmp_path), checkpoint_epochs=(2, 5)))
    checkpoints.warn_unsaved(n_epochs_trained=5)
    assert len(recwarn) == 0
    with pytest.warns(UserWarning, match=re.escape('checkpoint_epochs [5] were not saved')) as record:
        checkpoints.warn_unsaved(n_epochs_trained=3)
    assert record[0].filename == __file__


def test_model_class_output_writes_files_quietly_in_outdir_itself(tmp_path, capsys):
    checkpoints = CheckpointFiles(model_class_output(outdir=str(tmp_path), checkpoint_epochs=(1,)))
    checkpoints.make_folder()
    network = tiny_network()
    checkpoints.save_epoch(0, network)
    checkpoints.save_last(0, network)
    checkpoints.save_final(network.state_dict(), pd.Index(['g1', 'g2']), 'Best model at epoch 0')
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
        'Training started using device=cpu and memory_mode=CPU with up to 2 epochs and random seed 0 for run version: '
        'piano_integration',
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
        'memory_mode=CPU with up to 2 epochs and random seed 0 for run version: piano_integration',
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


# ---------------------------------------------------------------------------
# The Composer without files
# ---------------------------------------------------------------------------
def test_composer_without_outdir_writes_no_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pianist = make_composer('scvi')
    pianist.run_pipeline()

    assert pianist.checkpoint_path is None
    assert list(tmp_path.iterdir()) == []
    assert 'saved to' not in capsys.readouterr().out
