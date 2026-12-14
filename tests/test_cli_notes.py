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

# Tests of piano's notes in the model classes and the command-line scripts: the classes print only their epoch lines
# unless piano's private notes switch is on, which the scripts turn on; the notes, and the error of a training run that
# diverged, count epochs from 1, as best_epoch does.

import subprocess
import sys
import textwrap

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano
import piano._settings
import piano.model
from test_cli_model_classes import OUTPUT_RUNS, SMALL_NETWORK_FLAGS, script_args
from test_cli_model_classes import data_paths, script_env  # noqa: F401 (pytest fixtures)
from test_cli_scvi_mode import CLI_ENTRY_POINTS, REPO_ROOT, RUN_ENTRY_POINTS

N_CELLS = 64
N_GENES = 12
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
CLASSES = {'SCVI': piano.model.SCVI, 'PIANO': piano.model.PIANO}
MAX_EPOCHS = 3


def turn_notes_on(monkeypatch):
    """
    Make the model classes print piano's notes in this test; monkeypatch turns them off again after it.

    The one place in this file that turns notes on, so a change to the private switch changes only this helper.
    """
    monkeypatch.setattr(piano._settings, '_print_notes', True)


def make_adata(duplicate_entries=False):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': np.resize(['a', 'b'], N_CELLS)}, index=[str(i) for i in range(N_CELLS)])
    counts = csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32))
    if duplicate_entries:
        # The first stored value of the first cell stored twice: a CSR matrix with one duplicate entry
        assert counts.indptr[1] > 0
        counts = csr_matrix((np.insert(counts.data, 0, counts.data[0]), np.insert(counts.indices, 0, counts.indices[0]),
                             np.concatenate([[0], counts.indptr[1:] + 1])), shape=counts.shape)
    adata = ad.AnnData(X=counts, obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def train_and_capture(capsys, class_name, tmp_path, duplicate_entries=False):
    """
    Build and train a small model on the CPU with checkpoint_dir, then embed its cells; return it and everything it
    printed to stdout. Duplicate entries are stored in SparseCPU memory mode, which notes them.
    """
    capsys.readouterr()
    memory_mode = 'SparseCPU' if duplicate_entries else 'CPU'
    model = CLASSES[class_name](make_adata(duplicate_entries), batch_key='batch',
                                **{**SMALL, 'memory_mode': memory_mode})
    model.train(max_epochs=MAX_EPOCHS, batch_size=16, accelerator='cpu', checkpoint_dir=str(tmp_path))
    model.get_latent_representation()
    return model, capsys.readouterr().out


# ---------------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------------
def test_notes_are_off_by_default():
    # In a new process, since this session's tests turn them on
    result = subprocess.run([sys.executable, '-c', 'import piano._settings; print(piano._settings._prints_notes())'],
                            cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'False'


def test_the_notes_switch_is_not_a_public_setting():
    # The switch is private for now: piano.settings holds only the seed, so setting print_notes there raises
    with pytest.raises(AttributeError):
        piano.settings.print_notes = True


@pytest.mark.parametrize('value', [1, 0, 'True', None, np.bool_(True)])
def test_the_notes_switch_takes_only_a_bool(value, monkeypatch):
    turn_notes_on(monkeypatch)
    with pytest.raises(ValueError, match='print_notes must be True or False'):
        piano._settings._set_print_notes(value)
    assert piano._settings._prints_notes() is True


# ---------------------------------------------------------------------------
# The model classes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', list(CLASSES))
def test_model_classes_print_only_epoch_lines_by_default(capsys, tmp_path, class_name):
    _, out = train_and_capture(capsys, class_name, tmp_path, duplicate_entries=True)
    lines = out.strip().splitlines()
    assert len(lines) == MAX_EPOCHS and all(line.startswith('Epoch ') for line in lines), out


@pytest.mark.parametrize('class_name', list(CLASSES))
def test_notes_on_print_the_training_notes(capsys, tmp_path, class_name, monkeypatch):
    turn_notes_on(monkeypatch)
    _, out = train_and_capture(capsys, class_name, tmp_path, duplicate_entries=True)

    assert 'Compilation turned off (compile_model=False)' in out
    assert 'using device=cpu and memory_mode=SparseCPU' in out
    assert 'adata.X has 1 duplicate entries' in out
    assert f'saved to {tmp_path}/model_checkpoint.pt' in out


def test_the_piano_final_weights_note_names_best_epoch(capsys, tmp_path, monkeypatch):
    turn_notes_on(monkeypatch)
    model, out = train_and_capture(capsys, 'PIANO', tmp_path)
    assert f'Best model at epoch {model.best_epoch} saved to {tmp_path}/model_checkpoint.pt' in out


def test_the_scvi_final_weights_note_counts_epochs_from_1(capsys, tmp_path, monkeypatch):
    # SCVI keeps the last epoch's weights: with MAX_EPOCHS epochs, the last is epoch MAX_EPOCHS, as in its epoch lines
    turn_notes_on(monkeypatch)
    _, out = train_and_capture(capsys, 'SCVI', tmp_path)
    assert f'Model of the last epoch ({MAX_EPOCHS}) saved to {tmp_path}/model_checkpoint.pt' in out
    assert f'Epoch {MAX_EPOCHS}/{MAX_EPOCHS}:' in out


def test_the_divergence_error_counts_epochs_from_1():
    # Every loss is NaN, so the first epoch, "Epoch 1/N" in the epoch lines, diverges. NaN is added, not multiplied in:
    # the gradients stay finite, so the epoch reaches its end, where the error is raised
    model = piano.model.SCVI(make_adata(), batch_key='batch', **SMALL)
    training_step = model.module.training_step

    def diverging_training_step(batch, kld_weight, adv_weight):
        return {key: value + float('nan') for key, value in training_step(batch, kld_weight, adv_weight).items()}

    model.module.training_step = diverging_training_step
    with pytest.raises(RuntimeError, match='Training diverged in epoch 1:'):
        model.train(max_epochs=MAX_EPOCHS, batch_size=16, accelerator='cpu')


@pytest.mark.parametrize('class_name', list(CLASSES))
def test_the_switch_is_read_at_each_call(capsys, tmp_path, class_name, monkeypatch):
    # Turned on after construction, it reaches the next train() call
    model = CLASSES[class_name](make_adata(), batch_key='batch', **SMALL)
    turn_notes_on(monkeypatch)
    capsys.readouterr()
    model.train(max_epochs=1, batch_size=16, accelerator='cpu')
    assert 'using device=cpu and memory_mode=CPU' in capsys.readouterr().out


@pytest.mark.parametrize('class_name', list(CLASSES))
def test_notes_on_change_no_result(capsys, tmp_path, class_name, monkeypatch):
    quiet, _ = train_and_capture(capsys, class_name, tmp_path / 'quiet')
    turn_notes_on(monkeypatch)
    noted, _ = train_and_capture(capsys, class_name, tmp_path / 'noted')

    np.testing.assert_array_equal(noted.get_latent_representation(), quiet.get_latent_representation())
    for name, weight in quiet.module.state_dict().items():
        assert torch.equal(weight, noted.module.state_dict()[name]), name


# ---------------------------------------------------------------------------
# The command-line scripts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('run', list(OUTPUT_RUNS))
def test_scripts_turn_the_notes_on(tmp_path, data_paths, script_env, run):
    # A fresh interpreter replaces train() with a function that prints the switch and stops the script there
    entry_point, configuration = OUTPUT_RUNS[run]
    args = script_args(configuration, data_paths, tmp_path / 'outdir')
    code = f'''
        import runpy, sys
        import piano, piano.model

        class TrainingStarted(Exception):
            pass

        def record_train(self, **kwargs):
            print('print_notes:', piano._settings._prints_notes(), file=sys.__stdout__, flush=True)
            raise TrainingStarted

        for model_class in (piano.model.PIANO, piano.model.SCVI):
            model_class.train = record_train
        sys.argv = {['entry_point', *args]!r}
        try:
            {RUN_ENTRY_POINTS[entry_point]}
        except TrainingStarted:
            pass
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True,
                            text=True, timeout=600, env=script_env)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == 'print_notes: True'


def test_the_script_prints_the_notes_end_to_end(tmp_path, data_paths, script_env):
    # One small PIANO-mode run of python -m piano: the notes print, numbered from 1 as the epoch lines
    entry_point, configuration = OUTPUT_RUNS['piano-piano']
    args = script_args(configuration, data_paths, tmp_path / 'outdir') + [*SMALL_NETWORK_FLAGS, '--max_epochs', '1']
    result = subprocess.run(CLI_ENTRY_POINTS[entry_point] + args, cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=900, env=script_env)

    assert result.returncode == 0, result.stderr[-3000:]
    assert 'Training started using device=cpu' in result.stdout
    assert 'Best model at epoch 1 saved to' in result.stdout
    assert 'Epoch 1/1:' in result.stdout
