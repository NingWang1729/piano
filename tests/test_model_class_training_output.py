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

# Tests of the training output of piano.model.SCVI and piano.model.PIANO. train() prints one line per epoch to the
# caller's stdout, "Epoch n/N: " (n counted from 1 within each call, N = max_epochs) with the mode's losses and the
# epoch's time, and nothing else of the Composer's notes; the minibatch progress bar (stderr) is off unless
# show_minibatch_progress=True, and then labeled with the same "Epoch n/N"; enable_progress_bar=False turns off all
# training output, so asking for the bar with it is a ValueError. None of this changes a training number, and train()
# keeps none of its output on the model's Composer. The plain Composer prints as before.

import io
import pickle
import re
import shutil
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano
from piano import Composer

N_CELLS = 200
N_GENES = 30
SEED = 0
# Small explicit settings: a tiny network, uncompiled, CPU memory mode; three epochs of minibatches of 64 cells
SMALL_NETWORK = {'n_hidden': 16, 'n_layers': 1, 'n_latent': 4}
SMALL_SETUP = {'memory_mode': 'CPU', 'compile_model': False, 'batch_key': 'batch'}
TRAIN = {'max_epochs': 3, 'batch_size': 64, 'accelerator': 'cpu'}
# The fields of each mode's epoch line, in order: scVI mode's training loss and its parts, PIANO mode's losses (the
# Composer's names), the KL (and adversary) weight, then the epoch's time
SCVI_FIELDS = ['Loss', 'Reconstruction', 'KL', 'KLD weight', 'Time']
# scVI mode with the validation cells scored (early stopping or checkpoint_epochs)
SCVI_VALIDATION_FIELDS = ['Loss', 'Reconstruction', 'KL', 'KLD weight', 'Validation ELBO', 'Time']
PIANO_FIELDS = ['Total', 'Elbo', 'Nll', 'Kld', 'Adv', 'Ref', 'KLD weight', 'ADV weight', 'Time']
FIELDS = {'SCVI': SCVI_FIELDS, 'PIANO': PIANO_FIELDS}
CLASS_NAMES = ['SCVI', 'PIANO']
# A tqdm progress bar's count and timing, e.g. "3/3 [00:00<00:00, 50.1batch/s]"
PROGRESS_BAR = re.compile(r'\d+/\d+ \[')


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, a small model of either class, and readers of the printed epoch lines
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))},
                       index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


@pytest.fixture(autouse=True)
def same_seed_for_every_model():
    # Every model of a test draws its weights from the same seed; the user's seed is restored afterwards
    original = piano.settings.seed
    piano.settings.seed = SEED
    yield
    piano.settings.seed = original


@pytest.fixture(autouse=True)
def run_in_tmp_path(tmp_path, monkeypatch):
    # Any file training might write lands in tmp_path
    monkeypatch.chdir(tmp_path)


def model_class(name):
    """
    piano.model.SCVI or piano.model.PIANO, imported here rather than at the top of the module, so that the plain
    Composer's tests run where piano.model does not exist.
    """
    import piano.model
    return getattr(piano.model, name)


def make_model(name, **kwargs):
    """A small model of the class name on make_adata()."""
    return model_class(name)(make_adata(), **{**SMALL_SETUP, **SMALL_NETWORK, **kwargs})


def epoch_lines(text):
    """The lines of text that start with 'Epoch '."""
    return [line for line in text.splitlines() if line.startswith('Epoch ')]


def assert_field_values(line, fields):
    """The part of an epoch line after "Epoch n/N: ": the fields in this order, each a number (Time in seconds)."""
    pairs = [pair.split(': ') for pair in line.split(': ', 1)[1].split(', ')]
    assert [pair[0] for pair in pairs] == fields, line
    for name, value in pairs:
        if name == 'Time':
            assert re.fullmatch(r'\d+\.\d s', value), line
        else:
            float(value)  # Raises for anything but a number


def assert_epoch_lines(stdout, n_lines, max_epochs, fields):
    """
    stdout holds only epoch lines (no other Composer note), n_lines of them, numbered "Epoch 1/N: " to
    "Epoch n_lines/N: " in order with N = max_epochs, each with the fields.
    """
    lines = [line for line in stdout.splitlines() if line.strip()]
    assert lines == epoch_lines(stdout), stdout
    assert [line.split(': ', 1)[0] for line in lines] == [f'Epoch {n}/{max_epochs}' for n in range(1, n_lines + 1)]
    for line in lines:
        assert_field_values(line, fields)


def assert_no_progress_bar(stderr):
    """No minibatch progress bar on stderr: neither its label nor its count."""
    assert 'Epoch' not in stderr
    assert not PROGRESS_BAR.search(stderr), stderr


def assert_no_output_file_kept(composer):
    """
    The model's Composer keeps no output file once train() returned or raised (the stream is an argument of the
    call): the Composer still pickles (a captured or real stdout cannot be pickled, so a file left on it would break
    save()), and none of its attributes is a file object (a StringIO would pickle).
    """
    pickle.dumps(composer)
    assert not [name for name, value in vars(composer).items() if isinstance(value, io.IOBase)]


# ---------------------------------------------------------------------------
# Default output: one line per epoch on stdout, nothing else of the Composer's, no minibatch bar
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', CLASS_NAMES)
def test_default_train_prints_one_line_per_epoch_and_no_other_note(name, tmp_path, capfd):
    # With checkpoint_dir, so the Composer's "... saved to ..." notes would be printed if they were not kept quiet; the
    # settings line ("Training started ..." / "Training in scVI mode ...") and the compiling note too
    model = make_model(name)
    model.train(**TRAIN, checkpoint_dir=str(tmp_path / 'checkpoints'))
    stdout = capfd.readouterr().out

    assert_epoch_lines(stdout, TRAIN['max_epochs'], TRAIN['max_epochs'], FIELDS[name])
    for note in ['Training started', 'Training in scVI mode', 'Compil', 'saved to', 'Preparing']:
        assert note not in stdout


@pytest.mark.parametrize('name', CLASS_NAMES)
def test_default_train_shows_no_minibatch_bar(name, capfd):
    # The minibatch bar is off by default (it was on before the change)
    make_model(name).train(**TRAIN)

    assert_no_progress_bar(capfd.readouterr().err)


@pytest.mark.parametrize('name', CLASS_NAMES)
def test_show_minibatch_progress_shows_the_bar_labeled_as_the_epoch_lines(name, capfd):
    # The bar goes to stderr, labeled with the 1-based "Epoch n/N" of the lines (not the plain Composer's "Epoch 0/N");
    # the epoch lines still go to stdout
    make_model(name).train(**TRAIN, show_minibatch_progress=True)
    captured = capfd.readouterr()

    assert 'Epoch 1/3:' in captured.err
    assert 'Epoch 3/3:' in captured.err
    assert 'Epoch 0/3' not in captured.err
    assert PROGRESS_BAR.search(captured.err)
    assert_epoch_lines(captured.out, TRAIN['max_epochs'], TRAIN['max_epochs'], FIELDS[name])


# Coverage-only: passes before and after the change (before it, the model classes printed nothing on stdout and
# enable_progress_bar=False hid the bar). capfd, so that output written to the file descriptors is caught too;
# warnings are not training output, and pytest records them rather than printing them
@pytest.mark.parametrize('name', CLASS_NAMES)
def test_enable_progress_bar_false_prints_no_training_output(name, capfd):
    model = make_model(name)
    capfd.readouterr()  # Only training's output counts
    model.train(**TRAIN, enable_progress_bar=False)
    captured = capfd.readouterr()

    assert captured.out == ''
    assert captured.err.strip() == ''


# ---------------------------------------------------------------------------
# Argument checks, before training
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', CLASS_NAMES)
def test_bar_without_any_training_output_raises_before_training(name):
    # enable_progress_bar=False turns off all training output, so asking for the bar contradicts it: a ValueError
    # naming both, raised before training (the model stays untrained)
    model = make_model(name)
    with pytest.raises(ValueError, match='show_minibatch_progress=True') as raised:
        model.train(**TRAIN, enable_progress_bar=False, show_minibatch_progress=True)

    assert 'enable_progress_bar=False' in str(raised.value)
    assert not model.is_trained
    assert model.history is None


@pytest.mark.parametrize('name', CLASS_NAMES)
@pytest.mark.parametrize('value', ['False', 'True'])
def test_non_bool_show_minibatch_progress_raises_naming_the_value(name, value):
    # A string, e.g. copied from the command line's --show_minibatch_progress False, would be true: a ValueError
    # naming the value, before training
    model = make_model(name)
    with pytest.raises(ValueError, match='show_minibatch_progress') as raised:
        model.train(**TRAIN, show_minibatch_progress=value)

    assert repr(value) in str(raised.value)
    assert not model.is_trained


# ---------------------------------------------------------------------------
# Lines are flushed as they are printed, so they appear live in log files
# ---------------------------------------------------------------------------
class FlushRecordingStringIO(io.StringIO):
    """A StringIO that records its text at every flush."""

    def __init__(self):
        super().__init__()
        self.flushed_texts = []

    def flush(self):
        self.flushed_texts.append(self.getvalue())
        super().flush()


@pytest.mark.parametrize('name', CLASS_NAMES)
def test_each_epoch_line_is_flushed(name, monkeypatch):
    # stdout is replaced for the call (the lines go to the caller's sys.stdout); after each epoch line there is a
    # flush whose text ends with that line, so no line waits in a buffer for the next
    stdout = FlushRecordingStringIO()
    model = make_model(name)
    with monkeypatch.context() as patch:
        patch.setattr(sys, 'stdout', stdout)
        model.train(**TRAIN)

    lines = epoch_lines(stdout.getvalue())
    assert len(lines) == TRAIN['max_epochs']
    flushed_line_counts = {len(epoch_lines(text)) for text in stdout.flushed_texts if text.endswith('\n')}
    assert set(range(1, TRAIN['max_epochs'] + 1)) <= flushed_line_counts


# ---------------------------------------------------------------------------
# The output settings change no training number
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name, model_kwargs', [('SCVI', {'exact': True}), ('PIANO', {})], ids=['SCVI_exact', 'PIANO'])
@pytest.mark.parametrize('output_settings', [{'enable_progress_bar': False}, {'show_minibatch_progress': True}],
                         ids=['no_output', 'minibatch_bar'])
def test_output_settings_change_no_training_number(name, model_kwargs, output_settings):
    # The same latents (and SCVI's per-epoch history) as with the default output, bit for bit: printing the lines,
    # timing the epochs and drawing the bar use no random numbers and change no computation
    default, other = make_model(name, **model_kwargs), make_model(name, **model_kwargs)
    default.train(**TRAIN)
    other.train(**TRAIN, **output_settings)

    np.testing.assert_array_equal(other.get_latent_representation(), default.get_latent_representation())
    if default.history is None:
        assert other.history is None
    else:
        assert set(other.history) == set(default.history)
        for key, frame in default.history.items():
            pd.testing.assert_frame_equal(other.history[key], frame, check_exact=True)


# ---------------------------------------------------------------------------
# Numbering: early stopping, second calls, loaded models
# ---------------------------------------------------------------------------
def test_early_stopping_prints_fewer_lines_counted_to_max_epochs(capfd):
    # scVI mode with early stopping that cannot see an improvement (min_delta far above any change) stops after its
    # patience: fewer lines than max_epochs, still counted out of max_epochs, each with the validation ELBO scored for
    # early stopping
    model = make_model('SCVI')
    model.train(**{**TRAIN, 'max_epochs': 10}, early_stopping=True, early_stopping_patience=1,
                early_stopping_min_delta=1e6)
    stdout = capfd.readouterr().out
    n_lines = len(epoch_lines(stdout))

    assert 1 <= n_lines < 10
    assert all('Validation ELBO' in line for line in epoch_lines(stdout))
    assert_epoch_lines(stdout, n_lines, 10, SCVI_VALIDATION_FIELDS)


@pytest.mark.parametrize('name', CLASS_NAMES)
def test_second_train_call_counts_its_epochs_from_one(name, capfd):
    # "Epoch n/N" counts within each call (the history goes on counting, the lines do not), and no output file is
    # left on the Composer after each call
    model = make_model(name)
    model.train(**TRAIN)
    assert_no_output_file_kept(model._composer)
    capfd.readouterr()
    model.train(**{**TRAIN, 'max_epochs': 2})

    assert_epoch_lines(capfd.readouterr().out, 2, 2, FIELDS[name])
    assert_no_output_file_kept(model._composer)


@pytest.mark.parametrize('name', CLASS_NAMES)
def test_loaded_model_prints_epoch_lines_and_keeps_no_output_file(name, tmp_path, capfd):
    # A saved and loaded model trains on with the same output, and its Composer keeps no output file afterwards
    model = make_model(name)
    model.train(**TRAIN)
    model.save(str(tmp_path / 'model'))
    loaded = model_class(name).load(str(tmp_path / 'model'), adata=make_adata(), accelerator='cpu')
    capfd.readouterr()
    loaded.train(**{**TRAIN, 'max_epochs': 2})

    assert_epoch_lines(capfd.readouterr().out, 2, 2, FIELDS[name])
    assert_no_output_file_kept(loaded._composer)


@pytest.mark.parametrize('name', CLASS_NAMES)
def test_output_settings_of_a_call_do_not_carry_into_the_next(name, tmp_path, capfd):
    # Each call gives its own output settings: a call with the bar leaves the next call at the defaults (lines, no
    # bar). checkpoint_dir is a training setting every call gives (as before the change, coverage): a call with one
    # leaves the next, without one, writing no files, also not into the first call's folder (removed in between)
    model = make_model(name)
    model.train(**TRAIN, show_minibatch_progress=True, checkpoint_dir=str(tmp_path / 'first'))
    first = capfd.readouterr()
    shutil.rmtree(tmp_path / 'first')
    model.train(**{**TRAIN, 'max_epochs': 2})
    second = capfd.readouterr()

    assert PROGRESS_BAR.search(first.err)
    assert_no_progress_bar(second.err)
    assert_epoch_lines(second.out, 2, 2, FIELDS[name])
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# train() keeps no output file on the Composer, also when training raises
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', CLASS_NAMES)
def test_no_output_file_is_kept_after_train(name, tmp_path):
    # After train() the Composer pickles as before, so save() works and its pickle loads as a plain Composer
    model = make_model(name)
    model.train(**TRAIN)

    assert_no_output_file_kept(model._composer)
    model.save(str(tmp_path / 'model'))


def fail_to_compile(*args, **kwargs):
    raise RuntimeError('training failed (test)')


@pytest.mark.parametrize('name', CLASS_NAMES)
def test_no_output_file_is_kept_after_train_raises(name, tmp_path, capfd, monkeypatch):
    # Training fails after it started (the training step cannot be built, patched in the training loop's module so
    # that the Composer instance itself is unchanged): the model still saves, and a later train() prints its lines as
    # usual
    import piano.core.trainer  # Here, so this file is collected where the module does not exist
    model = make_model(name)
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match='training failed'):
        patch.setattr(piano.core.trainer, 'prepared_train_step', fail_to_compile)
        model.train(**TRAIN)

    assert_no_output_file_kept(model._composer)
    model.save(str(tmp_path / 'model'))
    capfd.readouterr()
    model.train(**TRAIN)
    assert_epoch_lines(capfd.readouterr().out, TRAIN['max_epochs'], TRAIN['max_epochs'], FIELDS[name])


# ---------------------------------------------------------------------------
# The plain Composer prints as before
# ---------------------------------------------------------------------------
def make_composer(tmp_path, mode):
    """A small Composer of the mode, writing its checkpoints to tmp_path."""
    covariates = {'batch_key': 'batch'} if mode == 'scvi' else {'categorical_covariate_keys': ['batch']}
    return Composer(make_adata(), mode=mode, **covariates, memory_mode='CPU', compile_model=False, n_hidden=16,
                    n_layers=1, latent_size=4, max_epochs=2, batch_size=64, deterministic=False, outdir=str(tmp_path))


# Coverage-only: passes before and after the change. Composer.train prints its settings line and today's epoch lines
# ("Epoch Total: ..." in PIANO mode, "Epoch 0 Reconstruction: ..." in scVI mode, without the model classes' "n/N" and
# time) to stdout, and its minibatch bar on stderr with the 0-based "Epoch 0/N" label
@pytest.mark.parametrize('mode, settings_line, epoch_line', [
    ('piano', 'Training started', r'Epoch Total: \S+, Elbo: \S+, Nll: \S+, Kld: \S+, Adv: \S+, Ref: \S+, '
                                  r'KLD weight: \S+, ADV weight: \S+'),
    ('scvi', 'Training in scVI mode', r'Epoch [01] Reconstruction: \S+, KL: \S+, KLD weight: \S+'),
])
def test_plain_composer_prints_as_before(tmp_path, capfd, mode, settings_line, epoch_line):
    composer = make_composer(tmp_path, mode)
    capfd.readouterr()
    composer.train()
    captured = capfd.readouterr()

    assert settings_line in captured.out
    lines = epoch_lines(captured.out)
    assert len(lines) == 2
    assert all(re.fullmatch(epoch_line, line) for line in lines), lines
    if mode == 'scvi':
        assert [line.split(' ', 2)[1] for line in lines] == ['0', '1']
    assert 'Epoch 0/2:' in captured.err
    assert 'Time:' not in captured.out
