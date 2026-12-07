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
import subprocess
import sys

import numpy as np
import pytest

import piano

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def restore_piano_seed():
    """Put piano.settings.seed back after each test, since the tests set it."""
    seed = piano.settings.seed
    yield
    piano.settings.seed = seed


def test_seed_defaults_to_zero():
    # In a new process, since other tests in this session set the seed
    result = subprocess.run([sys.executable, '-c', 'import piano; print(repr(piano.settings.seed))'], cwd=REPO_ROOT,
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '0'


def test_seed_can_be_set():
    piano.settings.seed = 5
    assert piano.settings.seed == 5


@pytest.mark.parametrize('seed', [0, 2**32 - 1, np.int64(7)])
def test_seed_limits_and_numpy_integers_are_stored_as_int(seed):
    piano.settings.seed = seed
    assert piano.settings.seed == seed and type(piano.settings.seed) is int


def test_misspelled_setting_raises():
    with pytest.raises(AttributeError):
        piano.settings.sed = 1


@pytest.mark.parametrize('seed', [-1, 2**32, 1.5, '5', None, True])
def test_seed_outside_0_to_2_32_minus_1_or_not_int_raises(seed):
    # The model classes seed numpy's generator with it, which takes integers from 0 to 2**32 - 1; the old value stays
    piano.settings.seed = 5
    with pytest.raises(ValueError, match='piano.settings.seed'):
        piano.settings.seed = seed
    assert piano.settings.seed == 5
