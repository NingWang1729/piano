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

Settings shared by the test files that build a Config directly with build_config, rather than through a model class.
"""

import dataclasses

import piano
from piano.core.config import GROUPS
from piano.model._arguments import UNEXPOSED_SETTING_DEFAULTS

# The values a PIANO model on the CPU gives the settings whose field has no default and that UNEXPOSED_SETTING_DEFAULTS
# leaves out: its constructor's defaults (num_workers 0, which 'auto' gives on the CPU), and memory_mode 'CPU', which it
# picks without a GPU and which keeps the tests' data on the CPU on GPU nodes too. No files, no seed, and no
# determinism flags, so a test that needs one passes it
PIANO_ON_THE_CPU = {
    'mode': 'piano', 'dropout_rate': 0.1, 'distribution': 'nb', 'num_workers': 0, 'memory_mode': 'CPU',
    'deterministic': False, 'random_seed': None, 'outdir': None, 'copy_adata': False,
}


def config_arguments(**overrides):
    """
    Return build_config's arguments for a PIANO-mode model on the CPU, updated by overrides.

    Every Config field is given: its field default if it has one, else the model classes' value. Settings left as None
    take the mode's defaults in build_config.
    """
    fields = [field for group in GROUPS.values() for field in dataclasses.fields(group)]
    defaults = {
        field.name: UNEXPOSED_SETTING_DEFAULTS.get(field.name) if field.default is dataclasses.MISSING else field.default
        for field in fields
    }
    return {**defaults, **PIANO_ON_THE_CPU, **overrides}


def turn_notes_on(monkeypatch):
    """
    Make the model classes print piano's notes (compilation, training start, saved files, early stopping) in this test.

    monkeypatch turns them off again after the test. The tests of notes call this, so the private switch is named in
    one place.
    """
    monkeypatch.setattr(piano._settings, '_print_notes', True)
