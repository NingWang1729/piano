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

Package-wide settings, as piano.settings (the counterpart of scvi.settings).
"""

import numbers

# Largest seed numpy's legacy generator (and scvi.settings.seed) accepts; the model classes seed it with this value
MAX_SEED = 2**32 - 1


class Settings:
    """
    piano.settings: settings read by piano's model classes.

    seed (default 0) is the random seed of a model class created afterwards: it is read at each construction (an
    explicit random_seed wins), so setting it changes models created later, not existing ones. Unlike scvi.settings.seed,
    setting it reseeds nothing at once.
    """
    # Only the settings below, so a misspelled name (piano.settings.sed = 1) raises AttributeError instead of doing nothing
    __slots__ = ('_seed',)

    def __init__(self):
        self.seed = 0

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, seed):
        # bool is an Integral too, but True or False is no seed
        if not isinstance(seed, numbers.Integral) or isinstance(seed, bool) or not 0 <= seed <= MAX_SEED:
            raise ValueError(f"piano.settings.seed must be an integer from 0 to 2**32 - 1, not {seed!r}")
        self._seed = int(seed)


settings = Settings()
