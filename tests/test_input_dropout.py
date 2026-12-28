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

import numpy as np
import pytest

from piano.model import PIANO
from test_decoder_dropout import make_adata

@pytest.mark.parametrize('rate', [None, False, -0.1, 1, np.nan, np.inf, '0.1'])
def test_invalid_input_dropout(rate):
    with pytest.raises(ValueError, match='input_dropout_rate'):
        PIANO(make_adata(), input_dropout_rate=rate)

def test_train_and_reload_with_input_dropout(tmp_path):
    # Write only to the temporary model folder for this test.
    adata = make_adata(n_cells=64)
    model = PIANO(adata, input_dropout_rate=0.2, batch_key='batch', memory_mode='CPU', n_hidden=8, n_layers=1,
                  num_workers=0, compile_model=False, random_seed=12)
    model.train(max_epochs=1, batch_size=16, accelerator='cpu')
    model.save(tmp_path / 'model')
    loaded = PIANO.load(tmp_path / 'model', adata=adata, accelerator='cpu')
    assert loaded.settings['input_dropout_rate'] == 0.2
    np.testing.assert_array_equal(model.get_latent_representation(), loaded.get_latent_representation())
