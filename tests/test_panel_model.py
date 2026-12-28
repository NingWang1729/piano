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

import json

import numpy as np
import pytest
import torch

from piano.model import PIANO
from test_cli_scvi_mode import cli_args
from test_gene_availability import panel

OPTIONS = dict(batch_key='platform', n_hidden=8, n_layers=1, n_latent=3, num_workers=0, random_seed=11,
               compile_model=False)
TRAIN = dict(max_epochs=1, batch_size=8, accelerator='cpu')

def sources():
    return [panel(['b', 'a'], ['z'] * 16), panel(['c', 'b'], ['a'] * 16)]

@pytest.mark.parametrize('mode', ['CPU', 'SparseCPU'])
def test_train_query_and_reload_unequal_panels(mode, tmp_path):
    left, right = sources()
    model = PIANO([left, right], memory_mode=mode, gene_availability='auto', **OPTIONS)
    assert list(model.var_names) == ['b', 'a', 'c']
    model.train(**TRAIN)
    latent = model.get_latent_representation()
    with pytest.warns(UserWarning, match='Model gene coverage in the query is 2 of 3'):
        left_latent = model.get_latent_representation(left)
    np.testing.assert_allclose(latent[:16], left_latent, atol=1e-6)
    own = model.get_counterfactuals(covariates=None)
    assert own.shape == (32, 3)
    assert not own[:16, 2].any() and not own[16:, 1].any()
    np.testing.assert_allclose(own.sum(axis=1), 2, atol=1e-5)
    imputed = model.get_counterfactuals(left, covariates={'platform': 'a'})
    np.testing.assert_allclose(imputed[:, 0], 1, atol=1e-5)
    assert (imputed[:, 2] > 0).all() and not imputed[:, 1].any()
    # Save and reload the union and its labels without relying on source order.
    model.save(tmp_path / 'saved')
    restored = PIANO.load(tmp_path / 'saved', adata=[right, left], accelerator='cpu')
    with pytest.warns(UserWarning, match='Model gene coverage in the query is 2 of 3'):
        np.testing.assert_array_equal(restored.get_latent_representation(left), left_latent)
    np.testing.assert_array_equal(restored.get_counterfactuals(left), model.get_counterfactuals(left))
    with pytest.warns(UserWarning, match='Model gene coverage in the query is 1 of 3'):
        partial = restored.get_latent_representation(panel(['b'], ['z']))
    padded = panel(['b', 'a', 'c'], ['z'])
    padded.X[:, 1:] = 0
    np.testing.assert_array_equal(partial, restored.get_latent_representation(padded))
    with pytest.raises(ValueError, match='missing genes'):
        restored.get_counterfactuals(panel(['b'], ['z']))
    with pytest.raises(ValueError, match='gene_availability'):
        restored.get_counterfactuals(panel(['a', 'b'], ['other']), covariates={'platform': 'a'})

@pytest.mark.parametrize('mode', ['CPU', 'SparseCPU'])
def test_latent_query_uses_counts_across_panels(mode):
    left = panel(['g1', 'g2', 'g3'], ['z'] * 16)
    right = panel(['g2', 'g3', 'g4'], ['a'] * 16)
    for source in (left, right):
        source.obs['group'] = 'first'
        source.obs['dose'] = 1.
    model = PIANO([left, right], memory_mode=mode, gene_availability='auto', categorical_covariate_keys=['group'],
                  continuous_covariate_keys=['dose'], **OPTIONS)
    query = panel(['g4', 'extra', 'g1'], ['z', 'a', 'z'])
    query.X[:] = [[4, 100, 1], [8, 200, 2], [9, 300, 3]]
    # Neither original panel measured both g1 and g4. The encoder should see both counts.
    padded = panel(['g1', 'g2', 'g3', 'g4'], ['a', 'z'])
    del padded.obs['platform']
    padded.X[:] = [[3, 0, 0, 9], [1, 0, 0, 4]]
    expected = model.get_latent_representation(padded, batch_size=1)
    for labels in (['z', 'a', 'a'], ['new'] * 3, [None] * 3, None):
        if labels is None:
            query.obs = query.obs.iloc[:, :0].copy()
        else:
            query.obs['platform'] = labels
            query.obs['group'] = 'unseen'
            query.obs['dose'] = np.nan
        with pytest.warns(UserWarning, match='Model gene coverage in the query is 2 of 4') as messages:
            latent = model.get_latent_representation(query, indices=[2, 0], batch_size=1)
        assert len(messages) == 1
        np.testing.assert_array_equal(latent, expected)

def test_only_training_data_and_counterfactuals_use_panel_masks():
    data = panel(['a', 'b', 'c'], ['x', 'y'] * 16)
    mapping = {'x': ['a', 'b'], 'y': ['b', 'c']}
    model = PIANO(data, gene_availability=mapping, memory_mode='CPU', **OPTIONS)
    model.train(**TRAIN)
    # Stored data have nonzero placeholders. Explicit queries must supply zeros for such entries.
    query = data.copy()
    query.X[::2, 2] = 0
    query.X[1::2, 0] = 0
    np.testing.assert_array_equal(model.get_latent_representation(), model.get_latent_representation(query))
    assert not np.array_equal(model.get_latent_representation(), model.get_latent_representation(data))
    np.testing.assert_array_equal(model.get_counterfactuals(query), model.get_counterfactuals(data))
    with pytest.raises(ValueError, match='Unknown'):
        model.get_counterfactuals(query, covariates={'platform': 'Unknown'})

def test_equal_panels_match_the_ordinary_model():
    data = panel(['a', 'b'], ['x', 'y'] * 16)
    ordinary = PIANO(data, **OPTIONS)
    automatic = PIANO(data, gene_availability='auto', **OPTIONS)
    for model in (ordinary, automatic):
        model.train(**TRAIN)
    np.testing.assert_array_equal(ordinary.get_latent_representation(), automatic.get_latent_representation())

@pytest.mark.parametrize('kwargs', [{'parameterization': 'ksi-psi'}, {'distribution': 'zinb'}, {'batch_key': None}])
def test_panel_mode_rejects_unsupported_settings(kwargs):
    with pytest.raises(ValueError, match='gene_availability'):
        PIANO(sources(), gene_availability='auto', **(OPTIONS | kwargs))

def test_weight_load_rejects_changed_panel_without_mutation(tmp_path):
    data = panel(['a', 'b', 'c'], ['x', 'y'] * 16)
    first = PIANO(data, gene_availability={'x': ['a', 'b'], 'y': ['b', 'c']}, **OPTIONS)
    second = PIANO(data, gene_availability={'x': ['a', 'c'], 'y': ['b', 'c']}, **OPTIONS)
    # Use a temporary weights-only checkpoint with matching shapes and different masks.
    torch.save(first.module.state_dict(), tmp_path / 'weights.pt')
    before = {key: value.clone() for key, value in second.module.state_dict().items()}
    with pytest.raises(ValueError, match='gene_availability'):
        second.load_weights(tmp_path / 'weights.pt', accelerator='cpu')
    assert all(torch.equal(before[key], value) for key, value in second.module.state_dict().items())

@pytest.mark.parametrize('automatic', [True, False])
def test_cli_panel_inputs(training_settings, tmp_path, automatic):
    # Write the small inputs and explicit panel mapping only in the temporary directory.
    left, right = sources()
    files = [str(tmp_path / name) for name in ('left.h5ad', 'right.h5ad')]
    left.write_h5ad(files[0])
    right.write_h5ad(files[1])
    mapping = tmp_path / 'panels.json'
    mapping.write_text(json.dumps({'z': ['b', 'a'], 'a': ['c', 'b']}))
    args = cli_args(tmp_path, files[0], '--gene_availability', 'auto' if automatic else str(mapping),
                    '--batch_size', '8', '--memory_mode', 'CPU', batch_key='platform')
    # A validation-only batch must not be added to either the inferred or the explicit mapping.
    query = left[:, ['a']].copy()
    query.obs['platform'] = 'unseen'
    query.write_h5ad(tmp_path / 'query.h5ad')
    args[args.index('--adata_valid') + 1] = str(tmp_path / 'query.h5ad')
    # Place both training files after the training flag.
    args.insert(2, files[1])
    settings = training_settings('piano', args)
    assert set(settings['gene_availability']) == {'z', 'a'}

def test_saved_mapping_must_match_encoded_columns():
    from piano.core.model_state import ModelState
    model = PIANO(sources(), gene_availability='auto', **OPTIONS)
    saved = model._model_state.as_saved_state()
    saved['config']['model']['gene_availability']['a'] = ('a', 'c')
    with pytest.raises(ValueError, match='gene_availability'):
        ModelState.from_saved_state(saved)
