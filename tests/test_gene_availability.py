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

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from piano.core.training_data import Encodings, encode_covariates
from piano.utils.covariates import encode_categorical_covariates

def panel(genes, labels):
    obs = pd.DataFrame({'platform': labels}, index=[str(i) for i in range(len(labels))])
    return ad.AnnData(np.ones((len(obs), len(genes)), dtype=np.float32), obs=obs, var=pd.DataFrame(index=genes))

def panel_config(mapping):
    return SimpleNamespace(categorical_covariate_keys=('platform',), model=SimpleNamespace(gene_availability=mapping),
                           data=SimpleNamespace(sparse_continuous_covariate_keys=(), continuous_covariate_keys=()))

def test_union_follows_inputs_and_rows_follow_encoded_labels():
    from piano.core.panels import resolve_gene_availability
    sources = [panel(['b', 'a'], ['z']), panel(['c', 'b'], ['a'])]
    mapping = resolve_gene_availability(sources, 'platform', 'AUTO')
    encoded = encode_covariates(sources, panel_config(mapping), encode_categorical_covariates)
    assert encoded.var_names == ('b', 'a', 'c')
    assert encoded.gene_availability == ((True, False, True), (True, True, False))
    assert Encodings.from_dict(encoded.as_dict()) == encoded

def test_explicit_table_and_partial_query():
    from piano.core.panels import resolve_gene_availability, validate_panel_source
    source = panel(['a', 'b', 'c'], ['x', 'y'])
    mapping = {'x': ['a', 'b'], 'y': ['b', 'c']}
    resolved = resolve_gene_availability([source], 'platform', mapping)
    mapping['x'].clear()
    assert resolved['x'] == ('a', 'b')
    query = panel(['b', 'a'], ['x'])
    validate_panel_source(query, panel_config(resolved), obs=query.obs)
    for label, reason in [('y', 'missing genes'), ('other', 'no panel'), (None, 'known label'),
                          ('Unknown', 'known label')]:
        query.obs['platform'] = label
        with pytest.raises(ValueError, match=reason):
            validate_panel_source(query, panel_config(resolved), obs=query.obs)

@pytest.mark.parametrize('value, reason', [
    (True, "must be 'auto' or a mapping"),
    ('wrong', "must be 'auto' or a mapping"),
    ({}, "no panel for batch 'x'"),
    ({1: ['a', 'b']}, 'batch names as strings'),
    ({'x': []}, 'at least one measured gene'),
    ({'x': 'ab'}, 'at least one measured gene'),
    ({'x': ['a', 2]}, 'by name'),
    ({'x': ['a', 'a']}, 'duplicate genes'),
    ({'x': ['a', 'b', 'c']}, 'missing genes'),
    ({'x': ['a']}, 'unmeasured in every batch'),
    ({'x': ['a', 'b'], 'z': ['a']}, 'unused batches'),
    # An unused panel cannot supply the only measurement of b.
    ({'x': ['a'], 'z': ['b']}, 'unused batches'),
])
def test_invalid_gene_availability(value, reason):
    from piano.core.panels import resolve_gene_availability
    with pytest.raises(ValueError, match=reason):
        resolve_gene_availability([panel(['a', 'b'], ['x'])], 'platform', value)

@pytest.mark.parametrize('key', [None, 'absent'])
def test_missing_batch_column(key):
    from piano.core.panels import resolve_gene_availability
    with pytest.raises(ValueError, match='batch_key'):
        resolve_gene_availability([panel(['a'], ['x'])], key, 'auto')

@pytest.mark.parametrize('label', [None, 'Unknown'])
def test_training_requires_known_labels(label):
    from piano.core.panels import resolve_gene_availability
    with pytest.raises(ValueError, match='known label'):
        resolve_gene_availability([panel(['a'], ['x', label])], 'platform', 'auto')

def test_empty_source_panel():
    from piano.core.panels import resolve_gene_availability
    with pytest.raises(ValueError, match='nonempty panel'):
        resolve_gene_availability([panel([], ['x'])], 'platform', 'auto')

def test_numeric_batch_matches_string_key():
    from piano.core.panels import resolve_gene_availability
    mapping = resolve_gene_availability([panel(['a'], [1])], 'platform', {'1': ('a',)})
    assert mapping == {'1': ('a',)}

def test_automatic_panel_preserves_first_order_for_each_label():
    from piano.core.panels import resolve_gene_availability
    sources = [panel(['b', 'a'], ['x', 'y']), panel(['a', 'b'], ['x'])]
    assert resolve_gene_availability(sources, 'platform', 'auto') == {'x': ('b', 'a'), 'y': ('b', 'a')}

@pytest.mark.parametrize('genes', [['a'], ['a', 'b', 'c'], ['a', 'c']])
def test_automatic_panel_requires_consistent_measurements(genes):
    from piano.core.panels import resolve_gene_availability
    sources = [panel(['a', 'b'], ['x']), panel(genes, ['x'])]
    with pytest.raises(ValueError, match="different genes for 'x'"):
        resolve_gene_availability(sources, 'platform', 'auto')

def test_explicit_panel_requires_measured_genes_in_each_source():
    from piano.core.panels import resolve_gene_availability
    sources = [panel(['a', 'b'], ['x']), panel(['a'], ['x'])]
    with pytest.raises(ValueError, match="batch 'x' requires missing genes"):
        resolve_gene_availability(sources, 'platform', {'x': ['a', 'b']})

def test_legacy_encoding_has_no_panels():
    old = dict(var_names=['a'], categorical={}, decoding={}, sparse={}, continuous=[])
    assert Encodings.from_dict(old).gene_availability is None

@pytest.mark.parametrize('names', [[1, 2], [7, 'b'], ['a', 'a']])
def test_panel_sources_and_queries_require_unique_string_names(names):
    from piano.core.panels import resolve_gene_availability, validate_panel_source
    data = panel(['a', 'b'], ['x'])
    data.var.index = pd.Index(names)
    with pytest.raises(ValueError, match='unique string'):
        resolve_gene_availability([data], 'platform', 'auto')
    with pytest.raises(ValueError, match='unique string'):
        validate_panel_source(data, panel_config({'x': ('a',)}), obs=data.obs)

def test_panel_numpy_strings_are_saved_as_builtin_strings():
    from piano.core.panels import resolve_gene_availability
    data = panel(['a'], ['x'])
    mapping = resolve_gene_availability([data], 'platform', {np.str_('x'): [np.str_('a')]})
    assert type(next(iter(mapping))) is str and type(mapping['x'][0]) is str
