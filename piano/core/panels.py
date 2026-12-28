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

from piano.utils.covariates import UNLABELED

def _panel_labels(obs, key):
    """Use the same category names as the covariate encoder, without its unlabeled category."""
    if key is None or key not in obs:
        raise ValueError(f"gene_availability requires batch_key to name a column in obs, got {key!r}")
    values = obs[key]
    labels = {str(value) for value in values.dropna().unique()}
    if values.isna().any() or UNLABELED in labels:
        raise ValueError(f"gene_availability requires a known label for every cell in {key!r}, including queries")
    return labels

def _measured_genes(label, genes):
    """Copy a panel so later caller edits cannot change the training or query masks."""
    if not isinstance(genes, (tuple, list)) or not genes or not all(isinstance(gene, str) for gene in genes):
        raise ValueError(f"gene_availability[{label!r}] must list at least one measured gene by name")
    if len(set(genes)) != len(genes):
        raise ValueError(f"gene_availability[{label!r}] contains duplicate genes. List each gene once.")
    return tuple(map(str, genes))

def _panel_genes(source):
    """Check identifiers before alignment so that a numeric index cannot silently lose columns."""
    names = source.var_names
    if not len(names) or not names.is_unique or not all(isinstance(name, str) for name in names):
        raise ValueError("gene_availability requires a nonempty panel with unique string gene names in each input")
    return tuple(map(str, names))

def _validate_source_genes(label, mapping, genes):
    if label not in mapping:
        raise ValueError(f"gene_availability has no panel for batch {label!r}. Use a known batch label.")
    missing = set(mapping[label]).difference(genes)
    if missing:
        raise ValueError(f"gene_availability for batch {label!r} requires missing genes {sorted(missing)[:5]}. "
                         "Supply all measured genes for this batch.")

def resolve_gene_availability(adatas, batch_key, value):
    """Return the measured genes per training label, inferred per source or given for aligned inputs."""
    automatic = isinstance(value, str) and value.lower() == 'auto'
    if not automatic and not isinstance(value, dict):
        raise ValueError(f"gene_availability must be 'auto' or a mapping of batch names to gene lists, got {value!r}")
    if not automatic and not all(isinstance(label, str) for label in value):
        raise ValueError("gene_availability requires batch names as strings")

    # A batch label identifies one measured panel across all sources. With aligned inputs,
    # the explicit mapping distinguishes measured genes from columns added as padding.
    mapping = {} if automatic else {str(key): _measured_genes(key, genes) for key, genes in value.items()}
    seen = set()
    union = set()
    for source in adatas:
        names = _panel_genes(source)
        genes = set(names)
        union.update(genes)
        for label in _panel_labels(source.obs, batch_key):
            if automatic:
                # Infer the panel from the first source containing this label. Later sources
                # may reorder its columns, but a different gene set would make the label ambiguous.
                if set(mapping.setdefault(label, names)) != genes:
                    raise ValueError(f"gene_availability='auto' found different genes for {label!r}. "
                                     "Use a separate batch label for each panel.")
            # Every source containing this label must supply all genes measured for it.
            # Extra columns are allowed when an explicit panel describes only a subset.
            _validate_source_genes(label, mapping, genes)
            seen.add(label)

    # Exclude unused labels before checking coverage. Otherwise a panel with no training
    # cells could make a gene appear measured even though every observed batch masks it.
    if set(mapping) != seen:
        raise ValueError(f"gene_availability lists unused batches {list(mapping.keys() - seen)[:5]}. Remove them.")
    # Subtract every measured panel from all input columns to find genes with no training data.
    unmeasured = union.difference(*mapping.values())
    if unmeasured:
        raise ValueError(f"gene_availability leaves genes {sorted(unmeasured)[:5]} unmeasured in every batch. "
                         "Remove those genes or correct the mapping.")
    return mapping

def validate_panel_source(adata, config, *, obs):
    """A query needs all measured model genes for its selected batches. Extra query genes are allowed."""
    genes = set(_panel_genes(adata))
    for label in _panel_labels(obs, config.categorical_covariate_keys[0]):
        _validate_source_genes(label, config.model.gene_availability, genes)

def panel_encoding(adatas, mapping, codes):
    """Return first-seen gene order and one Boolean row per one-hot column, excluding unlabeled cells."""
    genes = tuple(dict.fromkeys(gene for source in adatas for gene in _panel_genes(source)))
    rows = []
    for label in sorted(mapping, key=codes.__getitem__):
        measured = set(mapping[label])
        rows.append(tuple(gene in measured for gene in genes))
    return genes, tuple(rows)
