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

# Tests of the README's "Moving from scvi-tools and scanpy" section: its code examples run, and the defaults it states
# are the code's. Without the section, each README test fails naming the markers below.
#
# Conventions the section follows:
# - The section lies between the HTML comments MIGRATION_START and MIGRATION_END (invisible on GitHub, and independent
#   of the heading's wording).
# - Its swap examples are three ```python blocks, in this order, each identified by its first line: '# scvi-tools',
#   '# piano.model.PIANO' and '# piano.model.SCVI' (optionally followed by ': ' and a remark). Other python blocks in
#   the section are allowed and are not run, but must parse.
# - The scvi-tools and piano.model.SCVI examples are the worked example verbatim (SCVI_TOOLS_EXAMPLE, SCVI_EXAMPLE
#   below); whitespace, line breaks and full-line comments may differ.
# - Each example names its model `model` and stores the latent representation in adata.obsm; it may leave out the
#   imports (the tests provide `scvi`, `piano` and `adata`).
# - Each default the section states, in its prose (outside fenced code), is written as its name, then its value within a
#   few words in the same sentence (e.g. "patience 45", `early_stopping_patience=45`, "rises to 1.0 over 400 epochs"),
#   and the network as "3 x 256" (x or ×).
#
# The examples run as written except for the data and the sizes: an `adata` of tiny counts is provided, and the values
# (never the names) of the size keywords are shrunk; the PIANO calls also get a CPU accelerator and no compilation. So
# an example with a wrong keyword or method name fails.

import ast
import inspect
import os
import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano
from piano.core.config import PIANO_DEFAULTS, SCVI_DEFAULTS

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(REPO_ROOT, 'README.md')
CHANGELOG = os.path.join(REPO_ROOT, 'CHANGELOG.md')
MIGRATION_START = '<!-- scvi-tools-migration:start -->'
MIGRATION_END = '<!-- scvi-tools-migration:end -->'
# First lines of the three swap examples, in the order the section shows them
EXAMPLE_LABELS = ('# scvi-tools', '# piano.model.PIANO', '# piano.model.SCVI')

# Above 512 cells (PIANO's default batch size, with drop_last), in case the PIANO example keeps that default
N_CELLS = 640
N_GENES = 30
# Shrunk values of the examples' size keywords: a small network, two epochs and small batches
TINY_SIZES = {'n_layers': 2, 'n_hidden': 16, 'n_latent': 4, 'max_epochs': 2, 'batch_size': 64}
# Run settings added to the calls (not documented keywords): the CPU, no compilation (slower than these tiny trainings)
# and no progress bar
PIANO_CONSTRUCTOR_SETTINGS = {'compile_model': False}
PIANO_TRAIN_SETTINGS = {'accelerator': 'cpu'}
SCVI_TOOLS_TRAIN_SETTINGS = {'accelerator': 'cpu', 'devices': 1, 'enable_progress_bar': False}

# The worked example, verbatim apart from its label lines: the scvi-tools script, and the same script
# with piano.model.SCVI, setup_anndata's arguments moved into the constructor
SCVI_TOOLS_EXAMPLE = """
scvi.settings.seed = 0
scvi.model.SCVI.setup_anndata(adata, layer='counts', batch_key='batch')
model = scvi.model.SCVI(adata, n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
"""
SCVI_EXAMPLE = """
piano.settings.seed = 0
model = piano.model.SCVI(adata, layer='counts', batch_key='batch',
                         n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
"""
# The example's train() keywords
USER_EXAMPLE_TRAIN = {'max_epochs': 2048, 'batch_size': 128, 'early_stopping': True}

# Environment variables scvi.settings.seed sets (Lightning's seed records, JAX's flags)
SCVI_TOOLS_ENVIRONMENT = ('PL_GLOBAL_SEED', 'PL_SEED_WORKERS', 'XLA_FLAGS')


@pytest.fixture(autouse=True)
def restore_process_settings():
    """
    Undo the process-wide settings scvi.settings.seed, scvi-tools' training and PIANO's exact training change, so later
    tests do not see them.
    """
    cudnn_flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    algorithms, precision = torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision()
    environment = {key: os.environ.get(key) for key in SCVI_TOOLS_ENVIRONMENT}
    yield
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_flags
    torch.use_deterministic_algorithms(algorithms)
    torch.set_float32_matmul_precision(precision)
    for key, value in environment.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(autouse=True)
def restore_piano_seed():
    """Put piano.settings.seed back after each test, since the examples set it."""
    # Read without failing, so that without piano.settings the tests themselves fail on it, not this fixture
    settings = getattr(piano, 'settings', None)
    seed = getattr(settings, 'seed', None)
    yield
    if settings is not None:
        settings.seed = seed


# ---------------------------------------------------------------------------
# Helpers: the README section and its examples
# ---------------------------------------------------------------------------
def read_text(path):
    with open(path, encoding='utf-8') as handle:
        return handle.read()


def migration_section():
    """The README text between the migration markers; fails (not skips) when the section is missing."""
    readme = read_text(README)
    if MIGRATION_START not in readme or MIGRATION_END not in readme:
        pytest.fail(f'README.md has no scvi-tools migration section between {MIGRATION_START} and {MIGRATION_END}')
    return readme.split(MIGRATION_START, 1)[1].split(MIGRATION_END, 1)[0]


def flat_prose():
    """
    The section's prose: without its fenced code (so the examples' keywords do not count as stated defaults), and with
    its whitespace collapsed to single spaces, so stated values may wrap across lines.
    """
    prose = re.sub(r'```.*?```', ' ', migration_section(), flags=re.DOTALL)
    return ' '.join(prose.split())


def code_lines(code):
    """The code's lines without full-line comments, each with its whitespace collapsed, joined by single spaces."""
    lines = [line for line in code.split('\n') if not line.strip().startswith('#')]
    return ' '.join(' '.join(lines).split())


def python_blocks(text):
    """The contents of the ```python fenced blocks in text, in order."""
    return re.findall(r'```python\n(.*?)```', text, flags=re.DOTALL)


def block_label(block):
    """The example label a block's first line starts with ('# scvi-tools: ...' -> '# scvi-tools'), or ''."""
    first_line = block.lstrip('\n').split('\n', 1)[0].strip()
    for label in EXAMPLE_LABELS:
        if first_line == label or first_line.startswith(label + ':'):
            return label
    return ''


def labeled_blocks():
    """The labeled examples of the section, as (label, code) pairs in README order."""
    blocks = [(block_label(block), block) for block in python_blocks(migration_section())]
    return [(label, block) for label, block in blocks if label]


def example(label):
    """The code of the section's one example with this label."""
    matches = [block for block_label_, block in labeled_blocks() if block_label_ == label]
    assert len(matches) == 1, f'the migration section needs exactly one ```python block starting with {label!r}'
    return matches[0]


def keyword_value(node):
    """A keyword's value as a Python value when it is a literal, else as its source text."""
    try:
        return ast.literal_eval(node)
    except ValueError:
        return ast.unparse(node)


def keywords_of(code, name):
    """
    Keyword arguments of the call to name (e.g. 'model.train') in code, leaving out **kwargs; fails naming the call when
    the example has none.
    """
    calls = [node for node in ast.walk(ast.parse(code))
             if isinstance(node, ast.Call) and ast.unparse(node.func) == name]
    assert calls, f'the example has no call to {name}'
    return {keyword.arg: keyword_value(keyword.value) for keyword in calls[0].keywords if keyword.arg is not None}


def model_class(name):
    """piano.model.<name>, imported here so that the tests not about the classes still run where it does not exist."""
    import piano.model
    return getattr(piano.model, name)


def signature_default(function, name):
    """The default of a parameter of function (or of a class's constructor)."""
    return inspect.signature(function).parameters[name].default


def class_default(model_class, name):
    """
    The class's default of latent_size or distribution, whose arguments (and aliases) default to None in the signature.

    Private: the class applies it after resolving the aliases.
    """
    return model_class._setting_defaults[name]


def piano_train_default_epochs():
    """
    The number of epochs piano.model.PIANO.train() trains by default: its max_epochs default, where None stands for
    PIANO mode's max_epochs (that None trains that many epochs is checked by the PIANO class tests).
    """
    default = signature_default(model_class('PIANO').train, 'max_epochs')
    return PIANO_DEFAULTS['max_epochs'] if default is None else default


# ---------------------------------------------------------------------------
# Helpers: running an example on tiny data
# ---------------------------------------------------------------------------
class ShrinkExample(ast.NodeTransformer):
    """
    Replaces the values of the size keywords with tiny ones, and sets run settings on given calls (by called name,
    or by method name for names starting with '.'), leaving every other keyword and call as written.
    """

    def __init__(self, sizes, settings_by_call):
        self.sizes = sizes
        self.settings_by_call = settings_by_call
        self.applied = set()  # The names in settings_by_call whose calls got their settings

    def visit_Call(self, node):
        self.generic_visit(node)
        for keyword in node.keywords:
            if keyword.arg in self.sizes:
                keyword.value = ast.Constant(self.sizes[keyword.arg])
        for name, settings in self.settings_by_call.items():
            if self.calls(node, name):
                set_keywords(node, settings)
                self.applied.add(name)
        return node

    @staticmethod
    def calls(node, name):
        """Whether node calls name (a dotted name, or '.method' for any object's method)."""
        called = ast.unparse(node.func)
        return called.endswith(name) if name.startswith('.') else called == name


def set_keywords(node, settings):
    """Set (or replace) keyword arguments of a call node."""
    node.keywords = [keyword for keyword in node.keywords if keyword.arg not in settings]
    node.keywords += [ast.keyword(arg=key, value=ast.Constant(value)) for key, value in settings.items()]


def make_adata(seed=0):
    """Poisson counts in layers['counts'], log counts in X (as after normalization) and a 'batch' column."""
    rng = np.random.default_rng(seed)
    counts = csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32))
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))},
                       index=[f'cell_{i}' for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(np.log1p(counts.toarray())), obs=obs, layers={'counts': counts.copy()})
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def run_example(code, settings_by_call, modules):
    """
    Runs an example shrunk to tiny sizes on make_adata(), with the given modules importable by name; returns the
    example's variables (its `adata` and `model` among them).
    """
    shrink = ShrinkExample(TINY_SIZES, settings_by_call)
    tree = shrink.visit(ast.parse(code))
    ast.fix_missing_locations(tree)
    # Without its run settings (e.g. an example calling SCVI after `from piano.model import SCVI`) the test would not
    # run what it claims, so it stops here
    missing = set(settings_by_call) - shrink.applied
    assert not missing, f'the example has no call to {sorted(missing)} to add the run settings to'
    namespace = {'adata': make_adata(), **modules}
    exec(compile(tree, 'README example', 'exec'), namespace)
    return namespace


def run_piano_example(label, exact=None):
    """Runs a PIANO example (CPU, uncompiled), in exact mode when exact is given."""
    import piano.model  # Fails here, clearly, while the model classes do not exist
    constructor = label[len('# '):]  # The label is the constructor's name: '# piano.model.SCVI' -> 'piano.model.SCVI'
    constructor_settings = dict(PIANO_CONSTRUCTOR_SETTINGS)
    if exact is not None:
        constructor_settings['exact'] = exact
    settings = {constructor: constructor_settings, '.train': PIANO_TRAIN_SETTINGS}
    return run_example(example(label), settings, {'piano': piano})


def run_scvi_tools_example():
    """Runs the scvi-tools example on the CPU (skipped without scvi-tools)."""
    scvi = pytest.importorskip('scvi')
    return run_example(example('# scvi-tools'), {'.train': SCVI_TOOLS_TRAIN_SETTINGS}, {'scvi': scvi})


def new_latent(namespace):
    """The one latent representation the example stored in adata.obsm."""
    obsm = namespace['adata'].obsm
    assert len(obsm) == 1, f'the example should store one latent representation in adata.obsm: {list(obsm)}'
    return np.asarray(next(iter(obsm.values())))


def assert_same_history(history, expected):
    """
    The same metrics with the same per-epoch values as scvi-tools' history (compared as float64, since scvi-tools keeps
    Python floats in object columns); its kl_weight entry (logged every few training steps) is left out. The history's
    type is the model classes' tests' concern.
    """
    expected = {key: frame for key, frame in expected.items() if key != 'kl_weight'}
    assert set(history) - {'kl_weight'} == set(expected)
    for key, frame in expected.items():
        values = np.asarray(history[key], dtype=np.float64).ravel()
        assert np.array_equal(values, frame.to_numpy(dtype=np.float64).ravel()), key


# ---------------------------------------------------------------------------
# The section and its examples exist, in the documented layout
# ---------------------------------------------------------------------------
def test_examples_are_in_the_documented_order():
    # (1) scvi-tools, (2) the piano.model.PIANO swap-in, (3) the piano.model.SCVI swap-in, one block each
    assert [label for label, _ in labeled_blocks()] == list(EXAMPLE_LABELS)


@pytest.mark.parametrize('label, verbatim',
                         [('# scvi-tools', SCVI_TOOLS_EXAMPLE), ('# piano.model.SCVI', SCVI_EXAMPLE)],
                         ids=['scvi-tools', 'SCVI'])
def test_example_is_the_users_example_verbatim(label, verbatim):
    # Line for line (seed line, setup, network, train() and the obsm line), so the swap reads as written
    assert code_lines(example(label)) == code_lines(verbatim)


def test_unlabeled_python_blocks_parse():
    # The section's other python blocks are not run, but a copied snippet with a syntax error is caught
    for block in python_blocks(migration_section()):
        ast.parse(block)


def test_piano_example_drops_only_what_piano_does_not_take():
    # The PIANO swap-in is the SCVI one with the arguments piano.model.PIANO does not have left out: every keyword it
    # keeps has the SCVI example's value, and every one it drops is not a PIANO parameter
    scvi_keywords = keywords_of(example('# piano.model.SCVI'), 'piano.model.SCVI')
    piano_keywords = keywords_of(example('# piano.model.PIANO'), 'piano.model.PIANO')
    assert piano_keywords == {key: scvi_keywords[key] for key in piano_keywords if key in scvi_keywords}
    assert set(piano_keywords) <= set(scvi_keywords)
    piano_parameters = inspect.signature(model_class('PIANO')).parameters
    assert not [key for key in set(scvi_keywords) - set(piano_keywords) if key in piano_parameters]


def test_piano_example_trains_with_the_same_call():
    # The PIANO swap-in changes the class only: the same train() call as the SCVI example (PIANO's early stopping
    # differs, which the section explains)
    assert keywords_of(example('# piano.model.PIANO'), 'model.train') == USER_EXAMPLE_TRAIN


# ---------------------------------------------------------------------------
# The examples run (shrunk), and exact mode gives scvi-tools' results
# ---------------------------------------------------------------------------
def test_scvi_tools_example_runs(tmp_path, monkeypatch):
    # The example is checked against scvi-tools itself, so its scvi-tools side is correct too; scvi-tools may write logs
    # to the working directory, so it runs in tmp_path
    example('# scvi-tools')  # A missing section fails before the skip below
    monkeypatch.chdir(tmp_path)
    latent = new_latent(run_scvi_tools_example())
    assert latent.shape == (N_CELLS, TINY_SIZES['n_latent']) and np.isfinite(latent).all()


@pytest.mark.parametrize('label', ['# piano.model.SCVI', '# piano.model.PIANO'])
def test_piano_example_runs_end_to_end(label, tmp_path, monkeypatch):
    # In the default (fast) mode for SCVI; PIANO has one mode
    monkeypatch.chdir(tmp_path)
    namespace = run_piano_example(label)
    latent = new_latent(namespace)
    assert latent.shape[0] == N_CELLS and np.isfinite(latent).all()
    assert namespace['model'].is_trained


def test_scvi_example_in_exact_mode_equals_scvi_tools_example(tmp_path, monkeypatch):
    # The section's claim (4): exact=True is bit-identical to scvi-tools 1.4.2 (same torch, device, threads and
    # settings, as here): the same latent representation and per-epoch history from the two examples
    example('# piano.model.SCVI')  # A missing section fails before the skip in run_scvi_tools_example
    monkeypatch.chdir(tmp_path)
    reference = run_scvi_tools_example()
    swapped = run_piano_example('# piano.model.SCVI', exact=True)
    assert np.array_equal(new_latent(swapped), new_latent(reference))
    assert_same_history(swapped['model'].history, reference['model'].history)


# ---------------------------------------------------------------------------
# Defaults the section states: the code has them (independent of the README) ...
# ---------------------------------------------------------------------------
# (documented default, its value in the code, the documented value)
CODE_DEFAULTS = [
    # Every default network is 3 x 256 with 32 latent dimensions
    ('SCVI n_layers', lambda: signature_default(model_class('SCVI'), 'n_layers'), 3),
    ('SCVI n_hidden', lambda: signature_default(model_class('SCVI'), 'n_hidden'), 256),
    ('SCVI n_latent', lambda: class_default(model_class('SCVI'), 'latent_size'), 32),
    ('PIANO n_layers', lambda: signature_default(model_class('PIANO'), 'n_layers'), 3),
    ('PIANO n_hidden', lambda: signature_default(model_class('PIANO'), 'n_hidden'), 256),
    ('PIANO n_latent', lambda: class_default(model_class('PIANO'), 'latent_size'), 32),
    ('scVI mode n_layers', lambda: SCVI_DEFAULTS['n_layers'], 3),
    ('scVI mode n_hidden', lambda: SCVI_DEFAULTS['n_hidden'], 256),
    ('scVI mode latent_size', lambda: SCVI_DEFAULTS['latent_size'], 32),
    ('PIANO mode n_layers', lambda: PIANO_DEFAULTS['n_layers'], 3),
    ('PIANO mode n_hidden', lambda: PIANO_DEFAULTS['n_hidden'], 256),
    ('PIANO mode latent_size', lambda: PIANO_DEFAULTS['latent_size'], 32),
    # scvi-tools' defaults otherwise: ZINB, batches of 128, early stopping after 45 epochs without a validation
    # ELBO gain above 0; and the default fast mode
    ('SCVI gene_likelihood', lambda: class_default(model_class('SCVI'), 'distribution'), 'zinb'),
    ('SCVI exact', lambda: signature_default(model_class('SCVI'), 'exact'), False),
    ('SCVI train batch_size', lambda: signature_default(model_class('SCVI').train, 'batch_size'), 128),
    ('SCVI train train_size', lambda: signature_default(model_class('SCVI').train, 'train_size'), None),
    ('scVI mode patience', lambda: SCVI_DEFAULTS['patience'], 45),
    ('scVI mode min_delta', lambda: SCVI_DEFAULTS['min_delta'], 0.0),
    # PIANO's train() keeps PIANO's batch size and number of epochs
    ('PIANO train batch_size', lambda: signature_default(model_class('PIANO').train, 'batch_size'), 512),
    ('PIANO train max_epochs', piano_train_default_epochs, 50),
    ('PIANO mode batch_size', lambda: PIANO_DEFAULTS['batch_size'], 512),
    ('PIANO mode max_epochs', lambda: PIANO_DEFAULTS['max_epochs'], 50),
    # PIANO mode's KL weight rises to 1.0 over 400 epochs, as scVI's; the adversary keeps its 200-epoch ramp
    ('PIANO mode max_kld_weight', lambda: PIANO_DEFAULTS['max_kld_weight'], 1.0),
    ('PIANO mode n_annealing_epochs', lambda: PIANO_DEFAULTS['n_annealing_epochs'], 400),
    ('PIANO mode n_adv_annealing_epochs', lambda: PIANO_DEFAULTS['n_adv_annealing_epochs'], 200),
]


@pytest.mark.parametrize('name, code_value, documented', CODE_DEFAULTS, ids=[entry[0] for entry in CODE_DEFAULTS])
def test_code_has_the_documented_default(name, code_value, documented):
    assert code_value() == documented, name


# ---------------------------------------------------------------------------
# ... and the section states them
# ---------------------------------------------------------------------------
# (what the section states, a pattern matched case-insensitively on its prose with the whitespace collapsed); a value
# follows its name within a few words of the same sentence (a full stop followed by a space ends it, a decimal point
# does not), so "patience 45", `early_stopping_patience=45` and "rises to 1.0 over 400 epochs" all match
NEAR = r'(?:(?!\.\s)[^;\n]){0,40}?'
# A number ends where no digit or decimal part follows, so "1" does not match "1.4.2" and "0" does not match "0.001"
END = r'(?!\.?\d)'
# "KL" as a word or a keyword part ("KL weight", `max_kl_weight`), not inside a word ("ackle")
KL = r'(?<![a-z])kl(?![a-z])'
STATED_DEFAULTS = [
    ('default network 3 x 256', r'\b3\s*[x×]\s*256\b'),
    ('32 latent dimensions', rf'\b32{END}{NEAR}latent|latent{NEAR}\b32{END}'),
    ('4 x 512 for large data', r'\b4\s*[x×]\s*512\b'),
    ('exact=True bit-identical to scvi-tools 1.4.2',
     r'exact=True.*bit-identical.*1\.4\.2|exact=True.*1\.4\.2.*bit-identical'),
    ('default exact=False', r'exact=False'),
    ('early stopping patience 45', rf'patience{NEAR}\b45{END}'),
    ('early stopping min_delta 0', rf'min_delta{NEAR}\b0(\.0)?{END}'),
    ('early stopping on the validation ELBO', r'validation ELBO'),
    # scvi-tools' default split, and its fractions
    ('train_size None by default', r'train_size=None'),
    ('train_size a number in (0, 1]', r'train_size[^;\n]{0,80}?\(0, 1\]'),
    ('KL weight 1.0', rf'{KL}{NEAR}\b1(\.0)?{END}'),
    ('KL warm-up over 400 epochs', rf'{KL}{NEAR}\b400{END}'),
    ('adversary warm-up over 200 epochs', rf'n_adv_annealing_epochs{NEAR}\b200{END}'),
    ('PIANO batch_size 512', rf'batch_size{NEAR}\b512{END}'),
    ('PIANO max_epochs 50', rf'max_epochs{NEAR}\b50{END}'),
    # The Composer's removed gene arguments move to piano.highly_variable_genes
    ('gene selection with piano.highly_variable_genes', r'piano\.highly_variable_genes'),
]


@pytest.mark.parametrize('stated, pattern', STATED_DEFAULTS, ids=[entry[0] for entry in STATED_DEFAULTS])
def test_section_states_the_default(stated, pattern):
    assert re.search(pattern, flat_prose(), flags=re.IGNORECASE), f'the migration section should state: {stated}'


# ---------------------------------------------------------------------------
# piano is public: no issue-tracker keys in its documentation
# ---------------------------------------------------------------------------
# Issue-tracker keys: capital letters (and digits) then a dash and a number
ISSUE_KEY = r'\b[A-Z][A-Z0-9]*-\d+\b'


@pytest.mark.parametrize('path', [README, CHANGELOG], ids=['README', 'CHANGELOG'])
def test_docs_have_no_issue_tracker_keys(path):
    assert not [match.group(0) for match in re.finditer(ISSUE_KEY, read_text(path))]
