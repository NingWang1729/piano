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

# Tests of the command line (python -m piano) training through the model classes, piano.model.PIANO for --mode piano
# and piano.model.SCVI for --mode scvi. Only the route changes: a script run trains the same model as the class built
# with the same settings (each flag goes to the class's keyword of the same name), and writes the same outputs as
# before, plus the model folder {outdir}/model (model.save), and no pianist.pkl.
#
# API assumed, as in the model classes' own tests: constructor keywords layer, batch_key, categorical_covariate_keys,
# continuous_covariate_keys, n_hidden, n_layers, latent_size, distribution, memory_mode, num_workers, compile_model,
# matmul_precision, deterministic, random_seed; SCVI also exact and dispersion; PIANO also adversarial,
# parameterization, stratify_column and samples_per_class. adata may be a list of AnnDatas. train(max_epochs,
# batch_size, accelerator, early_stopping, patience, min_delta, plan_kwargs={lr, weight_decay, max_kld_weight,
# n_annealing_epochs}, and for PIANO min_adv_weight, max_adv_weight and n_adv_annealing_epochs (see
# adversary_warmup)}). The class runs here mostly pass scvi-tools' names, which the classes take as aliases with the
# same inputs: n_latent, gene_likelihood, early_stopping_patience, early_stopping_min_delta, and plan_kwargs'
# max_kl_weight and n_epochs_kl_warmup.
# get_latent_representation(adata=None), PIANO's get_counterfactuals(adata=None, covariates='marginal'), and
# Class.load(dir_path, adata=None, accelerator='auto') (a ValueError naming the class for the other
# class's folder).
#
# Each script run is shared by the tests that read it (one run per configuration and module), and all runs train small
# models for a few epochs on the CPU, uncompiled, on one CPU thread (the CLI through script_env, the class runs in
# this process through one_cpu_thread): same-seed CPU training on one thread is bit-identical, so the latents are
# compared with a tight tolerance (with several threads, the order of summations, and so the last bits, can differ
# between processes, which training amplifies). Tests marked as coverage pass before the change too; the others fail
# before it on --batch_key in PIANO mode (latents, settings, counterfactual), on the scVI-mode flag checks and the
# memory-mode warning, or on the missing model folder. The training output tests at the end fail before the per-epoch
# lines and --show_minibatch_progress existed.

import json
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field, replace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from piano.core.config import EXACT_SCVI_DEFAULTS, PIANO_DEFAULTS, SCVI_DEFAULTS
from test_cli_scvi_mode import CLI_ENTRY_POINTS, REPO_ROOT, RUN_ENTRY_POINTS, cli_args, run_cli, training_settings
from test_cli_scvi_mode import write_adata as write_small_adata
from test_cli_scvi_mode import without_rapids_env

# Above 512, PIANO's default batch size, which the PIANO class may check at construction (with drop_last, fewer cells
# than one batch raise)
N_CELLS = 640
N_GENES = 30
# The data files: one file of N_CELLS cells for most runs; two training files and a separate validation file for the
# run on several files. Name: (number of cells, seed)
DATA_FILES = {'adata': (N_CELLS, 0), 'train_1': (320, 1), 'train_2': (320, 2), 'valid': (200, 3)}
# Latents of the same model from the script and from the class: equal up to float32 rounding
RTOL, ATOL = 1e-5, 1e-6
# Every run: all genes (so the script and the class train on the same genes), the integrated AnnData saved (it holds
# the latents), uncompiled (no C++ compiler needed on the CPU), and fewer PCs than genes for the PCA plots
COMMON_FLAGS = ['--n_top_genes', '-1', '--save_adata', '--compile_model', 'False', '--n_pcs_pca', '10']
SMALL_NETWORK_FLAGS = ['--n_hidden', '16', '--n_layers', '1', '--latent_size', '4']
SMALL_NETWORK = {'n_hidden': 16, 'n_layers': 1, 'n_latent': 4}
# Every class run, as the command line passes them: uncompiled, deterministic=False (its default)
COMMON_MODEL = {'compile_model': False, 'deterministic': False}
# The files every script run writes under its run folder (outdir/piano/piano_v<version>), in both modes
COMMON_OUTPUTS = ['integration_results/adata_integrated.h5ad', 'checkpoints/model_last.pt',
                  'checkpoints/model_checkpoint.pt', 'checkpoints/var_names.csv']
# The class's warning when batch_key is also among the categorical covariate keys
DUPLICATE_BATCH_KEY_WARNING = 'is also in categorical_covariate_keys: it is used once'
# The default network of every mode and class from 0.3.0 on: 3 hidden layers of 256 units, 32 latent dimensions
DEFAULT_NETWORK = {'n_hidden': 256, 'n_layers': 3, 'latent_size': 32}
# The field name of each scvi-tools alias the CLI passes, as the model's settings view shows it. Written out rather
# than read from the model classes' alias tables, so a wrong entry there fails these tests instead of being mirrored
FIELD_NAMES = {
    'n_latent': 'latent_size', 'gene_likelihood': 'distribution',
    'max_kl_weight': 'max_kld_weight', 'min_kl_weight': 'min_kld_weight', 'n_epochs_kl_warmup': 'n_annealing_epochs',
    'early_stopping_patience': 'patience', 'early_stopping_min_delta': 'min_delta',
}


def adversary_warmup(n_epochs):
    """
    The PIANO class keywords for --n_adv_annealing_epochs, as (constructor keywords, plan_kwargs entries): the
    plan_kwargs key n_adv_annealing_epochs.
    """
    return {}, {'n_adv_annealing_epochs': n_epochs}


# ---------------------------------------------------------------------------
# Configurations: the flags of a script run, the same settings as the model class's keywords (the documented flag
# mapping), which the trained model's settings report, and the outputs beyond the common ones
# ---------------------------------------------------------------------------
@dataclass
class Configuration:
    mode: str
    exact: bool
    flags: list
    model_class: str
    model_kwargs: dict
    train_kwargs: dict
    outputs: list = field(default_factory=list)
    obsm_keys: list = field(default_factory=lambda: ['X__Original__PIANO', 'X__Original__PIANO__UMAP'])
    # Names of DATA_FILES: the training files, and the validation file (the script's latents are of its cells)
    train_files: list = field(default_factory=lambda: ['adata'])
    valid_file: str = 'adata'
    # False: the run leaves out --adata_valid, so it validates on its first training file (valid_file must name it)
    passes_valid_file: bool = True


def plan_kwargs(defaults):
    """Return train()'s plan_kwargs from a dict of a mode's defaults, by the settings object's names."""
    return {'lr': defaults['lr'], 'weight_decay': defaults['weight_decay'], 'max_kl_weight': defaults['max_kld_weight'],
            'n_epochs_kl_warmup': defaults['n_annealing_epochs']}


# The script's adversary weights in PIANO mode when left to their flags' defaults: a constant 0.5
DEFAULT_ADVERSARY_WEIGHTS = {'min_adv_weight': 0.5, 'max_adv_weight': 0.5}


def network_of(defaults):
    """Return the class's network keywords from a dict of a mode's defaults, by the settings object's names."""
    return {'n_hidden': defaults['n_hidden'], 'n_layers': defaults['n_layers'], 'n_latent': defaults['latent_size']}


# PIANO mode, settings left to the script: the common invocation with the batch also listed as a categorical covariate
# (so it is used once, first), and without --adata_valid, so it validates on its training file. The script's default
# memory mode, 'GPU', falls back to 'CPU' without a GPU. The class gets PIANO mode's defaults explicitly, so that a
# script relying on class defaults that differ from them fails here
PIANO_DEFAULTS_RUN = Configuration(
    mode='piano', exact=False,
    flags=['--batch_key', 'batch', '--categorical_covariate_keys', 'batch', '--umap_labels', 'batch', '--max_epochs', '2'],
    model_class='PIANO',
    model_kwargs={'batch_key': 'batch', 'categorical_covariate_keys': ['batch'], 'memory_mode': 'CPU',
                  'num_workers': 'auto', **network_of(PIANO_DEFAULTS),
                  'adversarial': PIANO_DEFAULTS['adversarial'], 'gene_likelihood': 'nb', 'parameterization': 'ksi-psi',
                  'matmul_precision': PIANO_DEFAULTS['matmul_precision'], 'random_seed': 0, **COMMON_MODEL},
    train_kwargs={'max_epochs': 2, 'batch_size': PIANO_DEFAULTS['batch_size'], 'early_stopping': False,
                  'plan_kwargs': {**plan_kwargs(PIANO_DEFAULTS), **DEFAULT_ADVERSARY_WEIGHTS}},
    outputs=['figures/X__Original__PIANO__UMAP__batch.png'],
    passes_valid_file=False,
)

# scVI mode, settings left to the script: ZINB, as piano.model.SCVI, and the command line's scVI-mode defaults (one
# dispersion per gene and batch, its batch size and TF32 matmuls), which differ from piano.model.SCVI's, so the script
# passes them
SCVI_DEFAULTS_RUN = Configuration(
    mode='scvi', exact=False,
    flags=['--mode', 'scvi', '--batch_key', 'batch', '--umap_labels', 'batch', '--max_epochs', '2'],
    model_class='SCVI',
    model_kwargs={'batch_key': 'batch', 'memory_mode': 'CPU', 'num_workers': 'auto',
                  **network_of(SCVI_DEFAULTS), 'gene_likelihood': 'zinb',
                  'dispersion': 'gene-batch', 'exact': False, 'matmul_precision': SCVI_DEFAULTS['matmul_precision'],
                  'random_seed': 0, **COMMON_MODEL},
    train_kwargs={'max_epochs': 2, 'batch_size': SCVI_DEFAULTS['batch_size'], 'early_stopping': False,
                  'plan_kwargs': plan_kwargs(SCVI_DEFAULTS)},
    outputs=['figures/X__Original__PIANO__UMAP__batch.png'],
)

# Flags both modes share, each away from its default so that dropping it changes the trained model (see
# test_each_mapped_setting_changes_the_latent). Early stopping with patience 1 and an unreachable min_delta stops
# after the second of the three epochs
SHARED_FLAGS = ['--continuous_covariate_keys', 'depth', '--memory_mode', 'SparseCPU', *SMALL_NETWORK_FLAGS,
                '--distribution', 'zinb', '--max_epochs', '3', '--batch_size', '64', '--weight_decay', '0.01',
                '--max_kld_weight', '2.0', '--n_annealing_epochs', '1', '--early_stopping', 'True', '--patience', '1',
                '--min_delta', '1000000', '--random_seed', '5', '--checkpoint_epochs', '1']
SHARED_MODEL = {'continuous_covariate_keys': ['depth'], 'memory_mode': 'SparseCPU',
                'num_workers': 'auto', **SMALL_NETWORK,
                'gene_likelihood': 'zinb', 'random_seed': 5, **COMMON_MODEL}
SHARED_TRAIN = {'max_epochs': 3, 'batch_size': 64, 'early_stopping': True, 'early_stopping_patience': 1,
                'early_stopping_min_delta': 1e6}
CHECKPOINT_EPOCH_OUTPUTS = ['checkpoints/model_epochs=1.pt', 'checkpoints/model_best.pt']
COUNTERFACTUAL_OBSM_KEYS = ['X__Original__PIANO', 'X__Original__PIANO__UMAP', 'X__Counterfactual__PIANO',
                            'X__Counterfactual__PIANO__UMAP', 'X__Counterfactual__PCA', 'X__Counterfactual__PCA__UMAP']

# The adversary's warm-up differs from the KL warm-up (1 epoch), so a script that swapped or cross-wired the two flags
# trains another model
N_ADV_ANNEALING_EPOCHS = 2
ADVERSARY_WARMUP_MODEL, ADVERSARY_WARMUP_PLAN = adversary_warmup(N_ADV_ANNEALING_EPOCHS)

# PIANO mode with PIANO's options: --batch_key is the first categorical covariate, before --categorical_covariate_keys;
# the adversary ramps from 0 to 5 (over the KL warm-up's epoch); stratified sampling; and the counterfactual plots,
# labeled by cell type only, so the batch column must reach the counterfactual AnnData through --batch_key
PIANO_FLAGS_RUN = Configuration(
    mode='piano', exact=False,
    flags=['--batch_key', 'batch', '--categorical_covariate_keys', 'donor', '--umap_labels', 'cell_type', *SHARED_FLAGS,
           '--parameterization', 'mu-theta', '--min_adv_weight', '0.0', '--max_adv_weight', '5.0', '--lr', '0.001',
           '--stratify_column', 'cell_type', '--samples_per_class', '150', '--decoder_dropout_rate', '0.2',
           '--early_stopping_monitor', 'train_loss', '--plot_counterfactual'],
    model_class='PIANO',
    model_kwargs={'batch_key': 'batch', 'categorical_covariate_keys': ['donor'], **SHARED_MODEL,
                  'parameterization': 'mu-theta', 'adversarial': True,
                  'stratify_column': 'cell_type', 'samples_per_class': 150, 'decoder_dropout_rate': 0.2,
                  'matmul_precision': PIANO_DEFAULTS['matmul_precision']},
    train_kwargs={**SHARED_TRAIN, 'early_stopping_monitor': 'train_loss',
                  'plan_kwargs': {'lr': 1e-3, 'weight_decay': 0.01, 'max_kl_weight': 2.0, 'n_epochs_kl_warmup': 1,
                                  'min_adv_weight': 0.0, 'max_adv_weight': 5.0}},
    outputs=['figures/X__Original__PIANO__UMAP__cell_type.png', 'figures/X__Counterfactual__PIANO__UMAP__cell_type.png',
             'figures/X__Counterfactual__PCA__UMAP__cell_type.png', *CHECKPOINT_EPOCH_OUTPUTS],
    obsm_keys=COUNTERFACTUAL_OBSM_KEYS,
)

# PIANO_FLAGS_RUN with the adversary's own warm-up over two epochs (--n_adv_annealing_epochs)
PIANO_ADVERSARY_WARMUP_RUN = replace(
    PIANO_FLAGS_RUN,
    flags=[*PIANO_FLAGS_RUN.flags, '--n_adv_annealing_epochs', str(N_ADV_ANNEALING_EPOCHS)],
    model_kwargs={**PIANO_FLAGS_RUN.model_kwargs, **ADVERSARY_WARMUP_MODEL},
    train_kwargs={**PIANO_FLAGS_RUN.train_kwargs,
                  'plan_kwargs': {**PIANO_FLAGS_RUN.train_kwargs['plan_kwargs'], **ADVERSARY_WARMUP_PLAN}},
)

# PIANO mode on two training files, with a separate validation file: the class trains on the list of both files, and
# the script's latents and counterfactual are of the validation cells; without the adversary (--adversarial False), so
# the flag must reach the class
PIANO_FILES_RUN = Configuration(
    mode='piano', exact=False,
    flags=['--batch_key', 'batch', '--categorical_covariate_keys', 'donor', '--umap_labels', 'batch', '--memory_mode',
           'CPU', *SMALL_NETWORK_FLAGS, '--max_epochs', '2', '--batch_size', '64', '--random_seed', '3',
           '--adversarial', 'False', '--plot_counterfactual'],
    model_class='PIANO',
    model_kwargs={'batch_key': 'batch', 'categorical_covariate_keys': ['donor'], 'memory_mode': 'CPU',
                  'num_workers': 'auto', **SMALL_NETWORK,
                  'adversarial': False, 'gene_likelihood': 'nb', 'parameterization': 'ksi-psi',
                  'matmul_precision': PIANO_DEFAULTS['matmul_precision'], 'random_seed': 3, **COMMON_MODEL},
    train_kwargs={'max_epochs': 2, 'batch_size': 64, 'early_stopping': False,
                  'plan_kwargs': {**plan_kwargs(PIANO_DEFAULTS), **DEFAULT_ADVERSARY_WEIGHTS}},
    outputs=['figures/X__Original__PIANO__UMAP__batch.png', 'figures/X__Counterfactual__PIANO__UMAP__batch.png',
             'figures/X__Counterfactual__PCA__UMAP__batch.png'],
    obsm_keys=COUNTERFACTUAL_OBSM_KEYS,
    train_files=['train_1', 'train_2'],
    valid_file='valid',
)


def scvi_flags_run(exact):
    """scVI mode with its options, in its fast or exact mode: --batch_key is the scVI batch, donor another covariate."""
    precision = (EXACT_SCVI_DEFAULTS if exact else SCVI_DEFAULTS)['matmul_precision']
    return Configuration(
        mode='scvi', exact=exact,
        flags=['--mode', 'scvi', '--exact', str(exact), '--batch_key', 'batch', '--categorical_covariate_keys', 'donor',
               '--umap_labels', 'batch', *SHARED_FLAGS, '--lr', '0.01'],
        model_class='SCVI',
        model_kwargs={'batch_key': 'batch', 'categorical_covariate_keys': ['donor'], **SHARED_MODEL, 'exact': exact,
                      'dispersion': 'gene-batch', 'matmul_precision': precision},
        train_kwargs={**SHARED_TRAIN, 'plan_kwargs': {'lr': 0.01, 'weight_decay': 0.01, 'max_kl_weight': 2.0,
                                                      'n_epochs_kl_warmup': 1}},
        outputs=['figures/X__Original__PIANO__UMAP__batch.png', *CHECKPOINT_EPOCH_OUTPUTS],
    )


CONFIGURATIONS = {
    'piano_defaults': PIANO_DEFAULTS_RUN,
    'scvi_defaults': SCVI_DEFAULTS_RUN,
    'piano_flags': PIANO_FLAGS_RUN,
    'piano_adversary_warmup': PIANO_ADVERSARY_WARMUP_RUN,
    'piano_files': PIANO_FILES_RUN,
    'scvi_flags': scvi_flags_run(exact=False),
    'exact_scvi_flags': scvi_flags_run(exact=True),
}
# The script runs: every configuration through python -m piano
RUNS = {
    'piano-piano_defaults': ('piano', 'piano_defaults'),
    'piano-scvi_defaults': ('piano', 'scvi_defaults'),
    'piano-piano_flags': ('piano', 'piano_flags'),
    'piano-piano_adversary_warmup': ('piano', 'piano_adversary_warmup'),
    'piano-piano_files': ('piano', 'piano_files'),
    'piano-scvi_flags': ('piano', 'scvi_flags'),
    'piano-exact_scvi_flags': ('piano', 'exact_scvi_flags'),
}
DEFAULTS_RUNS = ['piano-piano_defaults', 'piano-scvi_defaults']
COUNTERFACTUAL_RUNS = [name for name in RUNS if '--plot_counterfactual' in CONFIGURATIONS[RUNS[name][1]].flags]


def change(model=None, train=None, plan=None, train_files=None):
    """A change to a class run: constructor, train and plan_kwargs keywords, and the training files."""
    return {'model': model or {}, 'train': train or {}, 'plan': plan or {}, 'train_files': train_files}


def adversary_warmup_change(n_epochs):
    model, plan = adversary_warmup(n_epochs)
    return change(model=model, plan=plan)


# Each flag of a configuration, changed to another value (often its default). Each change must change the trained
# model, or the equality of script and class latents could not show that the flag reaches the class
SHARED_CHANGES = {
    'random_seed': change(model={'random_seed': 0}),
    'gene_likelihood': change(model={'gene_likelihood': 'nb'}),
    'continuous_covariate_keys': change(model={'continuous_covariate_keys': None}),
    'network': change(model={'n_hidden': 32}),
    'batch_size': change(train={'batch_size': 32}),
    'early_stopping': change(train={'early_stopping': False}),
    'early_stopping_patience': change(train={'early_stopping_patience': 5}),
    'early_stopping_min_delta': change(train={'early_stopping_min_delta': 0.0}),
    'weight_decay': change(plan={'weight_decay': 0.0}),
    'max_kl_weight': change(plan={'max_kl_weight': 0.5}),
    'n_epochs_kl_warmup': change(plan={'n_epochs_kl_warmup': 200}),
}
CHANGES = {
    'piano_defaults': {
        'max_epochs': change(train={'max_epochs': 1}),
        'lr': change(plan={'lr': 1e-3}),
    },
    'scvi_defaults': {
        'max_epochs': change(train={'max_epochs': 1}),
        'gene_likelihood': change(model={'gene_likelihood': 'nb'}),
    },
    'piano_flags': {
        **SHARED_CHANGES,
        # Without --batch_key reaching the class, the batch would only select genes, as in PIANO mode before
        'batch_key': change(model={'batch_key': None}),
        'parameterization': change(model={'parameterization': 'ksi-psi'}),
        'adversary_weights': change(plan=DEFAULT_ADVERSARY_WEIGHTS),
        'stratified_sampling': change(model={'stratify_column': None, 'samples_per_class': None}),
        'decoder_dropout_rate': change(model={'decoder_dropout_rate': 0.0}),
        'lr': change(plan={'lr': 2e-4}),
    },
    'piano_adversary_warmup': {
        'n_adv_annealing_epochs': adversary_warmup_change(200),
        # The KL warm-up's value: a script passing --n_annealing_epochs as the adversary's warm-up trains another model
        'n_adv_annealing_epochs_as_kl_warmup': adversary_warmup_change(1),
    },
    'piano_files': {
        # Training on the first file only: the class must get the whole list of training files
        'one_training_file': change(train_files=['train_1']),
        'batch_key': change(model={'batch_key': None}),
        'adversarial': change(model={'adversarial': True}),
    },
    'scvi_flags': {
        **SHARED_CHANGES,
        # The batch and the other covariate swapped: the scVI batch picks each cell's dispersion
        'batch_key': change(model={'batch_key': 'donor', 'categorical_covariate_keys': ['batch']}),
        'exact': change(model={'exact': True, 'matmul_precision': EXACT_SCVI_DEFAULTS['matmul_precision']}),
        'lr': change(plan={'lr': 1e-3}),
    },
    'exact_scvi_flags': {
        **SHARED_CHANGES,
        'batch_key': change(model={'batch_key': 'donor', 'categorical_covariate_keys': ['batch']}),
        'exact': change(model={'exact': False, 'matmul_precision': SCVI_DEFAULTS['matmul_precision']}),
        'lr': change(plan={'lr': 1e-3}),
    },
}


# ---------------------------------------------------------------------------
# Helpers: small counts with two batches, a donor, a cell type and a continuous covariate; script runs; class runs
# ---------------------------------------------------------------------------
def write_adata(directory, name):
    """Poisson counts with gene-specific means and the configurations' covariates, written to directory/<name>.h5ad."""
    n_cells, seed = DATA_FILES[name]
    rng = np.random.default_rng(seed)
    gene_means = rng.gamma(shape=1.0, scale=1.0, size=N_GENES)
    counts = rng.poisson(gene_means, size=(n_cells, N_GENES)).astype(np.float32)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells)),
        'donor': pd.Categorical(rng.choice(['x', 'y'], n_cells)),
        # Balanced classes (in the 640-cell file 214, 213 and 213 cells, so stratified sampling of 150 per class draws
        # 450 cells)
        'cell_type': pd.Categorical(rng.permutation(np.resize(['t1', 't2', 't3'], n_cells))),
        'depth': rng.normal(size=n_cells),
    }, index=[f'{name}_{i}' for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(counts), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    path = str(directory / f'{name}.h5ad')
    adata.write_h5ad(path)
    return path


@pytest.fixture(scope='module')
def data_paths(tmp_path_factory):
    """The path of each data file, by name."""
    directory = tmp_path_factory.mktemp('data')
    return {name: write_adata(directory, name) for name in DATA_FILES}


def script_args(configuration, data_paths, outdir):
    """The arguments of a script run: data, output, common and the configuration's flags."""
    train_paths = [data_paths[name] for name in configuration.train_files]
    valid_args = ['--adata_valid', data_paths[configuration.valid_file]] if configuration.passes_valid_file else []
    return ['--adata_train_list', *train_paths, *valid_args, '--outdir', str(outdir), *COMMON_FLAGS,
            *configuration.flags]


@pytest.fixture(scope='module')
def script_env(tmp_path_factory):
    """
    CPU_ENV without rapids_singlecell, so the command line uses scanpy's neighbors and UMAP, and with one CPU thread, so
    that its training is bit-identical to the class runs of this module (see one_cpu_thread).
    """
    one_thread = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'MKL_DYNAMIC': 'FALSE'}
    return {**without_rapids_env(tmp_path_factory.mktemp('env')), **one_thread}


@pytest.fixture(scope='module', autouse=True)
def one_cpu_thread():
    """
    torch on one CPU thread for this module's class runs (training, latents, counterfactuals), as the command
    line (script_env); the previous number of threads is restored afterwards.
    """
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n_threads)


@pytest.fixture(scope='module')
def script_run(tmp_path_factory, data_paths, script_env):
    """
    A function of a run's name that runs the script once per module, on first use, and returns the finished process
    and its run folder.
    """
    finished = {}

    def run(name):
        if name not in finished:
            entry_point, configuration = RUNS[name]
            outdir = tmp_path_factory.mktemp(name)
            args = script_args(CONFIGURATIONS[configuration], data_paths, outdir)
            result = subprocess.run(CLI_ENTRY_POINTS[entry_point] + args, cwd=REPO_ROOT, capture_output=True, text=True,
                                    timeout=900, env=script_env)
            finished[name] = (result, outdir / 'piano' / 'piano_v0.0')
        return finished[name]
    return run


def run_folder(script_run, name):
    """The run folder of a script run that finished without error."""
    result, folder = script_run(name)
    assert result.returncode == 0, result.stderr[-3000:]
    return folder


def script_obsm(folder, key='X__Original__PIANO'):
    """A representation the script stored in its integrated AnnData (the latent representation by default)."""
    return np.asarray(ad.read_h5ad(folder / 'integration_results' / 'adata_integrated.h5ad').obsm[key])


def model_class(name):
    """
    piano.model.PIANO or piano.model.SCVI, imported here rather than at the top of the module, so that the coverage
    tests run where piano.model does not exist.
    """
    import piano.model
    return getattr(piano.model, name)


def train_class(data_paths, configuration, changes=None):
    """
    The configuration's model class built and trained on the CPU on the script's training data, as a user script
    would, with a change (see change). Return the model.
    """
    changes = changes or change()
    model_kwargs = {**configuration.model_kwargs, **changes['model']}
    train_kwargs = {**configuration.train_kwargs, **changes['train'], 'accelerator': 'cpu'}
    train_kwargs['plan_kwargs'] = {**configuration.train_kwargs['plan_kwargs'], **changes['plan']}
    adatas = [ad.read_h5ad(data_paths[name]) for name in changes['train_files'] or configuration.train_files]
    model = model_class(configuration.model_class)(adatas[0] if len(adatas) == 1 else adatas, **model_kwargs)
    model.train(**train_kwargs)
    return model


def valid_adata(data_paths, configuration):
    return ad.read_h5ad(data_paths[configuration.valid_file])


def is_training_file(configuration):
    """Whether the script validates on its only training file (it then asks for the training cells' latents)."""
    return configuration.train_files == [configuration.valid_file]


def class_latent(model, data_paths, configuration):
    """The class's latent representation of the cells the script reports: its validation cells."""
    if is_training_file(configuration):
        return np.asarray(model.get_latent_representation())
    return np.asarray(model.get_latent_representation(valid_adata(data_paths, configuration)))


@pytest.fixture(scope='module')
def class_run(data_paths):
    """A function of a configuration's name that trains its class once per module, as the script does, on first use."""
    trained = {}

    def run(configuration):
        if configuration not in trained:
            trained[configuration] = train_class(data_paths, CONFIGURATIONS[configuration])
        return trained[configuration]
    return run


def assert_same_latent(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


def same_latent(first, second):
    first, second = np.asarray(first), np.asarray(second)
    return first.shape == second.shape and np.allclose(first, second, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# PIANO-only flags in scVI mode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('flag, value', [
    ('n_adv_annealing_epochs', '5'), ('adversarial', 'True'), ('parameterization', 'mu-theta'),
    ('min_adv_weight', '0.0'), ('max_adv_weight', '1.0'), ('stratify_column', 'cell_type'), ('samples_per_class', '10'),
    ('decoder_dropout_rate', '0.1'), ('early_stopping_monitor', 'train_loss'),
])
def test_piano_only_flag_in_scvi_mode_is_an_error(tmp_path, data_paths, script_env, flag, value):
    # piano.model.SCVI takes none of the PIANO-only flags: the run stops before training with an error naming the flag
    # (not argparse's "unrecognized arguments"), rather than leaving it out. A tiny model, should it train anyway
    configuration = SCVI_DEFAULTS_RUN
    args = script_args(configuration, data_paths, tmp_path / 'outdir') + [*SMALL_NETWORK_FLAGS, '--max_epochs', '1',
                                                                           f'--{flag}', value]
    result = subprocess.run(CLI_ENTRY_POINTS['piano'] + args, cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=script_env)

    # A usage error (exit code 2, with the usage line), which argparse gives before any data is read
    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert 'unrecognized arguments' not in result.stderr
    assert f'--{flag}' in result.stderr, result.stderr[-2000:]


@pytest.mark.parametrize('flag_args', [['--adversarial', 'False'], ['--parameterization', 'KSI-PSI']],
                         ids=['adversarial_false', 'parameterization_default_in_capitals'])
def test_default_valued_piano_only_flags_in_scvi_mode_run(tmp_path, data_paths, script_env, flag_args):
    # PIANO-only flags at their defaults are not refused in scVI mode: --adversarial False asks for no adversary, which
    # scVI mode has none of (coverage: it ran before too), and the default parameterization is accepted in any case, as
    # the settings object compares it
    args = script_args(SCVI_DEFAULTS_RUN, data_paths, tmp_path / 'outdir') + [*SMALL_NETWORK_FLAGS, '--max_epochs', '1',
                                                                               *flag_args]
    result = subprocess.run(CLI_ENTRY_POINTS['piano'] + args, cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=script_env)

    assert result.returncode == 0, result.stderr[-3000:]


# ---------------------------------------------------------------------------
# Settings: a script run trains the same model as the class with the mapped settings
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(RUNS))
def test_script_trains_the_same_model_as_the_class(name, script_run, class_run, data_paths):
    # The script's latent representation of its validation cells (the training cells, where they are the same file)
    # equals that of the class built and trained with the documented mapping of its flags, at the same seed on the CPU
    folder = run_folder(script_run, name)
    configuration = CONFIGURATIONS[RUNS[name][1]]
    model = class_run(RUNS[name][1])

    assert_same_latent(script_obsm(folder), class_latent(model, data_paths, configuration))


@pytest.fixture(scope='module')
def unchanged_latent(data_paths):
    """A function of a configuration's name: the latent of its class run without changes, trained once per module."""
    latents = {}

    def latent(configuration):
        if configuration not in latents:
            model = train_class(data_paths, CONFIGURATIONS[configuration])
            latents[configuration] = class_latent(model, data_paths, CONFIGURATIONS[configuration])
        return latents[configuration]
    return latent


@pytest.mark.parametrize('configuration, change_name', [
    pytest.param(configuration, change_name, id=f'{configuration}-{change_name}')
    for configuration in CHANGES for change_name in CHANGES[configuration]
])
def test_each_mapped_setting_changes_the_latent(data_paths, unchanged_latent, configuration, change_name):
    # The premise of test_script_trains_the_same_model_as_the_class: each mapped setting changes the trained model, so a
    # script that dropped or mismapped its flag would not match the class
    changed = train_class(data_paths, CONFIGURATIONS[configuration], CHANGES[configuration][change_name])

    assert not same_latent(class_latent(changed, data_paths, CONFIGURATIONS[configuration]),
                           unchanged_latent(configuration))


def expected_settings(configuration):
    """
    Return the settings a configuration's class run asks for, by the field names the model's settings view uses.

    These are the constructor, train() and plan_kwargs keywords, scvi-tools' aliases renamed, with lists as tuples to
    compare with the view.
    """
    train_kwargs = {key: value for key, value in configuration.train_kwargs.items() if key != 'plan_kwargs'}
    given = {**configuration.model_kwargs, **train_kwargs, **configuration.train_kwargs['plan_kwargs']}
    settings = {FIELD_NAMES.get(key, key): value for key, value in given.items()}
    # PIANO's view holds batch_key as the first categorical covariate key, and no batch_key
    if configuration.model_class == 'PIANO' and 'batch_key' in settings:
        batch_key = settings.pop('batch_key')
        keys = [key for key in settings.get('categorical_covariate_keys') or [] if key != batch_key]
        settings['categorical_covariate_keys'] = ([] if batch_key is None else [batch_key]) + keys or None
    return {key: tuple(value) if isinstance(value, list) else value for key, value in settings.items()}


def saved_model(name, script_run):
    """Return the model a script run saved to its model folder, loaded on the CPU with its mode's class."""
    configuration = CONFIGURATIONS[RUNS[name][1]]
    return model_class(configuration.model_class).load(str(run_folder(script_run, name) / 'model'), accelerator='cpu')


# The model a script saves reports the settings the flags ask for and, for flags not given, the mode's defaults, the
# memory mode flag included (SparseCPU, and the default 'GPU' falling back to 'CPU' without a GPU)
@pytest.mark.parametrize('name', list(RUNS))
def test_saved_model_reports_the_scripts_settings(name, script_run):
    expected = expected_settings(CONFIGURATIONS[RUNS[name][1]])
    settings = saved_model(name, script_run).settings

    assert {key: settings[key] for key in expected} == expected


# --num_workers: 'auto' by default, as the model classes, so the number of workers follows the device, the memory mode
# and the CPUs; a number given is passed as it is
@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('flag_args, expected', [([], 'auto'), (['--num_workers', 'AUTO'], 'auto'),
                                                 (['--num_workers', '3'], 3), (['--num_workers', '0'], 0)])
def test_num_workers_flag_reaches_the_class(tmp_path, entry_point, flag_args, expected):
    settings = training_settings(entry_point, small_piano_args(tmp_path, *flag_args))
    assert settings['num_workers'] == expected


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('value', ['-1', '1.5', 'all', 'automatic', '\u00b2'])
def test_bad_num_workers_is_a_usage_error_before_any_file_is_read(tmp_path, entry_point, value):
    result = run_cli(entry_point, cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), '--num_workers', value))

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert '--num_workers' in result.stderr
    assert not (tmp_path / 'outdir').exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('memory_mode', ['GPU', 'sparsegpu'])
def test_workers_in_gpu_memory_are_a_usage_error_before_any_file_is_read(tmp_path, entry_point, memory_mode):
    # Worker processes cannot use data held on the GPU: refused while the arguments are read, not after the data are
    # loaded (the training file does not exist, which a later error would report instead)
    args = cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), '--memory_mode', memory_mode, '--num_workers', '2')
    result = run_cli(entry_point, args, env=os.environ.copy())

    assert result.returncode == 2, result.stderr[-2000:]
    assert f'--num_workers 2 cannot be used with --memory_mode {memory_mode}' in result.stderr
    assert not (tmp_path / 'outdir').exists()


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_workers_with_a_gpu_memory_mode_are_taken_without_a_gpu(tmp_path, entry_point):
    # Coverage: without a GPU, --memory_mode GPU falls back to 'CPU', which takes workers, so the run goes on (here to
    # the missing training file)
    result = run_cli(entry_point, cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), '--memory_mode', 'GPU',
                                           '--num_workers', '2'))

    assert result.returncode not in (0, 2), result.stderr[-2000:]
    assert 'cannot be used with --memory_mode' not in result.stderr
    assert 'missing.h5ad' in result.stderr


def test_workers_in_gpu_memory_are_refused_only_on_a_gpu_machine():
    # The usage check of --num_workers against --memory_mode, with a CUDA GPU pretended, so it runs on any machine. A
    # fresh interpreter, since importing the script sets numpy's and torch's print options; run_name keeps main()
    # from running
    cases = [('GPU', 2), ('sparsegpu', 2), ('SparseGPU', 0), ('gpu', 'auto'), ('CPU', 2), ('SparseCPU', 2),
             ('backed', 2)]
    code = f'''
        import argparse, runpy, torch
        torch.cuda.is_available = lambda: True
        cli = runpy.run_module('piano.__main__', run_name='not_main')

        class Refused(Exception):
            pass

        class Parser:
            def error(self, message):
                raise Refused(message)

        results = []
        for memory_mode, num_workers in {cases!r}:
            try:
                cli['check_num_workers_fits_memory_mode'](
                    Parser(), argparse.Namespace(memory_mode=memory_mode, num_workers=num_workers))
                results.append('taken')
            except Refused:
                results.append('refused')
        print(results)
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True,
                            text=True, check=True)

    expected = ['refused', 'refused', 'taken', 'taken', 'taken', 'taken', 'taken']
    assert result.stdout.strip().splitlines()[-1] == str(expected)


# The default network is 3 x 256 with 32 latent dimensions in both modes from 0.3.0 on: the script runs that leave the
# network to the defaults train it
@pytest.mark.parametrize('name', DEFAULTS_RUNS)
def test_defaults_runs_train_the_3x256_network_with_32_latent_dimensions(name, script_run):
    settings = saved_model(name, script_run).settings

    assert {key: settings[key] for key in DEFAULT_NETWORK} == DEFAULT_NETWORK
    assert script_obsm(run_folder(script_run, name)).shape[1] == DEFAULT_NETWORK['latent_size']


def test_batch_key_also_listed_does_not_warn(script_run):
    # --batch_key batch --categorical_covariate_keys batch, the usual PIANO-mode call: the script leaves the batch out
    # of the categorical covariate keys it passes, so the class does not warn (passes before the change too, as there
    # was no such warning then); test_script_trains_the_same_model_as_the_class shows the model is the same
    result, _ = script_run('piano-piano_defaults')

    assert result.returncode == 0, result.stderr[-3000:]
    assert DUPLICATE_BATCH_KEY_WARNING not in result.stderr + result.stdout


def test_default_gpu_memory_mode_without_gpu_warns_once_with_the_flag(script_run):
    # The default --memory_mode GPU on a machine without a GPU trains in 'CPU', with one warning naming the flag to pass
    # (not the class's advice to pass accelerator='cpu', which the command line has no flag for)
    result, _ = script_run('piano-piano_defaults')

    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stderr.count('Pass --memory_mode CPU') == 1, result.stderr[-3000:]
    assert "accelerator='cpu'" not in result.stderr


# ---------------------------------------------------------------------------
# Outputs: the same files as before and the new model folder, without the old pickle
# ---------------------------------------------------------------------------
# Checkpoints under the run folder's checkpoints/, the integrated AnnData with its representations and the UMAP plots
# (coverage), and no pianist.pkl, which the command line no longer writes
@pytest.mark.parametrize('name', list(RUNS))
def test_script_writes_its_outputs(name, script_run):
    configuration = CONFIGURATIONS[RUNS[name][1]]
    folder = run_folder(script_run, name)

    missing = [path for path in COMMON_OUTPUTS + configuration.outputs if not (folder / path).is_file()]
    assert not missing
    assert not (folder / 'pianist.pkl').exists()
    integrated = ad.read_h5ad(folder / 'integration_results' / 'adata_integrated.h5ad')
    assert set(configuration.obsm_keys) <= set(integrated.obsm)
    n_valid_cells = DATA_FILES[configuration.valid_file][0]
    assert integrated.obsm['X__Original__PIANO'].shape == (n_valid_cells,
                                                            configuration.model_kwargs['n_latent'])


@pytest.mark.parametrize('name', list(RUNS))
def test_model_folder_loads_with_the_modes_class(name, script_run, data_paths):
    # {outdir}/model is model.save's folder: it loads with the class of the run's mode (and not with the other class),
    # trained, and gives the script's latent representation of the validation cells, given to load
    configuration = CONFIGURATIONS[RUNS[name][1]]
    folder = run_folder(script_run, name)
    assert (folder / 'model').is_dir()

    model = model_class(configuration.model_class).load(str(folder / 'model'),
                                                        adata=valid_adata(data_paths, configuration), accelerator='cpu')
    assert type(model) is model_class(configuration.model_class)
    assert model.is_trained
    assert_same_latent(model.get_latent_representation(), script_obsm(folder))

    other_class = 'SCVI' if configuration.model_class == 'PIANO' else 'PIANO'
    with pytest.raises(ValueError, match=f'piano.model.{configuration.model_class}'):
        model_class(other_class).load(str(folder / 'model'), adata=valid_adata(data_paths, configuration),
                                      accelerator='cpu')


# Each mode's network constants (batchnorm_eps, batchnorm_momentum, epsilon): scVI mode's are scvi-tools'
MODE_NETWORK_CONSTANTS = {
    'piano': {'batchnorm_eps': 1e-5, 'batchnorm_momentum': 0.1, 'epsilon': 1e-5},
    'scvi': {'batchnorm_eps': 1e-3, 'batchnorm_momentum': 0.01, 'epsilon': 1e-4},
}


@pytest.mark.parametrize('name', DEFAULTS_RUNS + ['piano-exact_scvi_flags'])
def test_model_folder_holds_the_modes_network_constants(name, script_run):
    # The command line leaves the network's constants to the class, so each mode keeps its own
    configuration = CONFIGURATIONS[RUNS[name][1]]
    model = model_class(configuration.model_class).load(str(run_folder(script_run, name) / 'model'), accelerator='cpu')
    expected = MODE_NETWORK_CONSTANTS[configuration.mode]

    assert {key: model.settings[key] for key in expected} == expected
    batch_norm = next(module for module in model.module.modules() if isinstance(module, torch.nn.BatchNorm1d))
    assert (batch_norm.eps, batch_norm.momentum) == (expected['batchnorm_eps'], expected['batchnorm_momentum'])


@pytest.mark.parametrize('name', COUNTERFACTUAL_RUNS)
def test_plot_counterfactual_is_the_class_counterfactual(name, script_run, class_run, data_paths):
    # --plot_counterfactual in PIANO mode: the latent representation of the counterfactual counts is that of the class's
    # get_counterfactuals (marginal covariates, as before) of the validation cells, as counts with their covariates; the
    # plots are checked in test_script_writes_its_outputs
    configuration = CONFIGURATIONS[RUNS[name][1]]
    folder = run_folder(script_run, name)
    model = class_run(RUNS[name][1])
    adata = valid_adata(data_paths, configuration)
    query = None if is_training_file(configuration) else adata
    counterfactual = ad.AnnData(X=np.asarray(model.get_counterfactuals(query, covariates='marginal')),
                                obs=adata.obs.copy(), var=pd.DataFrame(index=adata.var_names.copy()))

    assert_same_latent(script_obsm(folder, 'X__Counterfactual__PIANO'), model.get_latent_representation(counterfactual))


# ---------------------------------------------------------------------------
# Training output: one line per epoch on stdout, the minibatch bar only with --show_minibatch_progress True
# ---------------------------------------------------------------------------
# The first field of each mode's epoch line (scVI mode's training loss, PIANO mode's total loss)
FIRST_EPOCH_FIELD = {'scvi': 'Loss', 'piano': 'Total'}
# A tqdm progress bar's count and timing, e.g. "2/2 [00:00<00:00, 50.1batch/s]"
PROGRESS_BAR = re.compile(r'\d+/\d+ \[')
# The epochs trained by the runs with early stopping (SHARED_FLAGS: patience 1 and an unreachable min_delta)
EARLY_STOPPING_EPOCHS = 2
# One python -m piano run per mode, for the tests of their outputs
OUTPUT_RUNS = {
    'piano-piano': ('piano', PIANO_DEFAULTS_RUN),
    'piano-scvi': ('piano', SCVI_DEFAULTS_RUN),
}


def script_epoch_lines(stdout):
    """The epoch lines of a script's stdout: those that start with 'Epoch n/N:' (notes may start with 'Epoch ' too)."""
    return [line for line in stdout.splitlines() if re.match(r'Epoch \d+/\d+:', line)]


@pytest.mark.parametrize('name', list(RUNS))
def test_script_prints_one_line_per_epoch(name, script_run):
    # Each epoch prints "Epoch n/N: <the mode's losses>, Time: <seconds> s" on stdout, n from 1 and N = --max_epochs;
    # the runs with early stopping (SHARED_FLAGS) stop after the second of their three epochs, so they print two lines
    # (with the same N)
    result, _ = script_run(name)
    assert result.returncode == 0, result.stderr[-3000:]
    configuration = CONFIGURATIONS[RUNS[name][1]]
    max_epochs = configuration.train_kwargs['max_epochs']
    lines = script_epoch_lines(result.stdout)

    n_epochs = EARLY_STOPPING_EPOCHS if configuration.train_kwargs['early_stopping'] else max_epochs
    assert len(lines) == n_epochs, result.stdout[-3000:]
    first_field = FIRST_EPOCH_FIELD[configuration.mode]
    for n, line in enumerate(lines, start=1):
        assert re.fullmatch(rf'Epoch {n}/{max_epochs}: {first_field}: .*, Time: \d+\.\d s', line), line


@pytest.mark.parametrize('name', DEFAULTS_RUNS)
def test_script_shows_no_minibatch_bar_by_default(name, script_run):
    # The minibatch bar is off unless --show_minibatch_progress True (it was on before the change)
    result, _ = script_run(name)
    assert result.returncode == 0, result.stderr[-3000:]

    assert 'Epoch' not in result.stderr
    assert not PROGRESS_BAR.search(result.stderr), result.stderr[-3000:]


@pytest.mark.parametrize('run', list(OUTPUT_RUNS))
def test_show_minibatch_progress_true_shows_the_bar(tmp_path, data_paths, script_env, run):
    # --show_minibatch_progress True shows the bar on stderr, labeled with the epoch lines' 1-based "Epoch 1/1"; the
    # epoch line still goes to stdout. A tiny model trained for one epoch
    entry_point, configuration = OUTPUT_RUNS[run]
    args = script_args(configuration, data_paths, tmp_path / 'outdir') + [*SMALL_NETWORK_FLAGS, '--max_epochs', '1',
                                                                           '--show_minibatch_progress', 'True']
    result = subprocess.run(CLI_ENTRY_POINTS[entry_point] + args, cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=900, env=script_env)

    assert result.returncode == 0, result.stderr[-3000:]
    assert 'Epoch 1/1:' in result.stderr
    assert 'Epoch 0/1' not in result.stderr
    assert PROGRESS_BAR.search(result.stderr)
    assert len(script_epoch_lines(result.stdout)) == 1


def recorded_train_output_kwargs(entry_point, args, env):
    """
    The output keywords the script passes to its model class's train(): a fresh interpreter replaces PIANO.train and
    SCVI.train, which print them as JSON (to the real stdout) and stop the script there, so nothing is trained. The
    replacements keep each train's signature (functools.wraps), whose defaults the classes read at construction.
    Keywords not passed are recorded as 'not passed'.
    """
    code = f'''
        import functools, json, runpy, sys
        import piano.model

        class TrainingStarted(Exception):
            pass

        def recorder(train):
            # A new function per class: functools.wraps updates the wrapper in place, so one shared function would
            # carry only the last class's signature
            @functools.wraps(train)
            def record_train(self, **kwargs):
                names = ['show_minibatch_progress', 'enable_progress_bar', 'early_stopping_monitor']
                print(json.dumps({{name: kwargs.get(name, 'not passed') for name in names}}), file=sys.__stdout__,
                      flush=True)
                raise TrainingStarted
            return record_train

        for model_class in (piano.model.PIANO, piano.model.SCVI):
            model_class.train = recorder(model_class.train)
        sys.argv = {['entry_point', *args]!r}
        try:
            {RUN_ENTRY_POINTS[entry_point]}
        except TrainingStarted:
            pass
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=env)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize('run', list(OUTPUT_RUNS))
@pytest.mark.parametrize('flag_args, expected', [([], False), (['--show_minibatch_progress', 'True'], True),
                                                 (['--show_minibatch_progress', 'False'], False)],
                         ids=['default', 'true', 'false'])
def test_show_minibatch_progress_reaches_train(tmp_path, data_paths, script_env, run, flag_args, expected):
    # The flag reaches train() as the bool show_minibatch_progress (default False); enable_progress_bar stays at
    # train()'s default (on), so the epoch lines always print
    entry_point, configuration = OUTPUT_RUNS[run]
    args = script_args(configuration, data_paths, tmp_path / 'outdir') + flag_args
    recorded = recorded_train_output_kwargs(entry_point, args, script_env)

    assert recorded['show_minibatch_progress'] is expected
    assert recorded['enable_progress_bar'] in ('not passed', True)


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('configuration, expected', [('piano_flags', 'train_loss'), ('piano_defaults', 'not passed')])
def test_early_stopping_monitor_reaches_train(tmp_path, data_paths, script_env, entry_point, configuration, expected):
    # --early_stopping_monitor reaches PIANO.train() as given, and is not passed without the flag. Checked here rather
    # than by a changed latent: in the flags run every loss falls from the first to the second (last) epoch, so each
    # monitor keeps the same final weights
    args = script_args(CONFIGURATIONS[configuration], data_paths, tmp_path / 'outdir')
    assert recorded_train_output_kwargs(entry_point, args, script_env)['early_stopping_monitor'] == expected


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_bad_show_minibatch_progress_value_is_a_usage_error(tmp_path, data_paths, script_env, entry_point):
    # Only True and False: anything else is argparse's usage error naming the flag (exit code 2, before any data is
    # read), not an unrecognized argument
    args = script_args(PIANO_DEFAULTS_RUN, data_paths, tmp_path / 'outdir') + ['--show_minibatch_progress', 'yes']
    result = subprocess.run(CLI_ENTRY_POINTS[entry_point] + args, cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=script_env)

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert 'unrecognized arguments' not in result.stderr
    assert '--show_minibatch_progress' in result.stderr
    assert 'invalid choice' in result.stderr


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('value', ['adversary_loss_train', 'ref', 'TRAIN_LOSS'])
def test_bad_early_stopping_monitor_is_a_usage_error(tmp_path, data_paths, script_env, entry_point, value):
    # Only the monitors PIANO takes: anything else (the adversary's loss included) is argparse's usage error naming the
    # flag, before any data is read
    args = script_args(PIANO_DEFAULTS_RUN, data_paths, tmp_path / 'outdir') + ['--early_stopping_monitor', value]
    result = subprocess.run(CLI_ENTRY_POINTS[entry_point] + args, cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=script_env)

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert '--early_stopping_monitor' in result.stderr
    assert 'invalid choice' in result.stderr
    assert not (tmp_path / 'outdir').exists()


# ---------------------------------------------------------------------------
# scvi-tools' names as alias flags: each setting's flag and its alias reach the model class as given, and giving both is
# argparse's usage error
# ---------------------------------------------------------------------------
# Each setting's flag and alias flag, with a value other than PIANO mode's default (as passed, and as the setting)
ALIAS_FLAGS = {
    'latent_size': ('--latent_size', '--n_latent', '5', 5),
    'distribution': ('--distribution', '--gene_likelihood', 'zinb', 'zinb'),
    'max_kld_weight': ('--max_kld_weight', '--max_kl_weight', '2.0', 2.0),
    'min_kld_weight': ('--min_kld_weight', '--min_kl_weight', '0.25', 0.25),
    'n_annealing_epochs': ('--n_annealing_epochs', '--n_epochs_kl_warmup', '3', 3),
    'patience': ('--patience', '--early_stopping_patience', '7', 7),
    'min_delta': ('--min_delta', '--early_stopping_min_delta', '0.5', 0.5),
}


def small_piano_args(tmp_path, *extra):
    """A PIANO-mode run on 200 small cells: all genes, the CPU, and a batch size under the number of cells."""
    return cli_args(tmp_path, write_small_adata(tmp_path), '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--batch_size', '64', *extra)


@pytest.mark.parametrize('names', ['piano', 'scvi-tools'])
@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_each_flag_and_its_alias_reach_the_class(tmp_path, entry_point, names):
    # Every setting by piano's flags, or every one by scvi-tools' alias flags: the class trains with the given values
    flag_index = 0 if names == 'piano' else 1
    flags = [arg for flag, alias, value, _ in ALIAS_FLAGS.values() for arg in ((flag, alias)[flag_index], value)]
    settings = training_settings(entry_point, small_piano_args(tmp_path, *flags))

    assert {name: settings[name] for name in ALIAS_FLAGS} == {name: given for name, (*_, given) in ALIAS_FLAGS.items()}


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_without_either_flag_the_modes_defaults_apply(tmp_path, entry_point):
    # Neither name given: the class's defaults, which are the mode's (min_kld_weight 0, PIANO's 'nb')
    settings = training_settings(entry_point, small_piano_args(tmp_path))
    expected = {**{name: PIANO_DEFAULTS[name] for name in ALIAS_FLAGS if name in PIANO_DEFAULTS}, 'min_kld_weight': 0.0,
                'distribution': 'nb'}

    assert {name: settings[name] for name in ALIAS_FLAGS} == expected


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_scvi_mode_defaults_to_zinb(tmp_path, entry_point):
    # As piano.model.SCVI and scvi-tools; --distribution nb or --gene_likelihood nb gives NB
    args = cli_args(tmp_path, write_small_adata(tmp_path), '--mode', 'scvi', '--memory_mode', 'CPU', '--n_top_genes',
                    '-1')
    assert training_settings(entry_point, args)['distribution'] == 'zinb'
    assert training_settings(entry_point, [*args, '--gene_likelihood', 'nb'])['distribution'] == 'nb'


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('setting', list(ALIAS_FLAGS))
def test_a_flag_and_its_alias_are_a_usage_error_before_any_file_is_read(tmp_path, entry_point, setting):
    # argparse refuses the pair (exit code 2, naming both flags) while it parses the arguments: the training file does
    # not exist, which any later error would report instead, and no output folder is made
    flag, alias, value, _ = ALIAS_FLAGS[setting]
    result = run_cli(entry_point, cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), flag, value, alias, value))

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert f"argument {alias}: not allowed with argument {flag}" in result.stderr
    assert not (tmp_path / 'outdir').exists()


# ---------------------------------------------------------------------------
# Required flags and the default validation file: a run without --adata_train_list, --outdir or --umap_labels is a
# usage error before any file is read; without --adata_valid it validates on its first training file
# ---------------------------------------------------------------------------
REQUIRED_FLAGS = ['--adata_train_list', '--outdir', '--umap_labels']


def without_flag(args, flag):
    """The arguments without flag and its values (the arguments up to the next flag)."""
    start = args.index(flag)
    end = next((i for i in range(start + 1, len(args)) if args[i].startswith('--')), len(args))
    return args[:start] + args[end:]


@pytest.mark.parametrize('flag', REQUIRED_FLAGS)
def test_missing_required_flag_is_a_usage_error_before_any_file_is_read(tmp_path, script_env, flag):
    # The training file does not exist, so a run that went past parsing would fail on reading it instead (exit code 1).
    # The run's folder is tmp_path (piano imported from the checkout), so a run without --outdir writes nothing else
    args = ['--adata_train_list', str(tmp_path / 'missing.h5ad'), '--outdir', str(tmp_path / 'outdir'), '--umap_labels',
            'batch', '--memory_mode', 'CPU']
    env = {**script_env, 'PYTHONPATH': os.pathsep.join([REPO_ROOT, script_env['PYTHONPATH']])}
    result = subprocess.run(CLI_ENTRY_POINTS['piano'] + without_flag(args, flag), cwd=tmp_path, capture_output=True,
                            text=True, timeout=600, env=env)

    # A usage error naming the missing flag
    assert result.returncode == 2, result.stderr[-2000:]
    assert flag in result.stderr, result.stderr[-2000:]


def test_without_adata_valid_the_first_training_file_is_validated_and_read_once(tmp_path, data_paths, script_env):
    # A fresh interpreter in which piano's file reader records the files read, and the model class records the cells of
    # the script's validation AnnData (adata_valid in the caller's frame) and stops the script, so nothing is trained
    args = ['--adata_train_list', data_paths['train_1'], data_paths['train_2'], '--outdir', str(tmp_path / 'outdir'),
            '--umap_labels', 'batch', '--batch_key', 'batch', '--memory_mode', 'CPU', *COMMON_FLAGS]
    code = f'''
        import json, runpy, sys
        import piano.model
        import piano.utils.io

        class ModelCalled(Exception):
            pass

        files_read = []
        read_adata = piano.utils.io.read_adata

        def record_read(path, *args, **kwargs):
            files_read.append(path)
            return read_adata(path, *args, **kwargs)

        def record_validation_cells(*args, **kwargs):
            adata_valid = sys._getframe(1).f_locals['adata_valid']
            print(json.dumps({{'files_read': files_read, 'valid_cells': list(map(str, adata_valid.obs_names))}}))
            raise ModelCalled

        piano.utils.io.read_adata = record_read
        piano.model.PIANO = piano.model.SCVI = record_validation_cells
        sys.argv = {['entry_point', *args]!r}
        try:
            {RUN_ENTRY_POINTS['piano']}
        except ModelCalled:
            pass
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=script_env)
    assert result.returncode == 0, result.stderr[-3000:]
    recorded = json.loads(result.stdout.strip().splitlines()[-1])

    # Each training file is read once, and no other file: the validation data are the first file's, already read
    assert recorded['files_read'] == [data_paths['train_1'], data_paths['train_2']]
    assert recorded['valid_cells'] == list(ad.read_h5ad(data_paths['train_1']).obs_names)
