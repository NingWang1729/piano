import argparse
import json
from contextlib import nullcontext
from functools import partial
from importlib.util import find_spec
import multiprocessing
import os

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from piano._settings import _set_print_notes  # Private: the notes switch
from piano._warnings import warn
from piano.model import PIANO, SCVI
from piano import pl, pp, tl
from piano.utils import read_gene_set_genes, time_code
from piano.utils.io import read_adata
from piano.core.adata_checks import _check_query_has_model_genes
from piano.core.config import (
    EARLY_STOPPING_MONITORS, MEMORY_MODE_BY_NAME, MODES, check_covariate_kinds, check_exact_needs_scvi_mode,
    is_number, validate_layer_norm_width, validate_setting,
)
from piano.core.defaults import (
    EXACT_SCVI_DEFAULTS, MAX_ADV_WEIGHT, MIN_ADV_WEIGHT, PIANO_DEFAULTS, SCVI_CLI_DISPERSION, SCVI_DEFAULTS,
)
from piano.core.devices import cpu_fallback, has_cpu_fallback
# Private: the alias names
from piano.model._arguments import CONSTRUCTOR_ALIASES, PLAN_KWARGS_ALIASES, TRAINER_KWARGS_ALIASES
from piano.utils.preprocessing import _check_cli_files_have_genes, _get_cli_genes, _print_cli_gene_selection

def embedding_backend(name):
    """Choose neighbors and layout once per CLI run, leaving the Python API unchanged."""
    if name == 'scanpy':
        return pp.neighbors, tl.umap
    try:
        import piu_mosso as pm
    except ModuleNotFoundError as error:
        if error.name != 'piu_mosso':
            raise
        if name == 'piu_mosso':
            raise ImportError('Install piano-integration[embedding] to use piu_mosso') from error
        return pp.neighbors, tl.umap

    neighbors, umap = pm.pp.neighbors, pm.tl.umap
    if torch.cuda.is_available():
        import faiss

        # The standard FAISS wheel runs on CPU. CuPy can still accelerate the layout.
        if hasattr(faiss, 'StandardGpuResources') and faiss.get_num_gpus() > 0:
            neighbors = partial(neighbors, use_gpu=True)
        if find_spec('cupy') is not None:
            import cupy

            if cupy.is_available():
                umap = partial(umap, use_gpu=True)
    return neighbors, umap

np.set_printoptions(precision=3, suppress=True)
torch.set_printoptions(precision=3, sci_mode=False)
sc.settings.n_jobs = -1

# Flags that only piano.model.PIANO takes (PIANO mode); piano.model.SCVI has no such keywords, so scVI mode refuses them
PIANO_ONLY_FLAGS = ['adversarial', 'parameterization', 'min_adv_weight', 'max_adv_weight', 'n_adv_annealing_epochs',
                    'stratify_column', 'samples_per_class', 'decoder_dropout_rate', 'early_stopping_monitor', 'cell_order',
                    'count_thinning', 'input_dropout_rate', 'layer_norm', 'gene_availability', 'panel_dropout_rate']

# The flags named after scvi-tools' arguments, by the setting each sets, as the model classes take them
FLAG_ALIASES = {**CONSTRUCTOR_ALIASES, **PLAN_KWARGS_ALIASES, **TRAINER_KWARGS_ALIASES}


def num_workers_flag(value):
    """The --num_workers string as the model classes' num_workers: 'auto' (in any case), or a number of at least 0."""
    if value.lower() == 'auto':
        return 'auto'
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be 'auto' or a number of workers of at least 0, not {value!r}")
    return number


def optional_bool(value):
    """A 'True'/'False' command-line string as a bool; None (not given) stays None, so the mode's default applies."""
    return None if value is None else value == 'True'


def read_gene_availability(value):
    """Read a batch-to-genes mapping or infer panels from source files."""
    if value.lower() == 'auto':
        return 'auto'
    try:
        with open(value, encoding='utf-8') as stream:
            mapping = json.load(stream)
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"Cannot read panel file {value!r}. {error}") from error
    if not isinstance(mapping, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object mapping batch labels to lists of measured genes.")
    return mapping


def check_mode_arguments(parser, args):
    """
    Stop with a usage error for arguments the mode cannot take, before any data is read.

    Exact training needs scVI mode. The model classes check this only when created, after the data are loaded and the
    genes selected. --plot_counterfactual needs PIANO mode, since scVI mode has no counterfactuals yet and would fail
    after training. PIANO-only flags need PIANO mode, since piano.model.SCVI has no such keywords.
    """
    try:
        check_exact_needs_scvi_mode(args.mode, args.exact == 'True')
        if args.mode == 'piano':
            validate_layer_norm_width(args.n_hidden, args.layer_norm == 'True', prefix='--')
    except ValueError as err:
        parser.error(str(err))
    if args.gene_availability is not None and args.mode == 'piano':
        if args.batch_key is None:
            parser.error("--gene_availability needs --batch_key to identify each cell's panel")
        if args.geneset_path is not None or (args.n_top_genes or 0) > 0:
            parser.error("--gene_availability uses all input genes. Omit --geneset_path and --n_top_genes.")
    if args.mode == 'scvi' and args.plot_counterfactual:
        parser.error("--plot_counterfactual is not available in scVI mode, which has no counterfactuals yet: leave it out, or use --mode piano")
    piano_only_flags = get_piano_only_flags_given(parser, args) if args.mode == 'scvi' else []
    if piano_only_flags:
        parser.error(f"{', '.join('--' + flag for flag in piano_only_flags)}: PIANO mode only, which "
                     "piano.model.SCVI does not take: leave them out, or use --mode piano")


def check_number_flags(parser, args):
    """
    Stop with a usage error for a number flag outside its setting's range, before any data is read.

    argparse reads these flags as ints or floats; the model classes would check their ranges only when created, after
    the data are loaded and the genes selected. The message names the flag (an alias flag by the alias).
    """
    for flag, value in vars(args).items():
        # Flags not given (None), the True/False strings and the other flags are checked elsewhere
        if not is_number(value) and flag != 'count_thinning':
            continue
        try:
            validate_setting(FLAG_ALIASES.get(flag, flag), value, '--' + flag)
        except ValueError as err:
            parser.error(str(err))


def check_num_workers_fits_memory_mode(parser, args):
    """
    Stop with a usage error for workers asked for with --memory_mode GPU or SparseGPU on a machine with a CUDA GPU,
    before any data is read: worker processes cannot use the data held on the GPU. The model classes would refuse them
    only when created. Without a GPU these memory modes fall back to CPU ones (get_usable_memory_mode), which take
    workers.
    """
    in_gpu_memory = has_cpu_fallback(canonical_memory_mode_flag(args.memory_mode)) and torch.cuda.is_available()
    if in_gpu_memory and args.num_workers != 'auto' and args.num_workers > 0:
        parser.error(f"--num_workers {args.num_workers} cannot be used with --memory_mode {args.memory_mode}, which "
                     f"holds the data on the GPU: pass --num_workers auto or 0, or --memory_mode CPU, SparseCPU, or "
                     f"backed")


def get_piano_only_flags_given(parser, args):
    """
    Return the PIANO-only flags that scVI mode rejects.

    For compatibility, accept the former PIANO default --parameterization ksi-psi in any case.
    --adversarial False asks for no adversary, and scVI mode has none.
    """
    given = []
    for flag in PIANO_ONLY_FLAGS:
        value, default = getattr(args, flag), parser.get_default(flag)
        if flag == 'parameterization' and value is not None and value.lower() == 'ksi-psi':
            continue
        if flag == 'adversarial':
            value = True if optional_bool(value) else default
        if value != default:
            given.append(flag)
    return given


def check_covariate_key_flags(parser, args):
    """
    Stop with a usage error for a covariate key listed twice or given as both kinds of covariate, before any data is
    read.

    The model classes would raise only when created, after the data are loaded; and in PIANO mode the batch key is
    taken out of --categorical_covariate_keys before the model class sees the list, so a repeated batch key would pass.
    """
    try:
        for flag in ('categorical_covariate_keys', 'continuous_covariate_keys'):
            validate_setting(flag, getattr(args, flag), '--' + flag)
        check_covariate_kinds(args.batch_key, args.categorical_covariate_keys, args.continuous_covariate_keys, (),
                              flag_prefix='--')
    except ValueError as err:
        parser.error(str(err))


def check_benchmarking_arguments(parser, args):
    """
    Stop with a usage error for --scib_benchmarking without --batch_key, before any data is read: benchmarking scores
    batch correction, so it needs the batches (otherwise it would fail after training).
    """
    if args.scib_benchmarking and args.batch_key is None:
        parser.error("--scib_benchmarking needs --batch_key, the obs column of the batches it scores: pass --batch_key, "
                     "or leave out --scib_benchmarking")


def given_keywords(**keywords):
    """
    Return the keywords given on the command line (not None), unchanged.

    A setting left out takes the model class's default, which equals the mode's. scvi-tools' alias flag (e.g.
    --n_latent) can be given instead of piano's (--latent_size) and is passed on as the class's alias; argparse refuses
    both flags of one setting.
    """
    return {name: value for name, value in keywords.items() if value is not None}


def get_categorical_covariate_keys(args):
    """
    --categorical_covariate_keys for the model class: in PIANO mode the list with the batch key removed, as
    piano.model.PIANO puts it first itself (so the usual --batch_key batch --categorical_covariate_keys batch trains the
    same model without its warning); in scVI mode as given (the batch listed there too is an error, as before).
    """
    if args.mode == 'piano':
        return [key for key in args.categorical_covariate_keys if key != args.batch_key]
    return args.categorical_covariate_keys


def get_model_kwargs(args, memory_mode):
    """The constructor keywords of the mode's model class (piano.model.PIANO or SCVI) for the command line's settings."""
    shared = dict(
        batch_key=args.batch_key,
        categorical_covariate_keys=get_categorical_covariate_keys(args),
        continuous_covariate_keys=args.continuous_covariate_keys,
        **given_keywords(n_hidden=args.n_hidden, n_layers=args.n_layers, latent_size=args.latent_size,
                         n_latent=args.n_latent, distribution=args.distribution, gene_likelihood=args.gene_likelihood),
        memory_mode=memory_mode,  # Can select from ['GPU', 'SparseGPU', 'CPU', 'SparseCPU'], trading off speed for memory utilization
        num_workers=args.num_workers,  # 'auto': chosen for the training device, memory mode and CPUs
        compile_model=optional_bool(args.compile_model),  # On a GPU or the CPU; the CPU needs a C++ compiler (e.g. g++)
        deterministic=(args.deterministic == 'True'),  # If using compiled mode, not fully deterministic even if this parameter is set
        random_seed=args.random_seed,  # If using compiled mode, not fully deterministic even if this parameter is set
    )
    if args.mode == 'scvi':
        # The CLI uses gene-batch dispersion and enables TF32 outside exact mode.
        exact = args.exact == 'True'
        defaults = EXACT_SCVI_DEFAULTS if exact else SCVI_DEFAULTS
        return {**shared, 'exact': exact, 'dispersion': SCVI_CLI_DISPERSION,
                'matmul_precision': defaults['matmul_precision']}
    return {
        **shared,
        **given_keywords(adversarial=optional_bool(args.adversarial), parameterization=args.parameterization),
        'decoder_dropout_rate': args.decoder_dropout_rate,
        'count_thinning': args.count_thinning,
        'input_dropout_rate': args.input_dropout_rate,
        'panel_dropout_rate': args.panel_dropout_rate,
        'gene_availability': args.gene_availability,
        'layer_norm': args.layer_norm == 'True',
        'stratify_column': args.stratify_column,
        'samples_per_class': args.samples_per_class,
    }


def get_train_kwargs(args):
    """The model class's train() keywords for the command line's settings, apart from the device and the files."""
    train_kwargs = dict(
        max_epochs=args.max_epochs,  # None: the class's default, PIANO's 50 or scVI's for the number of cells
        **given_keywords(batch_size=args.batch_size, early_stopping=optional_bool(args.early_stopping),
                         patience=args.patience, early_stopping_patience=args.early_stopping_patience,
                         min_delta=args.min_delta, early_stopping_min_delta=args.early_stopping_min_delta,
                         early_stopping_monitor=args.early_stopping_monitor),
        checkpoint_epochs=args.checkpoint_epochs,
        show_minibatch_progress=args.show_minibatch_progress == 'True',
        plan_kwargs=given_keywords(
            lr=args.lr, weight_decay=args.weight_decay,
            max_kld_weight=args.max_kld_weight, max_kl_weight=args.max_kl_weight,
            min_kld_weight=args.min_kld_weight, min_kl_weight=args.min_kl_weight,
            n_annealing_epochs=args.n_annealing_epochs, n_epochs_kl_warmup=args.n_epochs_kl_warmup,
        ),
    )
    if args.mode == 'piano':
        train_kwargs['plan_kwargs'].update(adversary_plan_kwargs(args))
        if args.cell_order is not None:
            train_kwargs['cell_order'] = np.load(args.cell_order, allow_pickle=False)
    return train_kwargs


def adversary_plan_kwargs(args):
    """Return PIANO's plan_kwargs keys for the command line's adversary weights and warm-up, by piano's names."""
    plan_kwargs = {'min_adv_weight': args.min_adv_weight, 'max_adv_weight': args.max_adv_weight}
    # No warm-up flag leaves PIANO's default warm-up
    return {**plan_kwargs, **given_keywords(n_adv_annealing_epochs=args.n_adv_annealing_epochs)}


def canonical_memory_mode_flag(memory_mode):
    """Return the canonical spelling of a --memory_mode given in any case, or None for an unknown one."""
    return MEMORY_MODE_BY_NAME.get(memory_mode.lower())


def get_usable_memory_mode(memory_mode):
    """
    Return --memory_mode, or its CPU counterpart for a GPU memory mode (in any case) without a CUDA GPU.

    The fallback is the model classes' (piano.core.devices.cpu_fallback). It comes with one warning naming the flag to
    pass.
    """
    # The flag's canonical spelling, for the fallback rule; every other flag (CPU or unknown) is returned as typed
    canonical = canonical_memory_mode_flag(memory_mode)
    if torch.cuda.is_available() or not has_cpu_fallback(canonical):
        return memory_mode
    fallback = cpu_fallback(canonical)
    warn(f"--memory_mode {memory_mode} needs a CUDA GPU, but none is available: training with --memory_mode {fallback} "
         f"on the CPU instead. Pass --memory_mode {fallback} to use the CPU without this warning")
    return fallback


def validation_genes(adata, var_names, require_all):
    """Return shared genes in model order for the unintegrated plot and count export."""
    if not adata.var_names.is_unique:
        raise ValueError("--adata_valid needs unique gene names. Resolve duplicates in var_names first.")
    if require_all:
        _check_query_has_model_genes(adata, var_names)
    shared = var_names.intersection(adata.var_names, sort=False)
    if shared.empty:
        raise ValueError("--adata_valid and the selected training genes have no genes in common.")
    return shared

def select_training_genes(source, var_names):
    """Reuse aligned inputs. Detach an AnnData subset so the full matrix can be released."""
    if not source.var_names.equals(var_names):
        # An AnnData view retains its full parent until detached. An AnnTile
        # view can keep sharing compressed storage and map columns on demand.
        source = source[:, var_names]
        if isinstance(source, ad.AnnData):
            source = source.copy()
    source.var['highly_variable'] = True
    return source

def store_embedding_umap(adata, rep_key, neighbors, umap, random_state):
    """Store the representation's UMAP in adata.obsm, removing temporary graph entries from adata."""
    # Scanpy shrinks the neighborhood for small cohorts. piu_mosso needs that size explicitly.
    n_neighbors = 15 if adata.n_obs >= 15 else 1 + adata.n_obs // 2
    # Both backends write standard keys. A tile view can share these mappings with its source.
    keys = [(adata.uns, 'neighbors'), (adata.uns, 'umap'), (adata.obsm, 'X_umap'),
            (adata.obsp, 'distances'), (adata.obsp, 'connectivities')]
    saved = [(mapping, key, mapping[key]) for mapping, key in keys if key in mapping]
    umap_key = f'{rep_key}__UMAP'
    try:
        neighbors(adata, n_neighbors=n_neighbors, use_rep=rep_key, random_state=random_state)
        umap(adata, random_state=random_state)
        adata.obsm[umap_key] = adata.obsm['X_umap']
    finally:
        # Remove keys created by this run, then restore any that it overwrote.
        # This also cleans up a neighbors graph if layout computation failed.
        for mapping, key in keys:
            mapping.pop(key, None)
        for mapping, key, value in saved:
            mapping[key] = value
    return umap_key

def visualize_embedding(adata, rep_key, neighbors, umap, random_state, umap_labels, outdir, *, time_umap=False):
    """Plot the UMAP stored in adata by store_embedding_umap."""
    with time_code('Run UMAP') if time_umap else nullcontext():
        umap_key = store_embedding_umap(adata, rep_key, neighbors, umap, random_state)
    pl.plot_umaps(adata, umap_labels=umap_labels, outdir=f'{outdir}/figures', umap_key=umap_key)

def main(args):
    # The command line prints piano's notes (compilation, training start, early stopping, saved files), which the
    # model classes keep quiet by default
    _set_print_notes(True)

    # scib_metrics (an optional extra, built on JAX) is slow to import, so load it only when benchmarking;
    # import it before anything else so that a missing package fails at startup, not after training
    if args.scib_benchmarking:
        from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection

    if not args.train_only:
        compute_neighbors, compute_umap = embedding_backend(args.embedding_backend or "auto")

    # Run parameters
    run_name = f'piano_v{args.version}'
    outdir = f'{args.outdir}/piano/{run_name}'
    os.makedirs(outdir, exist_ok=True)
    if not args.train_only:
        os.makedirs(f'{outdir}/integration_results', exist_ok=True)
        os.makedirs(f'{outdir}/figures', exist_ok=True)

    # Adjustable parameters
    memory_mode = args.memory_mode  #'GPU'  # Set to 'CPU' if no GPU available
    memory_mode = get_usable_memory_mode(memory_mode)
    random_state = args.random_seed
    n_pcs_pca = 50 if args.n_pcs_pca is None else args.n_pcs_pca

    # Metadata
    batch_key = args.batch_key
    umap_labels = args.umap_labels

    print(f'Number of CPU cores: {multiprocessing.cpu_count()}, Number of GPUs: {torch.cuda.device_count()}, CUDA GPUs available: {torch.cuda.is_available()}', flush=True)

    with time_code('Loading data'):
        if isinstance(args.adata_train_list, list):
            adata_train_list = [read_adata(_) for _ in args.adata_train_list]
        else:
            adata_train_list = [read_adata(args.adata_train_list)]

        print(f"Training on: {adata_train_list}")
        if args.gene_availability is not None:
            var_names = pd.Index(dict.fromkeys(gene for source in adata_train_list for gene in source.var_names))
        else:
            with time_code('HVG selection (Seurat v3)'):
                # Default DEFAULT_N_TOP_GENES HVGs, -1 all genes; with a gene set, the whole set unless 0 < --n_top_genes < its size (_get_cli_genes)
                gene_set_genes = None if args.geneset_path is None else read_gene_set_genes(adata_train_list[0].var_names, args.geneset_path)
                _print_cli_gene_selection(args.n_top_genes, gene_set_genes)
                var_names = _get_cli_genes(adata_train_list, args.n_top_genes, batch_key, gene_set_genes)
                _check_cli_files_have_genes(adata_train_list, var_names)
                if gene_set_genes is not None:
                    print(f"  - The {len(var_names)} genes used (and set as highly_variable) are: {var_names}")
                del gene_set_genes

    if not args.train_only:
        use_first_train = args.adata_valid is None or args.adata_valid == args.adata_train_list[0]
        with time_code("Loading validation data"):
            if use_first_train:
                adata_valid = adata_train_list[0]
                if len(adata_train_list) == 1:
                    print("  - Using same validation data as training data")
                else:
                    print("  - Using same validation data as first training data")
            else:
                adata_valid = read_adata(args.adata_valid)
            # Keep the original PIANO query so the encoder can report missing and extra genes once.
            # With declared panels, counterfactuals require the genes measured in each original batch.
            require_all = args.mode == 'scvi' or (args.plot_counterfactual and args.gene_availability is None)
            shared_genes = validation_genes(adata_valid, var_names, require_all)

    if args.plot_unintegrated:
        with time_code('Original data: PCA & UMAP'):
            if isinstance(adata_valid, ad.AnnData):
                adata_norm = adata_valid.copy()
            else:
                warn("--plot_unintegrated loads all validation genes into memory for normalization")
                adata_norm = ad.AnnData(X=adata_valid.X.tocsr(), var=adata_valid.var.copy())
            sc.pp.normalize_total(adata_norm, target_sum=1e4)
            sc.pp.log1p(adata_norm)
            # Normalize over all observed genes before restricting PCA to the shared columns.
            adata_norm = adata_norm[:, shared_genes].copy()
            max_components = min(adata_norm.shape) - 1
            if max_components < 1:
                raise ValueError("--plot_unintegrated needs at least two cells and two shared genes.")
            sc.pp.pca(adata_norm, n_comps=min(n_pcs_pca, max_components), use_highly_variable=False)
            adata_valid.obsm['X__Original__PCA'] = adata_norm.obsm['X_pca']; del adata_norm
            visualize_embedding(adata_valid, 'X__Original__PCA', compute_neighbors, compute_umap,
                                random_state, umap_labels, outdir)

    if args.gene_availability is None:
        with time_code('Subset data to training genes'):
            # The model trains on all genes it is given, so every training AnnData gets the selected genes, in the same order
            adata_train_list = [select_training_genes(source, var_names) for source in adata_train_list]
            if not args.train_only:
                if use_first_train:
                    adata_valid = adata_train_list[0]
                elif args.mode == 'scvi':
                    adata_valid = select_training_genes(adata_valid, var_names)

    with time_code('Training PIANO model'):
        # piano.model.PIANO in PIANO mode, piano.model.SCVI in scVI mode; settings not given take the CLI's mode defaults
        model_class = SCVI if args.mode == 'scvi' else PIANO
        model = model_class(adata_train_list, **get_model_kwargs(args, memory_mode))
        # A GPU if there is one; else the CPU, where memory_mode is a CPU one (get_usable_memory_mode)
        accelerator = 'auto' if torch.cuda.is_available() else 'cpu'
        # The checkpoint files go to outdir/checkpoints, as before
        model.train(**get_train_kwargs(args), accelerator=accelerator, checkpoint_dir=f'{outdir}/checkpoints')
    model.save(f'{outdir}/model', overwrite=True)
    if args.train_only:
        return

    # The model classes leave numpy's global generator as it was, unseeded; seeded here, the plots below (which shuffle
    # the points with it) are reproducible for a --random_seed
    np.random.seed(args.random_seed)

    # None reuses every training cell. The first file alone is a query when there are several files.
    inference_data = None if (use_first_train and len(adata_train_list) == 1) else adata_valid
    with time_code('Validating PIANO model'):
        with time_code('Sample latent representation'):
            adata_valid.obsm['X__Original__PIANO'] = model.get_latent_representation(inference_data)
        visualize_embedding(adata_valid, 'X__Original__PIANO', compute_neighbors, compute_umap,
                            random_state, umap_labels, outdir, time_umap=True)

    if args.plot_counterfactual:
        with time_code('Counterfactual analysis'):
            with time_code('Compute Counterfactual PIANO UMAPs'):
                # Predictions are in model order even when validation columns are reordered.
                batch_keys = [] if batch_key is None else [batch_key]
                adata_cf = ad.AnnData(
                    X=model.get_counterfactuals(inference_data),
                    obs=adata_valid.obs[np.unique(batch_keys + args.categorical_covariate_keys + args.continuous_covariate_keys + umap_labels)].copy(),  # Copy only unique, relevant columns for dataloader and umap plotting; the .copy() is probably not necessary
                    var=pd.DataFrame(index=model.var_names),
                )
                adata_valid.obsm['X__Counterfactual__PIANO'] = model.get_latent_representation(adata_cf)
                visualize_embedding(adata_valid, 'X__Counterfactual__PIANO', compute_neighbors, compute_umap,
                                    random_state, umap_labels, outdir)
            with time_code('Compute Counterfactual PCA UMAPs'):
                sc.pp.normalize_total(adata_cf, target_sum=1e4)
                sc.pp.log1p(adata_cf)
                sc.pp.pca(adata_cf, n_comps=n_pcs_pca, use_highly_variable=False)  # Avoid using hvg mask
                adata_valid.obsm['X__Counterfactual__PCA'] = adata_cf.obsm['X_pca']; del adata_cf
                visualize_embedding(adata_valid, 'X__Counterfactual__PCA', compute_neighbors, compute_umap,
                                    random_state, umap_labels, outdir)

    # Save integration results
    print(f"Final integrated data: {adata_valid}")
    if args.save_adata:
        with time_code('Saving Anndata'):
            # Save measured columns only. Zero padding belongs to the encoder input.
            adata_valid = select_training_genes(adata_valid, shared_genes)
            if not isinstance(adata_valid, ad.AnnData):
                warn("--save_adata loads selected validation counts into memory for H5AD export")
                adata_valid = adata_valid.to_anndata()
            adata_valid.write_h5ad(f'{outdir}/integration_results/adata_integrated.h5ad')

    if args.scib_benchmarking:
        with time_code('Integration Benchmarking'):
            bm = Benchmarker(
                adata_valid, batch_key=batch_key, label_key=args.celltype if args.celltype is not None else "Group",
                embedding_obsm_keys=[_ for _ in ['X__Original__PCA', 'X__Original__PIANO', 'X__Counterfactual__PCA', 'X__Counterfactual__PIANO'] if _ in adata_valid.obsm],
                pre_integrated_embedding_obsm_key='X__Original__PCA',
                bio_conservation_metrics=BioConservation(isolated_labels=False, nmi_ari_cluster_labels_leiden=True, nmi_ari_cluster_labels_kmeans=False, silhouette_label=False, clisi_knn=False),
                batch_correction_metrics=BatchCorrection(silhouette_batch=False, ilisi_knn=True, kbet_per_label=True, graph_connectivity=False, pcr_comparison=False),
                n_jobs=-1,
            )
            bm.benchmark()
            unscaled_bm_df = bm.get_results(min_max_scale=False).T
            unscaled_bm_df.to_csv(f'{outdir}/integration_results/bm_df.csv')
            print(unscaled_bm_df)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run PIANO pipeline")
    parser.add_argument('--rach2', action='store_true', help="Piano Concerto No. 2 in C minor, Op. 18")

    # Run I/O parameters
    parser.add_argument("--version", type=str, default='0.0', help="Name of run")
    parser.add_argument("--train_only", action="store_true", help="Save the model and skip validation files, inference, and plots")
    parser.add_argument("--adata_train_list", type=str, nargs='+', required=True, help="Path(s) to training data: .h5ad, .zarr, .loom, or .anntile inputs")
    parser.add_argument("--adata_valid", type=str,
                        help="Validation data (.h5ad, .zarr, .loom, or .anntile). Defaults to the first training file. "
                             "PIANO latent inference needs at least one model gene, fills missing genes with zeros, "
                             "and ignores extra genes.")
    parser.add_argument("--outdir", type=str, required=True, help="Path to output directory")
    parser.add_argument("--random_seed", type=int, default=0, help="Random seed")
    parser.add_argument("--memory_mode", type=str, default='GPU', help="Memory mode. Backed requires .anntile inputs. Default = 'GPU'")
    parser.add_argument("--num_workers", type=num_workers_flag, default='auto', help="DataLoader worker processes, 'auto' or a number. 'auto' uses none when training on the CPU or with the data in GPU memory, and on a GPU uses a few with --memory_mode SparseCPU and many CPUs, and about one per CPU with --memory_mode backed. It counts the CPUs this job may use. A number is used as given (above 0 only with a CPU memory mode). Default = 'auto'")
    parser.add_argument("--mode", type=str.lower, choices=MODES, default='piano', help="Train PIANO's model ('piano') or scVI's ('scvi'), in any case. In scVI mode --batch_key is the scVI batch, which is then not listed in --categorical_covariate_keys; without it all cells are one batch, as in scvi-tools. Settings not given take the mode's defaults. Default = 'piano'")
    parser.add_argument("--exact", type=str, choices=['True', 'False'], default='False', help="With --mode scvi: train bit-identically to scvi-tools (True/False); slower (uncompiled, FP32). Default = False")

    # Model parameters
    parser.add_argument("--n_top_genes", type=int, default=None, help="Number of highly variable genes (Seurat v3). Default = None: 4096 HVGs without --geneset_path, and the whole gene set with it. With --geneset_path, a smaller number selects that many HVGs ranked within the gene set (the mean-variance trend is fitted on the gene-set genes only, with --batch_key as batches), which can differ from ranking the whole transcriptome first; a larger number uses the whole set with a warning, and a very small set may have too few variable genes to fit the trend (ValueError). <= 0 uses all genes (or the whole gene set)")
    parser.add_argument("--n_hidden", type=int, default=None, help=f"Number of nodes per hidden layer. Default = {PIANO_DEFAULTS['n_hidden']} (scVI mode: {SCVI_DEFAULTS['n_hidden']})")
    parser.add_argument("--n_layers", type=int, default=None, help=f"Number of hidden layers. Default = {PIANO_DEFAULTS['n_layers']} (scVI mode: {SCVI_DEFAULTS['n_layers']})")
    # A flag and its scvi-tools alias flag set one setting, so each pair is a mutually exclusive group: giving both is
    # argparse's usage error, before any data are read (the flags are passed on unchanged; see given_keywords)
    flag_or_alias = parser.add_mutually_exclusive_group()
    flag_or_alias.add_argument("--latent_size", type=int, default=None, help=f"Number of latent dimensions. Default = {PIANO_DEFAULTS['latent_size']} (scVI mode: {SCVI_DEFAULTS['latent_size']})")
    flag_or_alias.add_argument("--n_latent", type=int, default=None, help="scvi-tools' name of --latent_size, an alias (not with --latent_size)")
    parser.add_argument("--categorical_covariate_keys", type=str, nargs='*', default=[], help="Categorical covariates to regress out")
    parser.add_argument("--continuous_covariate_keys", type=str, nargs='*', default=[], help="Continuous covariates to regress out")
    flag_or_alias = parser.add_mutually_exclusive_group()
    flag_or_alias.add_argument("--distribution", type=str, default=None, help="Distribution for log-likelihood, 'nb' or 'zinb'. Default = 'nb' (scVI mode: 'zinb')")
    flag_or_alias.add_argument("--gene_likelihood", type=str, default=None, help="scvi-tools' name of --distribution, an alias (not with --distribution)")
    parser.add_argument("--parameterization", type=str, default=None, help="PIANO negative binomial parameterization. Default = 'mu-theta'. Use 'ksi-psi' for the previous default.")

    # Training parameters
    parser.add_argument("--stratify_column", type=str, default=None, help="Column for stratified training")
    parser.add_argument("--samples_per_class", type=int, default=None, help="Max samples per stratification class per epoch. Requires --stratify_column")
    # scVI mode's default is scvi_mode.scvi_max_epochs of the number of training cells, described here in words
    parser.add_argument("--max_epochs", type=int, default=None, help=f"Max number of training epochs. Default = {PIANO_DEFAULTS['max_epochs']} (scVI mode: 400 up to 20,000 cells, then fewer in proportion)")
    parser.add_argument("--batch_size", type=int, default=None, help=f"Cells per training minibatch. Default = {PIANO_DEFAULTS['batch_size']} (exact scVI: {EXACT_SCVI_DEFAULTS['batch_size']})")
    flag_or_alias = parser.add_mutually_exclusive_group()
    flag_or_alias.add_argument("--max_kld_weight", type=float, default=None, help=f"Max KLD beta-annealing weight. Default = {PIANO_DEFAULTS['max_kld_weight']} (scVI mode: {SCVI_DEFAULTS['max_kld_weight']})")
    flag_or_alias.add_argument("--max_kl_weight", type=float, default=None, help="scvi-tools' name of --max_kld_weight, an alias (not with --max_kld_weight)")
    flag_or_alias = parser.add_mutually_exclusive_group()
    flag_or_alias.add_argument("--min_kld_weight", type=float, default=None, help="Min KLD beta-annealing weight, the KL weight at the first epoch. Default = 0")
    flag_or_alias.add_argument("--min_kl_weight", type=float, default=None, help="scvi-tools' name of --min_kld_weight, an alias (not with --min_kld_weight)")
    parser.add_argument("--decoder_dropout_rate", type=float, default=0.0, help="Dropout of the decoder's hidden layers, a number in [0, 1) (PIANO mode only). Default = 0.0")
    parser.add_argument("--panel_dropout_rate", type=float, default=0.0,
                        help="Probability of hiding encoder inputs with another panel during training, in [0, 1). "
                             "Requires distinct panels in --gene_availability (PIANO only). Default = 0.0")
    parser.add_argument("--input_dropout_rate", type=float, default=0.0,
                        help="Probability of zeroing each encoder input during training, in [0, 1) (PIANO only). Default = 0.0")
    parser.add_argument("--count_thinning", type=float, nargs=2, metavar=('MIN', 'MAX'),
                        help="Thin integer encoder inputs during PIANO training with independent per-gene retention "
                             "probabilities uniform on [MIN, MAX] (0 < MIN <= MAX <= 1). Off by default.")
    parser.add_argument("--layer_norm", choices=['True', 'False'], default='False',
                        help="Apply layer normalization before batch normalization in encoder and decoder hidden "
                             "layers (PIANO mode only, requires --n_hidden of at least 2). Default = False")
    parser.add_argument("--min_adv_weight", type=float, default=MIN_ADV_WEIGHT, help="Min ADV beta-annealing weight. Default = 0.50")
    parser.add_argument("--max_adv_weight", type=float, default=MAX_ADV_WEIGHT, help="Max ADV beta-annealing weight. Default = 0.50")
    flag_or_alias = parser.add_mutually_exclusive_group()
    flag_or_alias.add_argument("--n_annealing_epochs", type=int, default=None, help=f"Number of epochs for KL (beta) annealing. Default = {PIANO_DEFAULTS['n_annealing_epochs']} (scVI mode: {SCVI_DEFAULTS['n_annealing_epochs']})")
    flag_or_alias.add_argument("--n_epochs_kl_warmup", type=int, default=None, help="scvi-tools' name of --n_annealing_epochs, an alias (not with --n_annealing_epochs)")
    parser.add_argument("--n_adv_annealing_epochs", type=int, default=None, help=f"Number of epochs over which the ADV weight warms up from its min to its max. Default = {PIANO_DEFAULTS['n_adv_annealing_epochs']} (scVI mode has no adversary: an error if given)")
    parser.add_argument("--lr", type=float, default=None, help=f"Learning rate. Default = {PIANO_DEFAULTS['lr']} (scVI mode: {SCVI_DEFAULTS['lr']})")
    parser.add_argument("--weight_decay", type=float, default=None, help=f"Weight decay. Default = {PIANO_DEFAULTS['weight_decay']} (scVI mode: {SCVI_DEFAULTS['weight_decay']})")
    parser.add_argument("--early_stopping", type=str, choices=['True', 'False'], default=None, help=f"Use early stopping (True/False). Default = {PIANO_DEFAULTS['early_stopping']} (scVI mode: {SCVI_DEFAULTS['early_stopping']})")
    flag_or_alias = parser.add_mutually_exclusive_group()
    flag_or_alias.add_argument("--min_delta", type=float, default=None, help=f"Minimum improvement over previous early stopping improvement. Default = {PIANO_DEFAULTS['min_delta']} (scVI mode: {SCVI_DEFAULTS['min_delta']})")
    flag_or_alias.add_argument("--early_stopping_min_delta", type=float, default=None, help="scvi-tools' name of --min_delta, an alias (not with --min_delta)")
    flag_or_alias = parser.add_mutually_exclusive_group()
    flag_or_alias.add_argument("--patience", type=int, default=None, help=f"Max number of epochs before improvement over min_delta. Default = {PIANO_DEFAULTS['patience']} (scVI mode: {SCVI_DEFAULTS['patience']})")
    flag_or_alias.add_argument("--early_stopping_patience", type=int, default=None, help="scvi-tools' name of --patience, an alias (not with --patience)")
    parser.add_argument("--early_stopping_monitor", type=str, choices=list(EARLY_STOPPING_MONITORS), default=None, help="The training loss early stopping monitors, which also picks the final weights (PIANO mode only); --min_delta is in its units. Default = unweighted_loss_train")
    parser.add_argument("--cell_order", help="PIANO only. Path to a .npy permutation of all training rows in input file order")
    parser.add_argument("--checkpoint_epochs", type=int, nargs='+', default=None, help="Save the weights after exactly these numbers of trained epochs (e.g. 50 100) to checkpoints/model_epochs=<N>.pt, and the best epoch's to checkpoints/model_best.pt. The last epoch's weights are always saved to checkpoints/model_last.pt. Default = None")
    parser.add_argument("--show_minibatch_progress", type=str, choices=['True', 'False'], default='False', help="Show a progress bar over each epoch's minibatches, on stderr (True/False); each epoch's losses are printed on one line either way. Default = False")

    parser.add_argument("--adversarial", type=str, choices=['True', 'False'], default=None, help=f"Use adversarial training (True/False). Default = {PIANO_DEFAULTS['adversarial']} (scVI mode: {SCVI_DEFAULTS['adversarial']}, which has no adversary)")
    parser.add_argument("--deterministic", type=str, choices=['True', 'False'], default='False',
                        help="Use deterministic training (True/False). Off by default: deterministic algorithms can "
                             "make training slightly slower, mostly on a GPU without compiling.")
    parser.add_argument("--compile_model", type=str, choices=['True', 'False'], default=None, help="Compile the training step with torch.compile, on a GPU or the CPU (True/False); the CPU needs a C++ compiler such as g++. Default = True (False with --exact True)")

    # Validation parameters
    parser.add_argument("--gene_availability", type=read_gene_availability,
                        help="PIANO only. Requires --batch_key. Use auto to infer measured genes per training file "
                             "or give a JSON file mapping training batches only to measured genes. The encoder "
                             "uses the training union. Separate latent queries always align by gene name.")
    parser.add_argument("--batch_key", type=str, help="Batch key for HVG selection and benchmarking (which needs it), and the model's batch: with --mode piano the first categorical covariate (listing it in --categorical_covariate_keys too is fine), with --mode scvi the scVI batch (without it, all cells are one batch)")
    parser.add_argument("--geneset_path", type=str, default=None, help="Path to a gene set (one gene per line, no header) to select genes from instead of the whole transcriptome: the whole set by default, or --n_top_genes HVGs within it")
    parser.add_argument("--umap_labels", nargs='*', type=str, help="Colors for UMAPs: the obs columns to color them by")

    # Pipeline parameters
    parser.add_argument('--embedding_backend', choices=['auto', 'scanpy', 'piu_mosso'],
                        help='Neighbors and UMAP for CLI plots. Auto uses piu_mosso when installed, otherwise Scanpy.')
    parser.add_argument('--plot_unintegrated', action='store_true', help="Plot UMAPs of PCA of unintegrated gene expression")
    parser.add_argument('--plot_counterfactual', action='store_true', help="Plot UMAPs of PCA of counterfactual (batch-corrected) gene expression")
    parser.add_argument('--n_pcs_pca', type=int, help="Number of PCs to use for PCA (default 50)")
    parser.add_argument('--scib_benchmarking', action='store_true', help="Run integration benchmarking (needs --batch_key)")
    parser.add_argument('--celltype', type=str, help="Cell type column for benchmarking (default Group)")

    # Script parameters
    parser.add_argument('--save_adata', action='store_true', help="Save integrated adata")
    args = parser.parse_args()
    if args.train_only:
        if args.plot_unintegrated or args.plot_counterfactual or args.save_adata or args.scib_benchmarking:
            parser.error("--train_only cannot be combined with plots, --save_adata or --scib_benchmarking")
        output_options = ('adata_valid', 'embedding_backend', 'umap_labels', 'n_pcs_pca', 'celltype')
        ignored = [f'--{name}' for name in output_options if getattr(args, name) is not None]
        if ignored:
            warn(f"--train_only ignores {', '.join(ignored)}")
    elif args.umap_labels is None:
        parser.error("--umap_labels is required unless you pass --train_only")
    if canonical_memory_mode_flag(args.memory_mode) == 'backed':
        paths = list(args.adata_train_list)
        if args.adata_valid and not args.train_only:
            paths.append(args.adata_valid)
        if any(not path.lower().endswith('.anntile') for path in paths):
            parser.error("--memory_mode backed requires .anntile inputs for training and validation. "
                         "Use CPU or SparseCPU for other formats.")
    check_mode_arguments(parser, args)
    check_covariate_key_flags(parser, args)
    check_number_flags(parser, args)
    if args.panel_dropout_rate and args.gene_availability is None:
        parser.error("--panel_dropout_rate needs --gene_availability to identify the training panels")
    check_num_workers_fits_memory_mode(parser, args)
    check_benchmarking_arguments(parser, args)

    if args.rach2:
        args.rach2 = 'Piano Concerto No. 2 in C minor, Op. 18'
        print(f"A Monsieur Sergei Rachmaninoff: {vars(args)}")

    main(args)
