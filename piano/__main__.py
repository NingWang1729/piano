import argparse
import multiprocessing
import os

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from piano import Composer, time_code, highly_variable_genes, read_gene_set_genes, plot_umaps
from piano.utils.io import read_adata
from piano.utils.composer import MODES, PIANO_DEFAULTS, _check_exact_needs_scvi_mode, _check_scvi_batch_key
from piano.utils.preprocessing import DEFAULT_N_TOP_GENES, _uses_hvg_selection, _select_hvgs_within_gene_set, _warn_n_top_genes_above_gene_set
from piano.utils.scvi_mode import SCVI_DEFAULTS
from piano.utils.scanpy_umap import scanpy_umap

# On the CPU, piano's copy of sc.tl.umap: the same UMAP, without umap-learn's ARPACK crash on connected components of
# ~1.66M-2M cells (SCRUM-199)
compute_umap = scanpy_umap
try:
    import rapids_singlecell as rsc
    # sc.pp.pca = rsc.pp.pca  # Can sometimes run out of memory for large datasets if using rsc
    sc.pp.neighbors = rsc.pp.neighbors
    compute_umap = rsc.tl.umap
    print('Using rapids singlecell to speed up pca, neighbors, and umap', flush=True)
except:
    print('Warning: Unable to use rapids singlecell in this environment', flush=True)
np.set_printoptions(precision=3, suppress=True)
torch.set_printoptions(precision=3, sci_mode=False)
sc.settings.n_jobs = -1


def optional_bool(value):
    """A 'True'/'False' command-line string as a bool; None (not given) stays None, so the Composer uses its mode's default."""
    return None if value is None else value == 'True'


def check_mode_arguments(parser, args):
    """
    Stop with a usage error for arguments the mode cannot take, before any data is read: exact without scVI mode, scVI
    mode without --batch_key (the Composer's own checks, which it makes only when created, after loading the data and
    selecting genes), and --plot_counterfactual in scVI mode, which has no counterfactuals yet (it would fail after training).
    """
    try:
        _check_exact_needs_scvi_mode(args.mode, args.exact == 'True')
        if args.mode == 'scvi':
            _check_scvi_batch_key(args.batch_key)
    except ValueError as err:
        parser.error(str(err))
    if args.mode == 'scvi' and args.plot_counterfactual:
        parser.error("--plot_counterfactual is not available in scVI mode, which has no counterfactuals yet: leave it out, or use --mode piano")


def main(args):
    # scib_metrics (an optional extra, built on JAX) is slow to import, so load it only when benchmarking;
    # import it before anything else so that a missing package fails at startup, not after training
    if args.scib_benchmarking:
        from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection

    # Run parameters
    run_name = f'piano_v{args.version}'
    outdir = f'{args.outdir}/piano/{run_name}'
    os.makedirs(f'{outdir}/integration_results', exist_ok=True)
    os.makedirs(f'{outdir}/figures', exist_ok=True)

    # Adjustable parameters
    memory_mode = args.memory_mode  #'GPU'  # Set to 'CPU' if no GPU available
    num_workers = 0 if 'gpu' in memory_mode.lower() else 11  # Set to 0 if using 'GPU' or 'SparseGPU' (in any case), otherwise ~11 workers for 'CPU'
    n_neighbors = 15  # Used for (r)sc.pp.neighbors for UMAP
    random_state = args.random_seed
    n_pcs_pca = args.n_pcs_pca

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
        with time_code('HVG selection (Seurat v3)'):
            if args.geneset_path is None:
                n_top_genes = DEFAULT_N_TOP_GENES if args.n_top_genes is None else args.n_top_genes  # Without a gene set, None means piano's default number of HVGs, in both modes
                if _uses_hvg_selection(n_top_genes):  # Same rule as the Composer in PIANO mode: n_top_genes > 0 selects HVGs
                    print("  - Finding highly variables genes across all training data!")
                    highly_variable_genes(adata_train_list, n_top_genes=n_top_genes, batch_key=batch_key, subset=False)
                else:
                    for adata_train in adata_train_list:
                        adata_train.var['highly_variable'] = True
                    print("  - Using all genes!")
            else:
                gene_set_genes = read_gene_set_genes(adata_train_list[0].var_names, args.geneset_path)  # Same genes and order as the Composer
                _warn_n_top_genes_above_gene_set(args.n_top_genes, len(gene_set_genes))
                # Same rule as the Composer in PIANO mode: None, <= 0 or at least the set size uses the whole set, else HVGs ranked within it
                if not _uses_hvg_selection(args.n_top_genes, len(gene_set_genes)):
                    var_names = gene_set_genes
                else:
                    print(f"  - Finding {args.n_top_genes} highly variable genes within the gene set across all training data!")
                    var_names = _select_hvgs_within_gene_set(adata_train_list, gene_set_genes, args.n_top_genes, batch_key=batch_key)
                print(f"  - The {len(var_names)} genes used (and set as highly_variable) are: {var_names}")
                for _ in adata_train_list:
                    _.var['highly_variable'] = np.isin(_.var_names, var_names)
                del gene_set_genes, var_names
        with time_code("Loading validation data"):
            print("Warning: Validation data using metadata from training data for highly variable genes")
            same_valid_data_as_first_train_data, same_valid_data_as_full_train_data = False, False
            if args.adata_valid == args.adata_train_list[0]:
                same_valid_data_as_first_train_data = True
                if len(args.adata_train_list) == 1:
                    print("  - Using same validation data as training data")
                    same_valid_data_as_full_train_data = True
                else:
                    print("  - Using same validation data as first training data")
            if same_valid_data_as_first_train_data:
                adata_valid = adata_train_list[0]  # Reference to the first training adata
            else:
                adata_valid = read_adata(args.adata_valid)  # Different dataset
                adata_valid.var['highly_variable'] = adata_train_list[0].var['highly_variable']  # Delay subsetting to HVGs until after initial PCA plots, which use the full transcriptome

    if args.plot_unintegrated:
        with time_code('Original data: PCA & UMAP'):
            adata_norm = adata_valid.copy()  # Avoid modifying original data
            sc.pp.normalize_total(adata_norm, target_sum=1e4)
            sc.pp.log1p(adata_norm)
            adata_norm = adata_norm[:, adata_norm.var['highly_variable']].copy()  # Subset to save memory
            sc.pp.pca(adata_norm, n_comps=n_pcs_pca, use_highly_variable=False)  # Avoid using hvg mask
            adata_valid.obsm['X__Original__PCA'] = adata_norm.obsm['X_pca']; del adata_norm
            sc.pp.neighbors(adata_valid, n_neighbors=n_neighbors, n_pcs=n_pcs_pca, use_rep='X__Original__PCA', random_state=random_state)
            compute_umap(adata_valid, random_state=random_state)
            adata_valid.obsm['X__Original__PCA__UMAP'] = adata_valid.obsm['X_umap']; del adata_valid.obsm['X_umap'], adata_valid.uns['umap'], adata_valid.obsp['distances'], adata_valid.obsp['connectivities'], adata_valid.uns['neighbors']
            plot_umaps(adata_valid, umap_labels=umap_labels, outdir=f'{outdir}/figures', umap_key='X__Original__PCA__UMAP')

    with time_code('Subset data to training genes'):
        adata_train_list = [_[:, _.var['highly_variable']].copy() for _ in adata_train_list]
        if same_valid_data_as_first_train_data:
            adata_valid = adata_train_list[0]  # Reference to the first training adata
        else:
            adata_valid = adata_valid[:, adata_valid.var['highly_variable']].copy()

    with time_code('Training PIANO model'):
        pianist = Composer(
            adata_train_list,
            # Composer arguments
            memory_mode=memory_mode,  # Can select from ['GPU', 'SparseGPU', 'CPU', 'SparseCPU'], trading off speed for memory utilization
            compile_model=optional_bool(args.compile_model),  # On a GPU or the CPU; the CPU needs a C++ compiler (e.g. g++)
            categorical_covariate_keys=args.categorical_covariate_keys,
            continuous_covariate_keys=args.continuous_covariate_keys,
            # Mode; settings left as None below (not given on the command line) take the mode's defaults
            mode=args.mode,
            batch_key=batch_key if args.mode == 'scvi' else None,  # PIANO mode treats the batch as any categorical covariate
            exact=(args.exact == 'True'),
            # Gene selection
            n_top_genes=-1,  # Set to -1, as we have already subset to the top highly variable genes above, so we use all remaining genes
            hvg_batch_key=batch_key,
            # Model kwargs
            n_hidden=args.n_hidden,
            n_layers=args.n_layers,
            latent_size=args.latent_size,
            adversarial=optional_bool(args.adversarial),
            distribution=args.distribution,
            parameterization=args.parameterization,
            # Training
            stratify_column=args.stratify_column,
            samples_per_class=args.samples_per_class,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            max_kld_weight=args.max_kld_weight,
            min_adv_weight=args.min_adv_weight,
            max_adv_weight=args.max_adv_weight,
            n_annealing_epochs=args.n_annealing_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_workers=num_workers,
            early_stopping=optional_bool(args.early_stopping),
            min_delta=args.min_delta,
            patience=args.patience,
            checkpoint_epochs=args.checkpoint_epochs,
            deterministic=(args.deterministic == 'True'),  # If using compiled mode, not fully deterministic even if this parameter is set
            random_seed=args.random_seed,  # If using compiled mode, not fully deterministic even if this parameter is set
            run_name=run_name,
            outdir=outdir,
        )
        pianist.run_pipeline()
    pianist.save(f'{outdir}/pianist.pkl')

    with time_code('Validating PIANO model'):
        with time_code('Sample latent representation'):
            adata_valid.obsm['X__Original__PIANO'] = pianist.get_latent_representation(None if same_valid_data_as_full_train_data else adata_valid)
        with time_code('Run UMAP'):
            sc.pp.neighbors(adata_valid, n_neighbors=n_neighbors, n_pcs=pianist.model.latent_size, use_rep='X__Original__PIANO', random_state=random_state)
            compute_umap(adata_valid, random_state=random_state)
            adata_valid.obsm['X__Original__PIANO__UMAP'] = adata_valid.obsm['X_umap']; del adata_valid.obsm['X_umap'], adata_valid.uns['umap'], adata_valid.obsp['distances'], adata_valid.obsp['connectivities'], adata_valid.uns['neighbors']
        plot_umaps(adata_valid, umap_labels=umap_labels, outdir=f'{outdir}/figures', umap_key='X__Original__PIANO__UMAP')

    if args.plot_counterfactual:
        with time_code('Counterfactual analysis'):
            with time_code('Compute Counterfactual PIANO UMAPs'):
                adata_cf = ad.AnnData(
                    X=pianist.get_counterfactual(None if same_valid_data_as_full_train_data else adata_valid),
                    obs=adata_valid.obs[np.unique(args.categorical_covariate_keys + args.continuous_covariate_keys + umap_labels)].copy(),  # Copy only unique, relevant columns for dataloader and umap plotting; the .copy() is probably not necessary
                    var=pd.DataFrame(index=adata_valid.var_names.copy()),  # Do not modify reference to .var; the .copy() is probably not necessary
                )
                adata_valid.obsm['X__Counterfactual__PIANO'] = pianist.get_latent_representation(adata_cf)
                sc.pp.neighbors(adata_valid, n_neighbors=n_neighbors, n_pcs=pianist.model.latent_size, use_rep='X__Counterfactual__PIANO', random_state=random_state)
                compute_umap(adata_valid, random_state=random_state)
                adata_valid.obsm['X__Counterfactual__PIANO__UMAP'] = adata_valid.obsm['X_umap']; del adata_valid.obsm['X_umap'], adata_valid.uns['umap'], adata_valid.obsp['distances'], adata_valid.obsp['connectivities'], adata_valid.uns['neighbors']
                plot_umaps(adata_valid, umap_labels=umap_labels, outdir=f'{outdir}/figures', umap_key='X__Counterfactual__PIANO__UMAP')
            with time_code('Compute Counterfactual PCA UMAPs'):
                sc.pp.normalize_total(adata_cf, target_sum=1e4)
                sc.pp.log1p(adata_cf)
                sc.pp.pca(adata_cf, n_comps=n_pcs_pca, use_highly_variable=False)  # Avoid using hvg mask
                adata_valid.obsm['X__Counterfactual__PCA'] = adata_cf.obsm['X_pca']; del adata_cf
                sc.pp.neighbors(adata_valid, n_neighbors=n_neighbors, n_pcs=n_pcs_pca, use_rep='X__Counterfactual__PCA', random_state=random_state)
                compute_umap(adata_valid, random_state=random_state)
                adata_valid.obsm['X__Counterfactual__PCA__UMAP'] = adata_valid.obsm['X_umap']; del adata_valid.obsm['X_umap'], adata_valid.uns['umap'], adata_valid.obsp['distances'], adata_valid.obsp['connectivities'], adata_valid.uns['neighbors']
                plot_umaps(adata_valid, umap_labels=umap_labels, outdir=f'{outdir}/figures', umap_key='X__Counterfactual__PCA__UMAP')

    # Save integration results
    print(f"Final integrated data: {adata_valid}")
    if args.save_adata:
        with time_code('Saving Anndata'):
            adata_valid.write_h5ad(f'{outdir}/integration_results/adata_integrated.h5ad')

    if args.scib_benchmarking:
        with time_code('Integration Benchmarking'):
            bm = Benchmarker(
                adata_valid, batch_key=batch_key, label_key=args.celltype,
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
    parser.add_argument("--adata_train_list", type=str, nargs='+', help="Path(s) to training data: .h5ad, .zarr or .loom files")
    parser.add_argument("--adata_valid", type=str, help="Path to validation data: a .h5ad, .zarr or .loom file")
    parser.add_argument("--outdir", type=str, help="Path to output directory")
    parser.add_argument("--random_seed", type=int, default=0, help="Random seed")
    parser.add_argument("--memory_mode", type=str, default='GPU', help="Memory mode. Default = 'GPU'")
    parser.add_argument("--mode", type=str.lower, choices=MODES, default='piano', help="Train PIANO's model ('piano') or scVI's ('scvi'), in any case. scVI mode needs --batch_key, the scVI batch, which is then not listed in --categorical_covariate_keys. Settings not given take the mode's defaults. Default = 'piano'")
    parser.add_argument("--exact", type=str, choices=['True', 'False'], default='False', help="With --mode scvi: train bit-identically to scvi-tools (True/False); slower (uncompiled, FP32). Default = False")

    # Model parameters
    parser.add_argument("--n_top_genes", type=int, default=None, help="Number of highly variable genes (Seurat v3). Default = None: 4096 HVGs without --geneset_path, and the whole gene set with it. With --geneset_path, a smaller number selects that many HVGs ranked within the gene set (the mean-variance trend is fitted on the gene-set genes only, with --batch_key as batches), which can differ from ranking the whole transcriptome first; a larger number uses the whole set with a warning, and a very small set may have too few variable genes to fit the trend (ValueError). <= 0 uses all genes (or the whole gene set)")
    parser.add_argument("--n_hidden", type=int, default=None, help=f"Number of nodes per hidden layer. Default = {PIANO_DEFAULTS['n_hidden']} (scVI mode: {SCVI_DEFAULTS['n_hidden']})")
    parser.add_argument("--n_layers", type=int, default=None, help=f"Number of hidden layers. Default = {PIANO_DEFAULTS['n_layers']} (scVI mode: {SCVI_DEFAULTS['n_layers']})")
    parser.add_argument("--latent_size", type=int, default=None, help=f"Number of latent dimensions. Default = {PIANO_DEFAULTS['latent_size']} (scVI mode: {SCVI_DEFAULTS['latent_size']})")
    parser.add_argument("--categorical_covariate_keys", type=str, nargs='*', default=[], help="Categorical covariates to regress out")
    parser.add_argument("--continuous_covariate_keys", type=str, nargs='*', default=[], help="Continuous covariates to regress out")
    parser.add_argument("--distribution", type=str, default='nb', help="Distribution for log-likelihood. Default = 'nb'")
    parser.add_argument("--parameterization", type=str, default='ksi-psi', help="Parameterization for negative binomial. Default = 'ksi-psi'")

    # Training parameters
    parser.add_argument("--stratify_column", type=str, default=None, help="Column for stratified training")
    parser.add_argument("--samples_per_class", type=int, default=None, help="Max samples per stratification class per epoch. Requires --stratify_column")
    # scVI mode's default is scvi_mode.scvi_max_epochs of the number of training cells, described here in words
    parser.add_argument("--max_epochs", type=int, default=None, help=f"Max number of training epochs. Default = {PIANO_DEFAULTS['max_epochs']} (scVI mode: 400 up to 20,000 cells, then fewer in proportion)")
    parser.add_argument("--batch_size", type=int, default=None, help=f"Number of cells per mini-batch update. Default = {PIANO_DEFAULTS['batch_size']} (scVI mode: {SCVI_DEFAULTS['batch_size']})")
    parser.add_argument("--max_kld_weight", type=float, default=None, help=f"Max KLD beta-annealing weight. Default = {PIANO_DEFAULTS['max_kld_weight']} (scVI mode: {SCVI_DEFAULTS['max_kld_weight']})")
    parser.add_argument("--min_adv_weight", type=float, default=0.50, help="Min ADV beta-annealing weight. Default = 0.50")
    parser.add_argument("--max_adv_weight", type=float, default=0.50, help="Max ADV beta-annealing weight. Default = 0.50")
    parser.add_argument("--n_annealing_epochs", type=int, default=None, help=f"Number of epochs for beta annealing. Default = {PIANO_DEFAULTS['n_annealing_epochs']} (scVI mode: {SCVI_DEFAULTS['n_annealing_epochs']})")
    parser.add_argument("--lr", type=float, default=None, help=f"Learning rate. Default = {PIANO_DEFAULTS['lr']} (scVI mode: {SCVI_DEFAULTS['lr']})")
    parser.add_argument("--weight_decay", type=float, default=None, help=f"Weight decay. Default = {PIANO_DEFAULTS['weight_decay']} (scVI mode: {SCVI_DEFAULTS['weight_decay']})")
    parser.add_argument("--early_stopping", type=str, default=None, help=f"Use early stopping (True/False). Default = {PIANO_DEFAULTS['early_stopping']} (scVI mode: {SCVI_DEFAULTS['early_stopping']})")
    parser.add_argument("--min_delta", type=float, default=None, help=f"Minimum improvement over previous early stopping improvement. Default = {PIANO_DEFAULTS['min_delta']} (scVI mode: {SCVI_DEFAULTS['min_delta']})")
    parser.add_argument("--patience", type=int, default=None, help=f"Max number of epochs before improvement over min_delta. Default = {PIANO_DEFAULTS['patience']} (scVI mode: {SCVI_DEFAULTS['patience']})")
    parser.add_argument("--checkpoint_epochs", type=int, nargs='+', default=None, help="Save the weights after exactly these numbers of trained epochs (e.g. 50 100) to checkpoints/model_epochs=<N>.pt, and the best epoch's to checkpoints/model_best.pt. The last epoch's weights are always saved to checkpoints/model_last.pt. Default = None")

    parser.add_argument("--adversarial", type=str, default=None, help=f"Use adversarial training (True/False). Default = {PIANO_DEFAULTS['adversarial']} (scVI mode: {SCVI_DEFAULTS['adversarial']}, which has no adversary)")
    parser.add_argument("--deterministic", type=str, default='False', help="Use deterministic training (True/False). Default = False.")
    parser.add_argument("--compile_model", type=str, default=None, help="Compile the training step with torch.compile, on a GPU or the CPU (True/False); the CPU needs a C++ compiler such as g++. Default = True (False with --exact True)")

    # Validation parameters
    parser.add_argument("--batch_key", type=str, help="Batch key for HVG selection and benchmarking; with --mode scvi also the scVI batch")
    parser.add_argument("--geneset_path", type=str, default=None, help="Path to a gene set (one gene per line, no header) to select genes from instead of the whole transcriptome: the whole set by default, or --n_top_genes HVGs within it")
    parser.add_argument("--umap_labels", nargs='*', type=str, help="Colors for UMAPs")

    # Pipeline parameters
    parser.add_argument('--plot_unintegrated', action='store_true', help="Plot UMAPs of PCA of unintegrated gene expression")
    parser.add_argument('--plot_counterfactual', action='store_true', help="Plot UMAPs of PCA of counterfactual (batch-corrected) gene expression")
    parser.add_argument('--n_pcs_pca', type=int, default=50, help="Number of PCs to use for PCA")
    parser.add_argument('--scib_benchmarking', action='store_true', help="Run integration benchmarking")
    parser.add_argument('--celltype', type=str, default='Group', help="Run integration benchmarking on cell type")

    # Script parameters
    parser.add_argument('--save_adata', action='store_true', help="Save integrated adata")
    args = parser.parse_args()
    check_mode_arguments(parser, args)

    if args.rach2:
        args.rach2 = 'Piano Concerto No. 2 in C minor, Op. 18'
        print(f"A Monsieur Sergei Rachmaninoff: {vars(args)}")

    main(args)
