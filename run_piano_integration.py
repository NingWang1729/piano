"""
Integrate single-cell datasets with PIANO: an example script to copy and edit.

It reads raw counts from .h5ad files, selects highly variable genes, trains piano.model.PIANO (--mode piano) or
piano.model.SCVI (--mode scvi), and writes into --outdir: the trained model (model/), its checkpoints (checkpoints/),
the latent representation of every cell (latents.h5ad, obs and latents without counts), UMAP plots (figures/) and,
with --counterfactual in PIANO mode, every cell's batch-corrected expected counts (counterfactuals.h5ad).
Only the essentials are flags; every other setting is a keyword argument below, to edit in your copy. For every
setting as a flag, and piano's full pipeline (validation data, counterfactual plots, benchmarking), use
`python -m piano --help`.

    python run_piano_integration.py --adata_train_list a.h5ad b.h5ad --outdir results \
        --categorical_covariate_keys batch donor --hvg_batch_key batch
    python run_piano_integration.py --mode scvi --adata_train_list a.h5ad --outdir results --batch_key batch \
        --categorical_covariate_keys donor --hvg_batch_key batch
"""

import argparse
import os

import anndata as ad
import numpy as np

import piano


# The script's steps; the helpers they call follow below, in the order main() calls them
def main():
    args = parse_args()
    # The seed of every model created afterwards; 0 is already the default
    piano.settings.seed = 0

    # Read the data. For data larger than memory, read with backed='r' and pass memory_mode='backed' to the model.
    # .zarr files are read with anndata.read_zarr
    adatas = [ad.read_h5ad(path) for path in args.adata_train_list]
    # Each column once, so a missing one is named once
    columns = list(dict.fromkeys(given_columns(args.batch_key, args.hvg_batch_key) + args.categorical_covariate_keys
                                 + args.umap_labels))
    check_obs_columns(adatas, args.adata_train_list, columns)

    # The script chooses the genes here, before training: the model trains on all genes it is given. Select 4096 highly
    # variable genes jointly across the files, without concatenating them, ranked within the batches of
    # --hvg_batch_key (None: across all cells), and keep only those. Backed files cannot be subset in place: pass
    # subset=False, then give the model the views adata[:, adata.var['highly_variable']]. For a curated gene list, pass
    # genes=piano.utils.read_gene_set_genes(...). For a targeted panel of a few hundred genes, skip this step
    piano.pp.highly_variable_genes(adatas, n_top_genes=4096, batch_key=args.hvg_batch_key, subset=True)

    # Train, and save the model: load it with piano.model.PIANO.load or piano.model.SCVI.load
    os.makedirs(args.outdir, exist_ok=True)
    if args.mode == 'piano':
        model = train_piano(adatas, args.categorical_covariate_keys, args.max_epochs, args.outdir)
    else:
        model = train_scvi(adatas, args.batch_key, args.categorical_covariate_keys, args.max_epochs, args.outdir)
    model.save(f'{args.outdir}/model', overwrite=True)

    # The latent representation of every training cell, in the order of the files
    obsm_key = 'X_PIANO' if args.mode == 'piano' else 'X_scVI'
    latent_adata = build_latents(adatas, model.get_latent_representation(), obsm_key)
    # Latents of other cells with the same genes and obs columns:
    # query_latents = model.get_latent_representation(query_adata)

    # --counterfactual (PIANO mode): every training cell's batch-corrected expected counts, by the model's genes.
    # Opt-in, as they are a dense cells x genes array: about 16 GB for 1M cells x 4096 genes, freed before the UMAP
    if args.counterfactual:
        write_counterfactuals(model, latent_adata.obs, adatas[0].var.loc[model.var_names], args.outdir)

    # For FAISS neighbors and UMAP, use piu_mosso.pp and piu_mosso.tl with the same arguments.
    piano.pp.neighbors(latent_adata, use_rep=obsm_key)
    piano.tl.umap(latent_adata)
    # plot_umaps draws the cells in a random order from numpy's global generator: seeded, the plots are reproducible
    np.random.seed(0)
    piano.pl.plot_umaps(latent_adata, umap_labels=args.umap_labels, outdir=f'{args.outdir}/figures')
    latent_adata.write_h5ad(f'{args.outdir}/latents.h5ad')


def parse_args():
    """
    Return the command line's essentials, with the UMAP labels filled in.

    Stop with a usage error for --batch_key in PIANO mode or also listed as a covariate in scVI mode, for
    --counterfactual in scVI mode, or when there is nothing to color the UMAPs by.
    """
    parser = argparse.ArgumentParser(description="Integrate .h5ad files of raw counts with PIANO or scVI")
    parser.add_argument('--adata_train_list', nargs='+', required=True,
                        help="The .h5ad files to integrate, with the same genes in the same order")
    parser.add_argument('--outdir', required=True, help="The folder the model, latents and plots are written to")
    parser.add_argument('--categorical_covariate_keys', nargs='+', default=[],
                        help="The obs columns of the categorical covariates to integrate over, e.g. batch donor (scVI "
                             "mode: the covariates besides --batch_key)")
    parser.add_argument('--batch_key', default=None,
                        help="scVI mode only: the obs column of scVI's batch (in PIANO mode, the batch is one of "
                             "--categorical_covariate_keys)")
    parser.add_argument('--hvg_batch_key', default=None,
                        help="The obs column within whose batches the script ranks highly variable genes, which it "
                             "selects before training (the model does not select genes). Default: across all cells")
    parser.add_argument('--mode', type=str.lower, choices=['piano', 'scvi'], default='piano',
                        help="Train piano.model.PIANO ('piano', the default) or piano.model.SCVI ('scvi')")
    parser.add_argument('--max_epochs', type=int, default=None,
                        help="Training epochs. Default: the class's, 50 for PIANO and scvi-tools' rule by number of "
                             "cells for SCVI")
    parser.add_argument('--umap_labels', nargs='+', default=None,
                        help="The obs columns to color the UMAPs by. Default: --batch_key and "
                             "--categorical_covariate_keys")
    parser.add_argument('--counterfactual', action='store_true',
                        help="PIANO mode only: also write every cell's batch-corrected expected counts "
                             "(covariates='marginal') to counterfactuals.h5ad, a dense cells x genes array: about "
                             "16 GB for 1M cells x 4096 genes. Continuous covariates are used as given: normalize "
                             "them beforehand")
    args = parser.parse_args()
    if args.mode == 'piano' and args.batch_key is not None:
        parser.error("--batch_key is scVI's batch, for --mode scvi only: in PIANO mode, list the batch in "
                     "--categorical_covariate_keys")
    if args.mode == 'scvi' and args.batch_key in args.categorical_covariate_keys:
        parser.error(f"--batch_key {args.batch_key} is scVI's batch already: leave it out of "
                     "--categorical_covariate_keys")
    if args.mode == 'scvi' and args.counterfactual:
        parser.error("--counterfactual needs --mode piano")
    if args.umap_labels is None:
        # dict.fromkeys drops a column listed twice, keeping the order, so each is plotted once
        args.umap_labels = list(dict.fromkeys(given_columns(args.batch_key) + args.categorical_covariate_keys))
    if not args.umap_labels:
        parser.error("--umap_labels: give the obs columns to color the UMAPs by, or --categorical_covariate_keys (or "
                     "--batch_key in scVI mode)")
    return args


def given_columns(*columns):
    """Return, as a list, the obs columns of the single-column flags that were given (not None)."""
    return [column for column in columns if column is not None]


def check_obs_columns(adatas, paths, columns):
    """Raise a ValueError naming the file and the column unless every file's obs has every column."""
    # Checked before training, which would otherwise end in a KeyError at the plots
    for path, adata in zip(paths, adatas):
        missing = [column for column in columns if column not in adata.obs]
        if missing:
            raise ValueError(f"{path} lacks obs columns {', '.join(missing)}: check --batch_key, "
                             "--categorical_covariate_keys, --umap_labels and --hvg_batch_key")


def train_piano(adatas, covariate_keys, max_epochs, outdir):
    """Return a piano.model.PIANO model trained on adatas."""
    # Each keyword is written at the class's default, to edit here; scvi-tools' names (n_latent, ...) are aliases
    model = piano.model.PIANO(
        adatas,
        # PIANO treats every categorical covariate alike, the batch included: each goes to the decoder, and an
        # adversary predicts each from the latents with a binary cross-entropy loss on its one-hot columns. The
        # encoder gets that loss's gradient reversed, so it learns latents the adversary cannot predict them from.
        categorical_covariate_keys=covariate_keys,  # e.g. ['batch', 'donor']
        continuous_covariate_keys=[],  # Numeric obs columns to regress out, e.g. ['percent_mito']
        n_layers=3,  # 3 hidden layers of 256 units; 4 x 512 is recommended for large datasets such as whole brains
        n_hidden=256,
        latent_size=32,
        distribution='nb',  # Or 'zinb'
        parameterization='mu-theta',  # Or 'ksi-psi'
        adversarial=True,
        decoder_dropout_rate=0.0,
        count_thinning=None,  # For integer counts, try (0.25, 1.0) to thin the encoder input during training
        input_dropout_rate=0.0,  # Set to 0.1 to hide each input gene with probability 0.1 during training
        layer_norm=False,  # Set to True for layer normalization before batch normalization
        memory_mode=None,  # None: 'GPU' on a GPU, 'CPU' on the CPU; 'SparseGPU' or 'SparseCPU' hold less in memory
        num_workers=0,  # Data loading workers, for the CPU memory modes only
        compile_model=None,  # None compiles the training step; on the CPU this needs a C++ compiler such as g++
        matmul_precision='high',  # TF32 on Ampere and newer GPUs; 'highest' for FP32
    )
    model.train(
        max_epochs=max_epochs,
        batch_size=512,
        early_stopping=False,
        checkpoint_dir=f'{outdir}/checkpoints',  # The last epoch's weights and the final model's
        plan_kwargs={
            'lr': 2e-4,
            'weight_decay': 0.0,
            'max_kld_weight': 1.0,
            'n_annealing_epochs': 400,
            # The adversary's weight, which can warm up from min_adv_weight over n_adv_annealing_epochs
            'min_adv_weight': 0.5,
            'max_adv_weight': 0.5,
            'n_adv_annealing_epochs': 200,
        },
    )
    return model


def train_scvi(adatas, batch_key, covariate_keys, max_epochs, outdir):
    """Return a piano.model.SCVI model trained on adatas."""
    # The keywords below are piano.model.SCVI's defaults: scvi-tools' own, but for the network. python -m piano
    # --mode scvi trains with dispersion='gene-batch', matmul_precision='high' and batch_size=512 instead
    model = piano.model.SCVI(
        adatas,
        batch_key=batch_key,  # The scVI batch; None: all cells in one batch
        categorical_covariate_keys=covariate_keys,  # Other categorical covariates, e.g. ['donor']
        continuous_covariate_keys=[],
        # 3 x 256 with 32 latent dimensions, the class's default network: scvi-tools' own (1 x 128, 10 latent
        # dimensions) is too small to integrate single-cell atlases; 4 x 512 is recommended for large datasets
        n_layers=3,
        n_hidden=256,
        latent_size=32,
        distribution='zinb',  # Or 'nb'
        dispersion='gene',  # One inverse dispersion per gene; 'gene-batch': per gene and batch
        exact=False,  # True trains bit-identically to scvi-tools 1.4.2 (one input file; uncompiled, FP32; slower)
        memory_mode=None,
        num_workers=0,
        compile_model=None,
        matmul_precision='highest',
    )
    model.train(
        max_epochs=max_epochs,
        batch_size=128,
        early_stopping=False,
        checkpoint_dir=f'{outdir}/checkpoints',
        plan_kwargs={
            'lr': 1e-3,
            'weight_decay': 1e-6,
            'max_kld_weight': 1.0,
            'n_annealing_epochs': 400,
        },
    )
    return model


def build_latents(adatas, latents, obsm_key):
    """Return an AnnData of every training cell's obs, without counts, holding latents in obsm[obsm_key]."""
    # anndata.concat of obs-only AnnDatas joins the files' obs (categories included) without copying counts; it grows
    # with the number of cells only. Barcodes repeated across files are made unique
    latent_adata = ad.concat([ad.AnnData(obs=adata.obs) for adata in adatas])
    latent_adata.obs_names_make_unique()
    latent_adata.obsm[obsm_key] = latents
    return latent_adata


def write_counterfactuals(model, obs, var, outdir):
    """Write every training cell's batch-corrected expected counts to counterfactuals.h5ad, in its layer 'marginal'."""
    # Each cell's expected counts, in the order of the files, decoded from its latents with covariates='marginal', which
    # averages each categorical covariate over its labels. Continuous covariates are used as given: normalize them
    # beforehand. A dict sets the covariates it names for every cell and keeps each cell's own others (name its layer
    # yourself: a label such as 'L2/3 IT' cannot name an h5ad layer):
    # counts = model.get_counterfactuals(covariates={'batch': 'a'})
    counterfactuals = ad.AnnData(obs=obs, var=var, layers={'marginal': model.get_counterfactuals(covariates='marginal')})
    counterfactuals.write_h5ad(f'{outdir}/counterfactuals.h5ad')


if __name__ == '__main__':
    main()
