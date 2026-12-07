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

Training plans: how a Composer trains its model, one class per recipe, chosen by the Composer's mode (MODE_PRESETS in
piano.utils.composer). A plan provides

- defaults(exact): the settings a Composer of this mode takes when they are left as None (exact: exact scVI mode);
- check_settings(params): check the settings at creation, before any data work (raise for those the plan cannot honour,
  or warn for those without effect; params: the Composer's arguments by name);
- canonicalize_train_size(train_size): the training fraction of the plan's split (the Composer's train_size) in its
  standard form, or raise for one the plan cannot honour (at creation and in Composer.configure_training);
- count_training_cells(n_cells, train_size, batch_size, drop_last): how many of the n_cells training cells an epoch
  draws from;
- check_last_training_batch(n_cells, train_size, batch_size, drop_last): raise if the plan's split leaves a last
  training minibatch it cannot train on (at creation and in Composer.configure_training);
- check_validation_cells(n_cells, train_size, batch_size, drop_last, early_stopping, checkpoint_epochs): raise if these
  settings need validation cells that the plan's split of n_cells cells cannot give (at creation and in
  Composer.configure_training);
- check_n_adv_annealing_epochs(n_adv_annealing_epochs): raise for an adversary warm-up length the plan cannot apply (at
  creation and in Composer.configure_training);
- train(composer, early_stopping_metric): train the Composer's model (called by Composer.train).

Plans hold no state: their methods are static and read the Composer's settings and data, which the Composer keeps. So a
Composer stores only its mode, from which it looks its plan up, and a Composer pickle holds no plan: pickles stay small,
need no new unpickling allowlist entry, and pickles of earlier versions load as before. Data and inference rules (the
categorical covariates, the encoding of categories, inference) stay in the Composer, and inference never calls a plan.
The plans call the Composer's helpers (checkpoints, loaders, printing) through the Composer instance, also those whose
bodies are here (composer._initialize_training(), composer._get_warmup(), composer._train_scvi(),
composer._scvi_optimizer()): callers and tests replace or patch these Composer attributes, so the round trip must stay.
The plans' private helpers back those thin Composer methods and are not part of the contract.
"""

import copy
import inspect
import math
import time
import warnings
from contextlib import contextmanager

import numpy as np
import torch
from torch.cuda import nvtx
from torch.utils.data import DataLoader
from tqdm import tqdm

from piano.utils.scvi_mode import (
    EXACT_SCVI_DEFAULTS, SCVI_ADAM_EPS, SCVI_DEFAULTS, SCVI_TRAIN_FRACTION, ScviEarlyStopping, scvi_kl_weight,
    scvi_split, scvi_split_sizes,
)

# Composer settings in PIANO mode when left as None (their signature default); scVI mode's are scvi_mode.SCVI_DEFAULTS
PIANO_DEFAULTS = {
    # 3 hidden layers of 256 units; for larger datasets such as whole-brain integrations, 4 x 512 is recommended
    'n_hidden': 256,
    'n_layers': 3,
    'latent_size': 32,
    'adversarial': True,
    'max_epochs': 50,
    'batch_size': 512,
    'lr': 2e-4,
    'weight_decay': 0.0,
    # scVI's KL schedule: annealed to 1.0 over 400 epochs, fixed rather than max_epochs, so training longer or shorter
    # keeps the schedule. Up to epoch 200 it gives the same weights as 0.5 over 200 epochs when min_kld_weight is 0
    'max_kld_weight': 1.0,
    'n_annealing_epochs': 400,
    # The adversary's warm-up (when min_adv_weight is below max_adv_weight), fixed as the KL's and kept at its earlier 200
    'n_adv_annealing_epochs': 200,
    'drop_last': True,
    'early_stopping': False,
    'min_delta': 1.0,
    'patience': 5,
    'matmul_precision': 'high',
}
# Settings that have no meaning in scVI mode, which uses scVI's own values: they must keep their signature default
SCVI_MODE_FIXED_SETTINGS = (
    'batchnorm_eps', 'batchnorm_momentum', 'epsilon', 'min_adv_weight', 'max_adv_weight', 'decoder_dropout_rate',
)


class PianoTrainingPlan:
    """
    PIANO's training: AdamW, KL and adversary weights warmed up every minibatch (_get_warmup), the best epoch by the
    training loss as the final model, and PIANO's early stopping on that loss. _initialize_training and _get_warmup back
    the Composer's thin methods of the same names and are not part of the contract.
    """

    @staticmethod
    def defaults(exact):
        """PIANO_DEFAULTS (exact applies only to scVI mode)."""
        return PIANO_DEFAULTS

    @staticmethod
    def check_settings(params):
        """
        Raise for a dispersion other than the default or a train_size, which PIANO mode cannot apply, and warn that
        batch_key is unused in PIANO mode, where every categorical covariate is treated alike.
        """
        # Compared as text in any case, so scVI mode's other dispersions get this error too, not scVI mode's
        if str(params['dispersion']).lower() != 'gene-batch':
            raise ValueError(
                "dispersion is for mode='scvi'; PIANO's model has its own inverse dispersion: leave dispersion at its "
                "default ('gene-batch') or set mode='scvi'"
            )
        PianoTrainingPlan.canonicalize_train_size(params['train_size'])
        # stacklevel=4 points the warning at the user's Composer(...): user -> Composer.__init__ -> _init_mode -> this
        if params['batch_key'] is not None:
            warnings.warn(
                "batch_key has no effect in mode='piano', which treats every categorical covariate alike: list the batch in "
                "categorical_covariate_keys (batch_key is for mode='scvi')",
                UserWarning, stacklevel=4,
            )

    @staticmethod
    def check_n_adv_annealing_epochs(n_adv_annealing_epochs):
        """Raise for a negative adversary warm-up length; 0 means no warm-up (maximum adversary weight from the start)."""
        # Imported here, as piano.utils.composer imports this module
        from piano.utils.composer import Composer
        Composer._check_annealing_epochs('n_adv_annealing_epochs', n_adv_annealing_epochs)

    @staticmethod
    def canonicalize_train_size(train_size):
        """None, the only train_size: PIANO mode trains on all cells, so any other value raises a ValueError."""
        if train_size is not None:
            raise ValueError(
                f"train_size is for mode='scvi': PIANO mode trains on all cells and holds none out for validation, so "
                f"it cannot take train_size={train_size!r}: leave train_size as None or set mode='scvi'"
            )
        return None

    @staticmethod
    def count_training_cells(n_cells, train_size, batch_size, drop_last):
        """All cells train: PIANO mode keeps none for validation."""
        return n_cells

    @staticmethod
    def check_last_training_batch(n_cells, train_size, batch_size, drop_last):
        """Nothing to check: PIANO mode has no split."""

    @staticmethod
    def check_validation_cells(n_cells, train_size, batch_size, drop_last, early_stopping, checkpoint_epochs):
        """Nothing to check: PIANO mode scores no validation cells."""

    @staticmethod
    def train(composer, early_stopping_metric):
        """Train the Composer's model for up to max_epochs epochs, keeping the best epoch's weights (Composer.train)."""
        # Check the metric before any training, checkpoint or NVTX range
        early_stopping_metric = composer._canonicalize_early_stopping_metric(early_stopping_metric)

        nvtx.range_push(f"Train model")

        # Through the Composer instance, which callers may patch (see the module docstring), as the calls below
        optimizer, n_batches, n_samples = composer._initialize_training()
        compiled_train_step = composer._compile_train_step()
        prev_loss = torch.tensor(torch.inf, dtype=torch.float32, device=composer.device)
        n_epochs_no_improvement = torch.zeros((), dtype=torch.float32, device=composer.device)

        nvtx.range_push(f"Train epoch {0}")
        epoch_losses = {k: torch.zeros((), dtype=torch.float32, device=composer.device) for k in composer.LOSS_KEYS}
        kld_weight_ = torch.zeros((), dtype=torch.float32, device=composer.device)
        adv_weight_ = torch.zeros((), dtype=torch.float32, device=composer.device)
        best_epoch, best_loss, best_model_weights = 0, torch.tensor(torch.inf, dtype=torch.float32, device=composer.device), None
        for epoch_idx in range(composer.max_epochs):
            epoch_start = time.perf_counter()
            nvtx.range_push("Reset initial epoch losses")
            for _ in epoch_losses.values():
                _.zero_()
            nvtx.range_pop()  # "Reset initial epoch losses"

            nvtx.range_push(f"Train mini-batch {0}")
            nvtx.range_push(f"Load first mini-batch")
            for batch_idx, batch in tqdm(
                enumerate(composer.train_adata_loader),
                desc=f"{composer._get_epoch_label(epoch_idx)}: ", unit="batch",
                total=len(composer.train_adata_loader), disable=not composer._show_progress_bar,
            ):
                batch = batch.to(device=composer.device, non_blocking=True) # For non-GPU memory modes
                nvtx.range_pop()  # "Load first mini-batch"; "Load next mini-batch"

                # Train one epoch
                kld_weight_.fill_(composer._get_warmup(epoch_idx, batch_idx, n_batches, composer.min_kld_weight, composer.max_kld_weight, composer.n_annealing_epochs))
                adv_weight_.fill_(composer._get_warmup(epoch_idx, batch_idx, n_batches, composer.min_adv_weight, composer.max_adv_weight, composer.n_adv_annealing_epochs))
                losses_dict = compiled_train_step(composer.model, optimizer, batch, kld_weight=kld_weight_, adv_weight=adv_weight_)

                # Track loss after .backward() is called for graph to be already detached
                nvtx.range_push(f"Save mini-batch {batch_idx} losses")
                for _ in losses_dict:
                    epoch_losses[_] += losses_dict[_]
                nvtx.range_pop()  # "Save mini-batch {batch_idx} losses"

                # Batch range pop/push
                nvtx.range_pop()  # "Train mini-batch {0}"; "Train mini-batch {batch_idx + 1}"
                nvtx.range_push(f"Train mini-batch {batch_idx + 1}")
                nvtx.range_push(f"Load next mini-batch")
            # Scale every key epoch_losses was built from, not only the keys the last mini-batch returned
            for k in composer.LOSS_KEYS:
                epoch_losses[k] /= n_samples
            nvtx.range_pop()  # Clear "Load next mini-batch"
            nvtx.range_pop()  # Clear "Train mini-batch {batch_idx + 1}"

            composer._print_epoch_losses(epoch_losses, kld_weight_, adv_weight_)
            composer._write_epoch_line(epoch_idx, composer._format_epoch_losses(epoch_losses, kld_weight_, adv_weight_),
                                       epoch_start)
            composer._save_model_checkpoint(epoch_idx)
            if epoch_losses[early_stopping_metric] < best_loss:
                best_epoch = epoch_idx
                best_loss.fill_(epoch_losses[early_stopping_metric])
                best_model_weights = copy.deepcopy(composer.model.state_dict())
            nvtx.range_pop()  # "Train epoch {0}"; "Train epoch {epoch_idx + 1}"

            if composer._early_stopping(n_epochs_no_improvement, epoch_losses[early_stopping_metric], prev_loss):
                break
            nvtx.range_push(f"Train epoch {epoch_idx + 1}")
        nvtx.range_pop()  # Extra "Train epoch {epoch_idx + 1}"
        # The last epoch's weights first: the final model below is the best epoch, which can be an earlier one
        composer._save_last_model(epoch_idx)
        # stacklevel=4 points the warning at the user's train(): user -> Composer.train -> PianoTrainingPlan.train -> helper
        composer._warn_unsaved_checkpoint_epochs(n_epochs_trained=epoch_idx + 1, stacklevel=4)
        composer._save_trained_model(best_model_weights, best_epoch=best_epoch)
        composer.best_epoch = best_epoch + 1
        composer._save_best_model(best_model_weights)

        nvtx.range_pop()  # "Train model"

        return composer.model

    @staticmethod
    def _initialize_training(composer):
        """
        Build the training loader and the optimizer (AdamW) and save the initial weights if asked; return the optimizer
        and the batches and cells per epoch (Composer._initialize_training). Prepares the data and the model first if
        needed.
        """
        # Here, not in train: tests call composer._initialize_training() directly
        composer._prepare_for_training()

        nvtx.range_push("Initialize training")

        composer._make_checkpoint_dir()

        # Prepare dataloaders
        nvtx.range_push("Prepare Dataloaders")
        seed_worker, dataloader_generator = composer.set_determinism()
        # num_workers is 0 in GPU memory modes: _check_num_workers refuses anything else at Composer creation
        composer.train_adata_loader = DataLoader(
            composer.train_adataset, batch_size=None, num_workers=composer.num_workers,
            sampler=composer._get_sampler(composer.train_adataset, batch_size=composer.batch_size, samples_per_class=composer.samples_per_class, shuffle=composer.shuffle, drop_last=composer.drop_last, memory_mode=composer.memory_mode),
            worker_init_fn=seed_worker,
            generator=dataloader_generator,
            persistent_workers = composer.num_workers > 0,
            pin_memory=(composer.memory_mode not in ('GPU', 'SparseGPU')),  # speeds up host to device copy
        )
        # Batches and cells per epoch as the sampler draws them; with stratified sampling, an epoch has fewer than all cells
        sampler = composer.train_adata_loader.sampler
        n_batches = len(sampler)
        n_samples = n_batches * composer.batch_size if composer.drop_last else sampler.total_samples
        nvtx.range_pop()  # "Prepare Dataloaders"

        nvtx.range_push("Prepare optimizer")
        print(f'Training started using device={composer.device} and memory_mode={composer.memory_mode} with up to {composer.max_epochs} epochs and random seed {composer.random_seed} for run version: {composer.run_name}', flush=True)
        optimizer = torch.optim.AdamW(composer.model.parameters(), lr=composer.lr, weight_decay=composer.weight_decay)
        composer.model = composer.model.to(device=composer.device)
        composer.model.train()  # Set to training mode, as opposed to .eval()
        nvtx.range_pop()  # "Prepare optimizer"

        composer._save_initial_weights()

        nvtx.range_pop()  # "Initialize training"

        return optimizer, n_batches, n_samples

    @staticmethod
    def _get_warmup(epoch, batch_idx=0, n_batches=1, min_weight=0, max_weight=1.0, n_annealing_epochs=400):
        """The KL or adversary weight at a minibatch of an epoch (Composer._get_warmup)."""
        # Without annealing epochs, use max_weight from the start
        if n_annealing_epochs == 0:
            return max_weight
        training_progress = epoch + (batch_idx / n_batches)

        # Use a linear beta-annealing schedule, holding max_weight once annealing is done (training may run longer)
        annealed_fraction = min(training_progress / n_annealing_epochs, 1.0)
        return min_weight + annealed_fraction * (max_weight - min_weight)


class ScviTrainingPlan:
    """
    scVI's training, as scvi-tools' SCVI.train: scVI's split into training and validation cells, the KL weight of each
    epoch, Adam with scVI's epsilon, the validation ELBO, scVI's early stopping, the last epoch's weights and the history
    of each epoch's metrics. In exact scVI mode, training goes on from the random state of building the model and runs with
    scvi-tools' backend settings, bit-identically to scvi-tools. _train_epochs and _build_optimizer back the Composer's
    thin methods _train_scvi and _scvi_optimizer; they and the other private helpers are not part of the contract.
    """

    @staticmethod
    def defaults(exact):
        """SCVI_DEFAULTS, or EXACT_SCVI_DEFAULTS in exact scVI mode."""
        return EXACT_SCVI_DEFAULTS if exact else SCVI_DEFAULTS

    @staticmethod
    def check_settings(params):
        """
        Raise for settings that cannot apply in scVI mode, before any data work: ValueError for those without a meaning
        in scVI's model or training, NotImplementedError for those scVI mode could support later.
        """
        # Imported here, as piano.utils.composer imports this module
        from piano.utils.composer import Composer
        batch_key = params['batch_key']
        # batch_key=None (one batch for all cells) is never a column name, so it is never listed twice
        if batch_key is not None and batch_key in (params['categorical_covariate_keys'] or []):
            raise ValueError(
                f"batch_key '{batch_key}' is also in categorical_covariate_keys: in scVI mode it is the batch, so list only "
                "the other categorical covariates there"
            )
        if params['adversarial']:
            raise ValueError("scVI mode has no adversarial training: leave adversarial as None or set it to False")
        ScviTrainingPlan.check_n_adv_annealing_epochs(params['n_adv_annealing_epochs'])
        # The value alone, before any data work; the split's checks need the cell count (Composer._init_training_config)
        ScviTrainingPlan.canonicalize_train_size(params['train_size'])
        if str(params['parameterization']).lower() != 'ksi-psi':
            raise ValueError(
                "parameterization chooses PIANO's NB parameterization; scVI mode uses scVI's: leave parameterization at its default"
            )
        # Raises for a dispersion EtudeSCVI does not have, before any data work
        Composer._canonical_dispersion(params['dispersion'])
        if params['sparse_continuous_covariate_keys']:
            raise NotImplementedError("scVI mode does not support sparse_continuous_covariate_keys yet: leave it as None")
        if params['stratify_column'] is not None or params['samples_per_class'] is not None:
            raise NotImplementedError("scVI mode does not support stratified sampling yet: leave stratify_column and samples_per_class as None")
        defaults = inspect.signature(Composer.__init__).parameters
        for key in SCVI_MODE_FIXED_SETTINGS:
            if params[key] != defaults[key].default:
                raise ValueError(f"{key} has no meaning in scVI mode, which uses scVI's own values: leave it at its default")

    @staticmethod
    def check_n_adv_annealing_epochs(n_adv_annealing_epochs):
        """Raise for any adversary warm-up length but None: scVI mode has no adversary."""
        if n_adv_annealing_epochs is not None:
            raise ValueError(
                "scVI mode has no adversary, so no adversary warm-up: leave n_adv_annealing_epochs as None"
            )

    @staticmethod
    def canonicalize_train_size(train_size):
        """
        scVI's training fraction as a Python float, or None (scVI's default split), raising a ValueError for anything
        but None or a finite number above 0 and at most 1. Only int, float and numpy integer and floating scalars count
        as numbers: bools (also numpy's) are refused, unlike in scvi-tools, which reads True as 1.0 (and 0 or False as
        None, '0.8' as 0.8), and so are other number types (e.g. fractions.Fraction), which a Composer pickle could not
        load. The float keeps the split's arithmetic that of scvi-tools (np.float32(0.8) trains on 161 of 200 cells).
        """
        if train_size is None:
            return None
        # bool is a subclass of int; np.bool_ is not a numpy integer
        is_number = isinstance(train_size, (int, float, np.integer, np.floating)) and not isinstance(train_size, bool)
        # NaN fails the comparison too
        if not is_number or not 0 < train_size <= 1:
            raise ValueError(
                f"train_size must be None (scVI's default split, {SCVI_TRAIN_FRACTION:.0%} of the cells for training) "
                f"or a number above 0 and at most 1, not {train_size!r}"
            )
        return float(train_size)

    @staticmethod
    def count_training_cells(n_cells, train_size, batch_size, drop_last):
        """The training cells of scVI's split."""
        return scvi_split_sizes(n_cells, train_size, batch_size, drop_last)[0]

    @staticmethod
    def check_last_training_batch(n_cells, train_size, batch_size, drop_last):
        """
        Raise if, without drop_last, the last training minibatch of scVI's split holds 1 cell, which batch normalization
        cannot train on (scvi-tools fails in its first training step there). Only an explicit train_size can leave one:
        the default split moves such a minibatch to the validation cells.
        """
        n_train = scvi_split_sizes(n_cells, train_size, batch_size, drop_last)[0]
        if not drop_last and n_train % batch_size == 1:
            raise ValueError(
                f"{ScviTrainingPlan._describe_train_size(train_size)} of {n_cells} cells gives {n_train} training "
                f"cells, whose last minibatch of batch_size={batch_size} holds 1 cell, which batch normalization "
                "cannot train on: change train_size or batch_size (or set drop_last=True)"
            )

    @staticmethod
    def check_validation_cells(n_cells, train_size, batch_size, drop_last, early_stopping, checkpoint_epochs):
        """Raise if early stopping or checkpoint_epochs in scVI mode would have no validation cells to score."""
        has_validation_cells = scvi_split_sizes(n_cells, train_size, batch_size, drop_last)[1] > 0
        split = f"scVI's split of {n_cells} cells with {ScviTrainingPlan._describe_train_size(train_size)}"
        if early_stopping and not has_validation_cells:
            raise ValueError(
                f"early_stopping in scVI mode scores the validation cells, but {split} leaves none: set "
                "early_stopping=False, lower train_size or train on more cells"
            )
        if checkpoint_epochs is not None and not has_validation_cells:
            raise ValueError(
                f"checkpoint_epochs in scVI mode scores the validation cells every epoch to find the best epoch "
                f"(model_best.pt), but {split} leaves none: set checkpoint_epochs=None, lower train_size or train on "
                "more cells"
            )

    @staticmethod
    def _describe_train_size(train_size):
        """train_size as error messages show it: 'train_size=0.8', or 'train_size=None (90%)' for the default split."""
        if train_size is None:
            return f"train_size=None ({SCVI_TRAIN_FRACTION:.0%})"
        return f"train_size={train_size}"

    @staticmethod
    def train(composer, early_stopping_metric):
        """
        Train in scVI mode (Composer.train), in exact scVI mode from the random state of building the model and with
        scvi-tools' backend settings.
        """
        if early_stopping_metric != 'ref':
            raise ValueError(
                "early_stopping_metric cannot be chosen in scVI mode, whose early stopping monitors the validation ELBO, "
                "as scVI's: leave it at its default"
            )
        # Before _exact_random_state below, which starts from the random state of building the model
        composer._prepare_for_training()
        # Through the Composer instance, which callers may patch (see the module docstring)
        if composer.exact:
            with ScviTrainingPlan._exact_random_state(composer), composer._scvi_tools_backend_settings():
                return composer._train_scvi()
        return composer._train_scvi()

    @staticmethod
    def _format_epoch_losses(metrics, kld_weight):
        """
        scVI mode's epoch losses (the training reconstruction loss and KL divergence) and KL weight, as both the
        Composer's printed line and the model classes' line show them.
        """
        return (f"Reconstruction: {metrics['reconstruction_loss_train']:.3f}, KL: {metrics['kl_local_train']:.3f}, "
                f"KLD weight: {kld_weight:.6f}")

    @staticmethod
    def _train_epochs(composer):
        """
        Train as scvi-tools' SCVI.train: on the training cells of scVI's split, with scVI's optimizer and the KL weight of
        each epoch (scvi_kl_weight), and with early_stopping, score the validation set after each epoch and stop as
        scVI's early stopping does (scvi_mode.ScviEarlyStopping). Keeps the last epoch's weights, as scVI does. With
        checkpoint_epochs, also score the validation set every epoch and save the lowest validation ELBO's weights to
        model_best.pt. Each epoch's metrics, computed as scvi-tools' (scvi_mode.ScviEpochMetrics), go to composer.history.
        """
        composer.best_epoch = None  # Known only when the validation ELBO is scored
        composer.history = {}
        nvtx.range_push("Train model (scVI mode)")
        optimizer, train_loader, validation_loader = ScviTrainingPlan._initialize_training(composer)
        # dynamic=False: one compiled graph per minibatch shape (full and the last partial batch), both kept after epoch 0
        compiled_train_step = composer._compile_train_step(training_metric='loss', dynamic=False)
        kld_weight = torch.zeros((), dtype=torch.float32, device=composer.device)
        early_stopping = ScviEarlyStopping(composer.min_delta, composer.patience)
        # With checkpoint_epochs, the epoch of the lowest validation ELBO is kept for model_best.pt (no min_delta)
        lowest_validation_elbo, best_model_weights = math.inf, None
        for epoch_idx in range(composer.max_epochs):
            epoch_start = time.perf_counter()
            kld_weight.fill_(scvi_kl_weight(epoch_idx, composer.n_annealing_epochs, composer.min_kld_weight, composer.max_kld_weight))
            # Through the Composer instance, which callers may patch (see the module docstring)
            metrics = composer._train_scvi_epoch(compiled_train_step, optimizer, train_loader, kld_weight, epoch_idx)
            fields = ScviTrainingPlan._format_epoch_losses(metrics, kld_weight)
            composer._save_model_checkpoint(epoch_idx)
            if not composer.early_stopping and composer.checkpoint_epochs is None:
                composer._record_history(metrics)
                print(f"Epoch {epoch_idx} {fields}", flush=True)
                # The model classes' line adds the training loss, which the Composer's line leaves out
                composer._write_epoch_line(epoch_idx, f"Loss: {metrics['train_loss']:.3f}, {fields}", epoch_start)
                continue

            # Without early stopping the validation set is scored only to find the best epoch, so it must not use up the
            # random numbers training draws (the posterior samples), or turning checkpoint_epochs on would change training.
            # With early stopping it draws them, as scVI's validation does
            metrics |= composer._scvi_validation_metrics(validation_loader, kld_weight, keep_random_state=not composer.early_stopping)
            composer._record_history(metrics)
            validation_elbo = metrics['elbo_validation']
            fields += f", Validation ELBO: {validation_elbo:.3f}"
            print(f"Epoch {epoch_idx} {fields}", flush=True)
            composer._write_epoch_line(epoch_idx, f"Loss: {metrics['train_loss']:.3f}, {fields}", epoch_start)
            if composer.checkpoint_epochs is not None and validation_elbo < lowest_validation_elbo:
                lowest_validation_elbo, composer.best_epoch = validation_elbo, epoch_idx + 1
                best_model_weights = copy.deepcopy(composer.model.state_dict())
            if composer.early_stopping:
                early_stopping.record(validation_elbo)
            if composer.early_stopping and early_stopping.should_stop():
                reason = (f'No improvement of the validation ELBO in the last {composer.patience} epochs'
                          if early_stopping.last_elbo_is_finite else 'The validation ELBO is not finite')
                print(f'{reason}. Early stopping', flush=True)
                break
        composer._save_last_model(epoch_idx)
        # stacklevel=6 points the warning at the user's train(): user -> Composer.train -> ScviTrainingPlan.train ->
        # Composer._train_scvi -> ScviTrainingPlan._train_epochs -> helper
        composer._warn_unsaved_checkpoint_epochs(n_epochs_trained=epoch_idx + 1, stacklevel=6)
        composer._save_trained_model(copy.deepcopy(composer.model.state_dict()))
        if composer._has_outdir():  # With outdir=None nothing was saved
            print(f'Model of the last epoch ({epoch_idx}) saved to {composer.checkpoint_path}/model_checkpoint.pt', flush=True)
        composer._save_best_model(best_model_weights)
        nvtx.range_pop()  # "Train model (scVI mode)"

        return composer.model

    @staticmethod
    @contextmanager
    def _exact_random_state(composer):
        """
        Exact scVI mode: inside the with block, torch's CPU generator is in its state after building the model
        (prepare_model) and this device's CUDA generator is seeded with random_seed, as after scvi.settings.seed and
        scvi.model.SCVI(...): training draws (shuffling, dropout, posterior samples) then follow scvi-tools'. The caller's
        generators are restored on exit, so training is repeatable and leaves the caller's random state unchanged.
        """
        cuda_devices = [torch.device(composer.device)] if torch.device(composer.device).type == 'cuda' else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.set_state(torch.from_numpy(composer.exact_training_rng_state))
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(composer.random_seed)
            yield

    @staticmethod
    def _initialize_training(composer):
        """Split the cells as scVI does (train_indices, validation_indices), then build their loaders and the optimizer."""
        composer._make_checkpoint_dir()

        # scVI's split; the validation loader reads its cells in order, as scVI's does
        composer.train_indices, composer.validation_indices = scvi_split(
            len(composer.train_adataset), composer.train_size, composer.batch_size, composer.drop_last,
            composer.random_seed)
        if composer.exact:
            # Not reseeded: training goes on from the random state of ScviTrainingPlan._exact_random_state
            train_loader = composer._get_exact_subset_loader(composer.train_indices, shuffle=True, drop_last=composer.drop_last)
            validation_loader = composer._get_exact_subset_loader(composer.validation_indices, shuffle=False, drop_last=False)
        else:
            seed_worker, dataloader_generator = composer.set_determinism()
            train_loader = composer._get_subset_loader(composer.train_indices, composer.shuffle, composer.drop_last, seed_worker, dataloader_generator)
            validation_loader = composer._get_subset_loader(composer.validation_indices, False, False, seed_worker, dataloader_generator)

        print(
            f'Training in scVI mode on {len(composer.train_indices)} cells ({len(composer.validation_indices)} for validation) using '
            f'device={composer.device} and memory_mode={composer.memory_mode} with up to {composer.max_epochs} epochs and random seed '
            f'{composer.random_seed} for run version: {composer.run_name}', flush=True,
        )
        composer.model = composer.model.to(device=composer.device)
        composer.model.train()
        optimizer = composer._scvi_optimizer()  # Through the Composer instance, which callers may patch
        composer._save_initial_weights()
        return optimizer, train_loader, validation_loader

    @staticmethod
    def _build_optimizer(composer):
        """scVI's optimizer: Adam (weight decay as an L2 penalty in the gradient, not AdamW's decoupled decay), with scVI's epsilon."""
        return torch.optim.Adam(composer.model.parameters(), lr=composer.lr, eps=SCVI_ADAM_EPS, weight_decay=composer.weight_decay)
