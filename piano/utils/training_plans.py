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

Training plans: how a Composer trains its model, one class per recipe, chosen by the Composer's implementation (the plan
of its row of MODEL_IMPLEMENTATIONS in piano.core.model_factory). A plan provides train(composer, early_stopping_metric,
output, stream): train the Composer's model (called by Composer.train), writing what the call's output settings (output,
a Config's output group) ask for through piano.core.training_output, with the epoch lines on stream.

The mode's defaults and the checks of setting values alone are piano.core.config's; the checks of the settings against
the number of training cells (scVI mode's split included) are piano.core.adata_checks'. Plans hold no state: their
methods are static or class methods and read the Composer's settings and data, which the Composer keeps. So a Composer
looks its plan up from its settings (MODEL_IMPLEMENTATIONS), and a Composer pickle holds no plan: pickles stay small and
need no new unpickling allowlist entry. Class methods call the plan's other methods through cls, so a subclass's
override runs (ExactScviTrainingPlan overrides the hooks training_context and loaders). Data and inference rules (the
categorical covariates, the encoding of categories, inference) stay in the Composer, and inference never calls a plan.
The plans call the Composer's helpers (loaders, the training step) through the Composer instance, also those whose
bodies are here (composer._initialize_training(), composer._get_warmup(), composer._train_scvi(),
composer._scvi_optimizer()): callers and tests replace or patch these Composer attributes, so the round trip must stay.
The plans' private helpers back those thin Composer methods and are not part of the contract.
"""

import copy
import math
import time
from contextlib import contextmanager, nullcontext

import torch
from torch.cuda import nvtx
from torch.utils.data import DataLoader

# The module, not its names: tests wrap training_output.format_piano_losses to see each epoch's losses where it ends
from piano.core import training_output
from piano.core.config import canonical_early_stopping_metric
from piano.core.random_state import exact_random_state
from piano.core.torch_settings import scvi_tools_backend_settings
from piano.core.training_output import CheckpointFiles, epoch_label, minibatches, note, write_epoch_line
from piano.utils.scvi_mode import (
    SCVI_ADAM_EPS, ScviEarlyStopping, scvi_kl_weight, scvi_split,
)


class PianoTrainingPlan:
    """
    PIANO's training: AdamW, KL and adversary weights warmed up every minibatch (_get_warmup), the best epoch by the
    training loss as the final model, and PIANO's early stopping on that loss. _initialize_training and _get_warmup back
    the Composer's thin methods of the same names and are not part of the contract.
    """

    @staticmethod
    def train(composer, early_stopping_metric, output, stream):
        """
        Train the Composer's model for up to max_epochs epochs, keeping the best epoch's weights (Composer.train), with
        the call's output settings (output), writing the epoch lines to stream.
        """
        # Check the metric before any training, checkpoint or NVTX range
        early_stopping_metric = canonical_early_stopping_metric(early_stopping_metric)

        nvtx.range_push(f"Train model")

        # Through the Composer instance, which callers may patch (see the module docstring), as the calls below
        optimizer, n_batches, n_samples = composer._initialize_training()
        checkpoints = PianoTrainingPlan._start_output(composer, output)
        compiled_train_step = composer._compile_train_step(output)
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
            label = epoch_label(epoch_idx, composer.max_epochs, output)
            for batch_idx, batch in enumerate(minibatches(composer.train_adata_loader, label, output)):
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

            # Both forms of the line show the same losses (formatting them waits for the GPU)
            losses_text = training_output.format_piano_losses(epoch_losses, kld_weight_, adv_weight_)
            write_epoch_line(output, stream, epoch_idx, composer.max_epochs, epoch_start, composer_text=losses_text,
                             model_class_text=losses_text)
            checkpoints.save_epoch(epoch_idx, composer.model)
            if epoch_losses[early_stopping_metric] < best_loss:
                best_epoch = epoch_idx
                best_loss.fill_(epoch_losses[early_stopping_metric])
                best_model_weights = copy.deepcopy(composer.model.state_dict())
            nvtx.range_pop()  # "Train epoch {0}"; "Train epoch {epoch_idx + 1}"

            metric_loss = epoch_losses[early_stopping_metric]
            if composer._early_stopping(n_epochs_no_improvement, metric_loss, prev_loss, output):
                break
            nvtx.range_push(f"Train epoch {epoch_idx + 1}")
        nvtx.range_pop()  # Extra "Train epoch {epoch_idx + 1}"
        # The last epoch's weights first: the final model below is the best epoch, which can be an earlier one
        checkpoints.save_last(epoch_idx, composer.model)
        checkpoints.warn_unsaved(n_epochs_trained=epoch_idx + 1)
        composer._save_trained_model(best_model_weights, checkpoints, f'Best model at epoch {best_epoch}')
        composer.best_epoch = best_epoch + 1
        checkpoints.save_best(best_model_weights, composer.best_epoch)

        nvtx.range_pop()  # "Train model"

        return composer.model

    @staticmethod
    def _initialize_training(composer):
        """
        Build the training loader and the optimizer (AdamW); return the optimizer and the batches and cells per epoch
        (Composer._initialize_training). Prepares the data and the model first if needed.
        """
        # Here, not in train: tests call composer._initialize_training() directly
        composer._prepare_for_training()

        nvtx.range_push("Initialize training")

        # Prepare dataloaders
        nvtx.range_push("Prepare Dataloaders")
        seed_worker, dataloader_generator = composer.set_determinism()
        # num_workers is 0 in GPU memory modes: the Composer's settings (piano.core.config) refuse anything else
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
        optimizer = torch.optim.AdamW(composer.model.parameters(), lr=composer.lr, weight_decay=composer.weight_decay)
        composer.model.train()  # Set to training mode, as opposed to .eval()
        nvtx.range_pop()  # "Prepare optimizer"

        nvtx.range_pop()  # "Initialize training"

        return optimizer, n_batches, n_samples

    @staticmethod
    def _start_output(composer, output):
        """
        Start the call's output once its loader and optimizer are built: the checkpoint folder (the Composer's
        checkpoint_path), the note of the training settings and the initial weights if asked; return the call's
        CheckpointFiles.
        """
        checkpoints = CheckpointFiles(output)
        checkpoints.make_folder()
        composer.checkpoint_path = checkpoints.folder
        note(output, f'Training started using device={composer.device} and memory_mode={composer.memory_mode} with '
                     f'up to {composer.max_epochs} epochs and random seed {composer.random_seed} for run version: '
                     f'{composer.run_name}')
        checkpoints.save_initial(composer.model)
        return checkpoints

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
    of each epoch's metrics. The hooks training_context and loaders are where exact scVI mode (ExactScviTrainingPlan)
    differs. _train_epochs and _build_optimizer back the Composer's thin methods _train_scvi and _scvi_optimizer; they
    and the other private helpers are not part of the contract.
    """

    @classmethod
    def train(cls, composer, early_stopping_metric, output, stream):
        """
        Train in scVI mode (Composer.train), inside the plan's training_context, with the call's output settings
        (output), writing the epoch lines to stream.
        """
        if early_stopping_metric != 'ref':
            raise ValueError(
                "early_stopping_metric cannot be chosen in scVI mode, whose early stopping monitors the validation ELBO, "
                "as scVI's: leave it at its default"
            )
        # Before training_context, which can start from the random state of building the model
        composer._prepare_for_training()
        # Through the Composer instance, which callers may patch (see the module docstring)
        with cls.training_context(composer):
            return composer._train_scvi(output, stream)

    @classmethod
    def training_context(cls, composer):
        """The context training runs in: none here (ExactScviTrainingPlan's sets scvi-tools' random and backend state)."""
        return nullcontext()

    @staticmethod
    def _write_epoch_line(output, stream, epoch_idx, max_epochs, metrics, fields, epoch_start):
        """
        Write scVI mode's epoch line: the Composer's form shows the 0-based epoch and fields (format_scvi_losses, and
        the validation ELBO when scored), the model classes' form adds the training loss first.
        """
        write_epoch_line(output, stream, epoch_idx, max_epochs, epoch_start,
                         composer_text=f"{epoch_idx} {fields}",
                         model_class_text=f"Loss: {metrics['train_loss']:.3f}, {fields}")

    @classmethod
    def _train_epochs(cls, composer, output, stream):
        """
        Train as scvi-tools' SCVI.train: on the training cells of scVI's split, with scVI's optimizer and the KL weight of
        each epoch (scvi_kl_weight), and with early_stopping, score the validation set after each epoch and stop as
        scVI's early stopping does (scvi_mode.ScviEarlyStopping). Keeps the last epoch's weights, as scVI does. With
        checkpoint_epochs, also score the validation set every epoch and save the lowest validation ELBO's weights to
        model_best.pt. Each epoch's metrics, computed as scvi-tools' (scvi_mode.ScviEpochMetrics), go to composer.history.
        What the call writes follows its output settings (output), with the epoch lines on stream.
        """
        composer.best_epoch = None  # Known only when the validation ELBO is scored
        composer.history = {}
        nvtx.range_push("Train model (scVI mode)")
        optimizer, train_loader, validation_loader = cls._initialize_training(composer)
        checkpoints = cls._start_output(composer, output)
        # dynamic=False: one compiled graph per minibatch shape (full and the last partial batch), both kept after epoch 0
        compiled_train_step = composer._compile_train_step(output, training_metric='loss', dynamic=False)
        kld_weight = torch.zeros((), dtype=torch.float32, device=composer.device)
        early_stopping = ScviEarlyStopping(composer.min_delta, composer.patience)
        # With checkpoint_epochs, the epoch of the lowest validation ELBO is kept for model_best.pt (no min_delta)
        lowest_validation_elbo, best_model_weights = math.inf, None
        for epoch_idx in range(composer.max_epochs):
            epoch_start = time.perf_counter()
            kld_weight.fill_(scvi_kl_weight(epoch_idx, composer.n_annealing_epochs, composer.min_kld_weight, composer.max_kld_weight))
            # Through the Composer instance, which callers may patch (see the module docstring)
            metrics = composer._train_scvi_epoch(compiled_train_step, optimizer, train_loader, kld_weight, epoch_idx,
                                                 output)
            fields = training_output.format_scvi_losses(metrics, kld_weight)
            checkpoints.save_epoch(epoch_idx, composer.model)
            if not composer.early_stopping and composer.checkpoint_epochs is None:
                composer._record_history(metrics)
                cls._write_epoch_line(output, stream, epoch_idx, composer.max_epochs, metrics, fields, epoch_start)
                continue

            # Without early stopping the validation set is scored only to find the best epoch, so it must not use up the
            # random numbers training draws (the posterior samples), or turning checkpoint_epochs on would change training.
            # With early stopping it draws them, as scVI's validation does
            metrics |= composer._scvi_validation_metrics(validation_loader, kld_weight, keep_random_state=not composer.early_stopping)
            composer._record_history(metrics)
            validation_elbo = metrics['elbo_validation']
            fields += f", Validation ELBO: {validation_elbo:.3f}"
            cls._write_epoch_line(output, stream, epoch_idx, composer.max_epochs, metrics, fields, epoch_start)
            if composer.checkpoint_epochs is not None and validation_elbo < lowest_validation_elbo:
                lowest_validation_elbo, composer.best_epoch = validation_elbo, epoch_idx + 1
                best_model_weights = copy.deepcopy(composer.model.state_dict())
            if composer.early_stopping:
                early_stopping.record(validation_elbo)
            if composer.early_stopping and early_stopping.should_stop():
                reason = (f'No improvement of the validation ELBO in the last {composer.patience} epochs'
                          if early_stopping.last_elbo_is_finite else 'The validation ELBO is not finite')
                note(output, f'{reason}. Early stopping')
                break
        checkpoints.save_last(epoch_idx, composer.model)
        checkpoints.warn_unsaved(n_epochs_trained=epoch_idx + 1)
        composer._save_trained_model(copy.deepcopy(composer.model.state_dict()), checkpoints,
                                     f'Model of the last epoch ({epoch_idx})')
        checkpoints.save_best(best_model_weights, composer.best_epoch)
        nvtx.range_pop()  # "Train model (scVI mode)"

        return composer.model

    @classmethod
    def _initialize_training(cls, composer):
        """Split the cells as scVI does (train_indices, validation_indices), then build their loaders and the optimizer."""
        # scVI's split; the validation loader reads its cells in order, as scVI's does
        composer.train_indices, composer.validation_indices = scvi_split(
            len(composer.train_adataset), composer.train_size, composer.batch_size, composer.drop_last,
            composer.random_seed)
        train_loader, validation_loader = cls.loaders(composer, composer.train_indices, composer.validation_indices)
        composer.model.train()
        optimizer = composer._scvi_optimizer()  # Through the Composer instance, which callers may patch
        return optimizer, train_loader, validation_loader

    @staticmethod
    def _start_output(composer, output):
        """
        Start the call's output once the split, loaders and optimizer are built: the checkpoint folder (the Composer's
        checkpoint_path), the note of the training settings and the initial weights if asked; return the call's
        CheckpointFiles.
        """
        checkpoints = CheckpointFiles(output)
        checkpoints.make_folder()
        composer.checkpoint_path = checkpoints.folder
        n_train, n_validation = len(composer.train_indices), len(composer.validation_indices)
        note(output, f'Training in scVI mode on {n_train} cells ({n_validation} for validation) using '
                     f'device={composer.device} and memory_mode={composer.memory_mode} with up to '
                     f'{composer.max_epochs} epochs and random seed {composer.random_seed} for run version: '
                     f'{composer.run_name}')
        checkpoints.save_initial(composer.model)
        return checkpoints

    @classmethod
    def loaders(cls, composer, train_indices, validation_indices):
        """
        The training and validation loaders of these cells, after reseeding from the Composer's random_seed: both use
        set_determinism's worker seeding and loader generator.
        """
        seed_worker, dataloader_generator = composer.set_determinism()
        train_loader = composer._get_subset_loader(train_indices, composer.shuffle, composer.drop_last, seed_worker, dataloader_generator)
        validation_loader = composer._get_subset_loader(validation_indices, False, False, seed_worker, dataloader_generator)
        return train_loader, validation_loader

    @staticmethod
    def _build_optimizer(composer):
        """scVI's optimizer: Adam (weight decay as an L2 penalty in the gradient, not AdamW's decoupled decay), with scVI's epsilon."""
        return torch.optim.Adam(composer.model.parameters(), lr=composer.lr, eps=SCVI_ADAM_EPS, weight_decay=composer.weight_decay)


class ExactScviTrainingPlan(ScviTrainingPlan):
    """
    Exact scVI mode's training, bit-identical to scvi-tools': ScviTrainingPlan's, but training goes on from the random
    state of building the model and runs with scvi-tools' backend settings (training_context), and its loaders draw their
    random numbers as scvi-tools' do (loaders).
    """

    @classmethod
    @contextmanager
    def training_context(cls, composer):
        """
        Train from the random state of building the model (prepare_model), with this device's CUDA generator seeded with
        random_seed, as scvi-tools' training (exact_random_state), and with scvi-tools' backend settings.
        """
        random_state = exact_random_state(composer.exact_training_rng_state, composer.random_seed, composer.device)
        with random_state, scvi_tools_backend_settings():
            yield

    @classmethod
    def loaders(cls, composer, train_indices, validation_indices):
        """
        The training and validation loaders of these cells, as scvi-tools' (Composer._get_exact_subset_loader). Not
        reseeded: training goes on from the random state of training_context.
        """
        train_loader = composer._get_exact_subset_loader(train_indices, shuffle=True, drop_last=composer.drop_last)
        validation_loader = composer._get_exact_subset_loader(validation_indices, shuffle=False, drop_last=False)
        return train_loader, validation_loader
