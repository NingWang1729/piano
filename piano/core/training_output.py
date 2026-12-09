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

What one training call writes: each epoch's line, the minibatch progress bar, the Composer's notes and the checkpoint
files. Every function reads the call's output settings, output (a Config's output group, OutputConfig), and nothing is
stored between calls: the Composer trains with its own output settings, and the model classes give theirs in each
train() call. The stream epoch lines go to is a runtime argument of the call, not a setting (a live stream is no
setting); notes go to stdout, the bar to stderr.
"""

import os
import time

import torch
from torch.cuda import nvtx
from tqdm import tqdm

from piano._warnings import warn
from piano.core.config import LOSS_KEYS


# ---------------------------------------------------------------------------
# Epoch lines and the minibatch progress bar
# ---------------------------------------------------------------------------
def epoch_number(epoch_idx):
    """
    Return the number the output shows for the epoch of index epoch_idx.

    The index counts from 0, and the number from 1, as best_epoch does.
    """
    return epoch_idx + 1


def epoch_label(epoch_idx, max_epochs):
    """Return the epoch's label, "Epoch n/N" with n = epoch_number and N = max_epochs."""
    return f"Epoch {epoch_number(epoch_idx)}/{max_epochs}"


def minibatches(loader, label, output):
    """The loader's minibatches, with a progress bar labeled label on stderr if output.show_minibatch_progress."""
    return tqdm(loader, desc=f"{label}: ", unit="batch", total=len(loader), disable=not output.show_minibatch_progress)


def format_piano_losses(epoch_losses, kld_weight, adv_weight):
    """PIANO mode's epoch losses (LOSS_KEYS) and weights, as both forms of its epoch line show them."""
    loss_text = ', '.join(f"{k.capitalize()}: {epoch_losses[k]:.3f}" for k in LOSS_KEYS)
    return f"{loss_text}, KLD weight: {kld_weight:.6f}, ADV weight: {adv_weight:.6f}"


def format_scvi_losses(metrics, kld_weight):
    """
    scVI mode's epoch losses (the training reconstruction loss and KL divergence) and KL weight, as both forms of its
    epoch line show them.
    """
    return (f"Reconstruction: {metrics['reconstruction_loss_train']:.3f}, KL: {metrics['kl_local_train']:.3f}, "
            f"KLD weight: {kld_weight:.6f}")


def write_epoch_line(output, stream, epoch_idx, max_epochs, epoch_start, losses_text):
    """
    Write the epoch's line to stream if output.print_epoch_lines.

    The line is "Epoch n/N: <losses_text>, Time: <seconds> s", where "Epoch n/N" is epoch_label and the seconds count
    from epoch_start, a time.perf_counter() value. The caller formats losses_text, which waits for the GPU. The line is
    flushed, so it shows at once in logs.
    """
    if not output.print_epoch_lines:
        return
    nvtx.range_push("Print epoch losses")
    seconds = time.perf_counter() - epoch_start
    line = f"{epoch_label(epoch_idx, max_epochs)}: {losses_text}, Time: {seconds:.1f} s"
    print(line, file=stream, flush=True)
    nvtx.range_pop()  # "Print epoch losses"


def note(output, text):
    """Print text, one of the Composer's notes while training, to stdout if output.print_notes."""
    if output.print_notes:
        print(text, flush=True)


# ---------------------------------------------------------------------------
# Checkpoint files
# ---------------------------------------------------------------------------
class CheckpointFiles:
    """
    The files of one training call, in output.outdir, with a note about each when output.print_notes. With
    outdir=None, the settings object allows no option that saves checkpoints, and nothing is written.
    """

    def __init__(self, output):
        self.output = output
        self.folder = output.outdir

    def make_folder(self):
        """Create the folder (and its parents) if there is one."""
        if self.folder is not None:
            os.makedirs(self.folder, exist_ok=True)

    def save_epoch(self, epoch_idx, network):
        """
        Save the weights after the epoch epoch_idx (0-based) to model_epochs=<N>.pt if checkpoint_epochs holds N, the
        number of trained epochs (1-based).
        """
        nvtx.range_push("Possibly saving model checkpoint")
        n_epochs_trained = epoch_idx + 1
        if self.output.checkpoint_epochs is not None and n_epochs_trained in self.output.checkpoint_epochs:
            path = f'{self.folder}/model_epochs={n_epochs_trained}.pt'
            torch.save(network.state_dict(), path)
            note(self.output, f'Model after {n_epochs_trained} epochs saved to {path}')
        nvtx.range_pop()  # "Possibly saving model checkpoint"

    def save_last(self, epoch_idx, network):
        """
        Save the weights of the last epoch trained (after early stopping too) to model_last.pt, whatever the options: in
        PIANO mode the final model is the best epoch, which can be an earlier one. Weights only, as load_model reads them.
        """
        if self.folder is None:
            return
        torch.save(network.state_dict(), f'{self.folder}/model_last.pt')
        # Counted in epochs trained (1-based), as model_epochs=<N>.pt and best_epoch are
        note(self.output, f'Model of the last epoch, after {epoch_idx + 1} epochs, saved to {self.folder}/model_last.pt')

    def warn_unsaved(self, n_epochs_trained):
        """
        Warn about the checkpoint_epochs that training did not reach, so had no weights to save: early stopping stopped
        it first (every checkpoint epoch is at most max_epochs).
        """
        if self.output.checkpoint_epochs is None:
            return
        unsaved = sorted(epoch for epoch in self.output.checkpoint_epochs if epoch > n_epochs_trained)
        if not unsaved:
            return
        warn(
            f"checkpoint_epochs {unsaved} were not saved: training stopped after {n_epochs_trained} epochs (early "
            f"stopping). The last epoch's weights are in {self.folder}/model_last.pt"
        )

    def save_final(self, weights, var_names, description):
        """
        Write the genes (var_names.csv, one per line) and the final model's weights (model_checkpoint.pt), noted as
        description (the plan's words for them, e.g. 'Best model at epoch 3').
        """
        if self.folder is None:
            return
        var_names.to_series().to_csv(f'{self.folder}/var_names.csv', index=False, header=False)
        torch.save(weights, f'{self.folder}/model_checkpoint.pt')
        note(self.output, f'{description} saved to {self.folder}/model_checkpoint.pt')

    def save_best(self, weights, best_epoch):
        """
        With checkpoint_epochs, save the weights of the best epoch (best_epoch, a number of epochs trained) to
        model_best.pt: in PIANO mode by the early stopping metric, in scVI mode by the validation ELBO.
        """
        if self.output.checkpoint_epochs is None:
            return
        # Only in scVI mode, when the validation ELBO was not finite in any epoch (in PIANO mode no finite loss raises
        # before this). Training itself worked and its model is saved, so warn rather than fail the run
        if weights is None:
            warn(
                "model_best.pt was not saved: the validation ELBO was not finite (NaN or infinite) in any epoch, so "
                f"there is no best epoch (best_epoch stays None). The last epoch's weights are in "
                f"{self.folder}/model_last.pt"
            )
            return
        torch.save(weights, f'{self.folder}/model_best.pt')
        note(self.output, f'Best model, after {best_epoch} epochs, saved to {self.folder}/model_best.pt')
