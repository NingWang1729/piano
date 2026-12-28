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

The saved model, and the writer and weights-only reader of its state file.

ModelState holds a network with its settings, encodings and training results. A model class's saved state is a dict
of ModelState's entries (as_saved_state) and the class's own saved attributes. The model classes write
it to their state file with torch.save (write_state_file) after checking its types (validate_saved_state), and read it
back with a weights-only torch.load (read_weights_only), so a state file holds only plain Python values and tensors,
and reading it runs no code of the file's. Which entries the saved state holds is not part of the API.
"""

import collections
import dataclasses
import pickle

import numpy as np
import torch
from torch import nn

from piano.core.config import Config
from piano.core.model_factory import build_network
from piano.core.training_data import Encodings

# Error of read_weights_only for a file holding objects other than plain values and tensors, filled in with its path
OBJECTS_REFUSED_MESSAGE = (
    "{path} holds objects other than the plain values and tensors that a file saved by piano holds, so it was changed "
    "or written by another program, and piano does not read it. Only load files you trust."
)


# The types of the values a state file holds besides tensors, all of which a weights-only load reads back. They are
# compared exactly: subclasses such as numpy's float64 and str_ are saved as numpy objects, which such a load refuses
PLAIN_VALUE_TYPES = (str, int, float, bool, type(None))
CONTAINER_TYPES = (dict, collections.OrderedDict, list, tuple)


def validate_saved_state(values):
    """
    Raise a ValueError unless the saved state values, a dict, holds only plain Python values and tensors.

    These are the types that read_weights_only reads back, so a save whose state passes this check can be read by
    load(). The check covers the types only: load() also checks the saved settings again. The message names the entry
    that holds another type, such as a pandas Timestamp among a sparse continuous covariate's categories, and the fix.
    """
    for key, value in values.items():
        _check_plain_value(value, key)


def _check_plain_value(value, where):
    """
    Raise a ValueError naming the entry where unless value is a plain Python value, a tensor or a container of them.

    Dict keys are checked too, since a covariate's categories are the keys of their codes.
    """
    if isinstance(value, torch.Tensor) or type(value) in PLAIN_VALUE_TYPES:
        return
    if type(value) not in CONTAINER_TYPES:
        raise ValueError(
            f"The model cannot be saved: the value at {where} is a {type(value).__name__} ({value!r}), but a saved "
            "model holds only str, int, float, bool, None and tensors, so load() could not read it. If it is a "
            "covariate's category in an obs column, convert the column to str "
            "(e.g. adata.obs[key] = adata.obs[key].astype(str)), then create and train the model again"
        )
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in items:
        _check_plain_value(key, f"{where} (as a key)")
        _check_plain_value(item, f"{where}[{key!r}]")


def write_state_file(path, values):
    """
    Write a model's saved state, the dict values, to the state file path with torch.save.

    The saved state holds only dicts, lists, tuples, str, int, float, bool, None and tensors (checked by
    validate_saved_state before the save folder is touched), which read_weights_only reads back.
    """
    torch.save(values, path)


def read_weights_only(path):
    """
    Return the values that torch.save wrote to the file path, with their tensors on the CPU.

    The file is read with torch.load(weights_only=True), which builds only plain Python values and tensors.

    :raises ValueError: if the file is missing, cannot be read (e.g. truncated) or holds other objects. The message
        names the file and the fix, and torch's error is chained.
    """
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except pickle.UnpicklingError as err:
        # torch's own message suggests weights_only=False, which would let the file run code
        raise ValueError(OBJECTS_REFUSED_MESSAGE.format(path=path)) from err
    except FileNotFoundError as err:
        raise ValueError(f"There is no file {path}: give the path of a file that piano saved") from err
    except (RuntimeError, EOFError, OSError) as err:
        raise ValueError(f"{path} cannot be read as a file that piano saved ({err}): it may be truncated or damaged, "
                         "so save it again") from err


@dataclasses.dataclass
class ModelState:
    """
    Hold a model as the model classes keep and save it.

    A ModelState holds the settings, the covariate encodings, the network and the results of the last training call. The
    network is a torch module, on the device it was last moved to. Before training, config holds the settings the model
    was built with, and the results are unset. Each train() call stores its own settings with its results.
    """
    config: Config
    encodings: Encodings
    network: nn.Module
    # torch's CPU generator state right after building the network (a numpy uint8 array); exact scVI training starts
    # from it
    build_rng_state: np.ndarray
    # Whether a training call finished
    is_trained: bool = False
    # The results of the last training call (TrainingResult): best epoch (1-based) and scVI's split
    best_epoch: int | None = None
    train_indices: np.ndarray | None = None
    validation_indices: np.ndarray | None = None
    # The total number of cells in the training data of the last training call (AnnData's n_obs), or None without a
    # split (PIANO, or an untrained model). scVI's split draws train_indices and validation_indices from these cells,
    # so every index is a cell from 0 to n_obs - 1. A save stores the split as two bit masks with one bit per
    # cell of the training data: the training mask marks whether each cell is a training cell, the validation mask
    # whether it is a validation cell, so both masks have the same length, n_obs bits. A save needs
    # n_obs for three reasons:
    # - Sizing the masks (_packed_mask): the largest index in the two sets cannot size them, because a cell can be in
    #   neither set. With scvi-tools' default split (train_size=None, drop_last=False), a last training minibatch of 1
    #   or 2 cells is moved to the validation set, but when there are no validation cells (very few cells, e.g. 9 cells
    #   in minibatches of 8) it is dropped from both sets (scvi_split_sizes). The dropped cells are drawn by the
    #   split's random permutation, so they can include the last cell of the data, and then the largest index
    #   undercounts.
    # - Unpacking the masks (_indices_of_packed_mask): np.packbits pads each mask with zero bits up to a multiple of 8,
    #   so a mask of 10 cells is stored as 16 bits. np.unpackbits(mask, count=n_obs) needs n_obs to
    #   know the true length and drop the padding bits.
    # - The bug check: keep_training_result raises a RuntimeError (_check_split_fits) if a split index lies outside
    #   0 to n_obs - 1, or if a split has no n_obs, since such a split cannot be saved as masks.
    n_obs: int | None = None

    def keep_training_result(self, config, result):
        """
        Store a finished training call's settings and results.

        The network already holds the call's final weights.

        :param config: The call's settings.
        :param result: The call's TrainingResult.
        :raises RuntimeError: if the result's split holds a cell outside its number of cells, which a save could not
            record.
        """
        _check_split_fits(result)
        self.config = config
        self.best_epoch = result.best_epoch
        self.train_indices = result.train_indices
        self.validation_indices = result.validation_indices
        self.n_obs = result.n_obs
        self.is_trained = True

    def keep_loaded_weights(self):
        """
        Record that the network holds weights loaded from a weights file, which the caller has copied into it.

        The model counts as trained. The best epoch and scVI's split belonged to the last training call, whose weights
        are gone, so they are cleared.
        """
        self.is_trained = True
        self.best_epoch = None
        self.train_indices = None
        self.validation_indices = None
        self.n_obs = None

    def as_saved_state(self):
        """
        Return the settings and training state for the model's state file.

        They are plain Python values and tensors, which read_weights_only reads back: the encodings, the network's
        weights, torch's CPU random state right after building the network, the training results, and scVI's split as
        the number of cells and one bit per cell for each set. This state is left unchanged.
        """
        has_split = self.validation_indices is not None
        return {
            'config': self.config.as_dict(),
            'encodings': self.encodings.as_dict(),
            # On the network's device: read_weights_only loads them to the CPU, so the file loads without a GPU
            'weights': self.network.state_dict(),
            'random_state': torch.tensor(self.build_rng_state),
            'is_trained': self.is_trained, 'best_epoch': self.best_epoch, 'n_obs': self.n_obs,
            'train_mask': _packed_mask(self.train_indices, self.n_obs) if has_split else None,
            'validation_mask': _packed_mask(self.validation_indices, self.n_obs) if has_split else None,
        }

    @classmethod
    def from_saved_state(cls, values):
        """
        Restore the settings and training state from as_saved_state with the network on the CPU.

        The network is built again from config and the encodings, from a fork of torch's CPU generator seeded with the
        saved seed, so the caller's generators are left alone, and the saved weights replace its initial ones. The
        random state comes back as a numpy array, as training reads it, and the split as numpy int64 indices in the
        cells' order in the training data (training keeps them in the order it drew them).

        :raises ValueError, TypeError, KeyError, AttributeError, IndexError or RuntimeError: for values that do not fit
            config or this version.
        """
        if not isinstance(values, dict):
            raise TypeError(f"the file holds a {type(values).__name__}, not a save's values")
        config = Config.from_dict(values['config'])
        if config.training.random_seed is None:
            raise ValueError("The saved settings hold no random_seed, which the model is built with")
        encodings = Encodings.from_dict(values['encodings'])
        _validate_saved_panels(config, encodings)
        network, _ = build_network(config, encodings, config.training.random_seed)
        network.load_state_dict(values['weights'], strict=True)
        n_cells = values['n_obs']
        has_split = values['validation_mask'] is not None
        return cls(
            config, encodings, network, values['random_state'].numpy(), is_trained=values['is_trained'],
            best_epoch=values['best_epoch'], n_obs=n_cells,
            train_indices=_indices_of_packed_mask(values['train_mask'], n_cells) if has_split else None,
            validation_indices=_indices_of_packed_mask(values['validation_mask'], n_cells) if has_split else None,
        )


def _validate_saved_panels(config, encodings):
    """Check that query requirements and the network mask refer to the same batches and genes."""
    mapping = config.model.gene_availability
    rows = encodings.gene_availability
    if mapping is None and rows is None:
        return
    error = "Saved gene_availability does not match the model's batch and gene encodings"
    if mapping is None or rows is None or not config.categorical_covariate_keys:
        raise ValueError(error)
    codes = encodings.categorical[config.categorical_covariate_keys[0]]
    if len(rows) != len(mapping) or set(mapping) != {label for label, code in codes.items() if code >= 0}:
        raise ValueError(error)
    for label, genes in mapping.items():
        row = rows[codes[label]]
        if set(genes) != {gene for gene, measured in zip(encodings.var_names, row, strict=True) if measured}:
            raise ValueError(error)


def _check_split_fits(result):
    """
    Raise a RuntimeError unless the training result's split indices are cells 0 to n_obs - 1.

    The saved masks hold one bit per cell of the training data's n_obs cells, so a split without that number,
    or with a cell outside it, could not be saved.
    """
    if result.train_indices is None and result.validation_indices is None:
        return
    if result.n_obs is None:
        raise RuntimeError("The training split holds no number of cells (n_obs), which its saved masks need: "
                           "this is a bug in piano, please report it")
    for name in ('train_indices', 'validation_indices'):
        indices = getattr(result, name)
        if indices is None or len(indices) == 0:
            continue
        if np.min(indices) < 0 or np.max(indices) >= result.n_obs:
            raise RuntimeError(
                f"The training split's {name} hold cells from {np.min(indices)} to {np.max(indices)}, outside the "
                f"{result.n_obs} cells the split divided: this is a bug in piano, please report it"
            )


def _packed_mask(indices, n_cells):
    """
    Return a uint8 tensor with one bit per cell of n_cells cells, set for the cells in indices.

    np.packbits stores 8 cells per byte, the first cell in the highest bit, and pads the last byte with zero bits up to
    a multiple of 8 cells. n_cells is the total number of cells in the training data (ModelState.n_obs), not
    the largest index plus one: with scvi-tools' default split, cells can be in neither set, and the last cell of the
    data can be one of them. Every index must be below n_cells, which keep_training_result checked before the mask
    is built.
    """
    is_selected = np.zeros(n_cells, dtype=bool)
    is_selected[indices] = True
    return torch.from_numpy(np.packbits(is_selected))


def _indices_of_packed_mask(mask, n_cells):
    """
    Return the cells whose bit is set in mask, a packed mask of n_cells cells, as int64 indices in the order of the
    cells in the data.

    n_cells must be the number of cells the mask was packed for: the total number of cells in the training data (the
    saved n_obs). np.packbits padded the mask with zero bits up to a multiple of 8, so a mask of 10 cells is
    stored as 16 bits; np.unpackbits with count drops the padding and gives the mask its true length again.
    """
    return np.flatnonzero(np.unpackbits(mask.numpy(), count=n_cells)).astype(np.int64)
