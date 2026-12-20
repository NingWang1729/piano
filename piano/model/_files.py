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

File formats for model saves and training checkpoints. A save is complete once its info file exists.
"""

import datetime
import itertools
import json
import os

import anndata as ad
import numpy as np
import pandas as pd

from piano import __version__
from piano._warnings import warn
from piano.core.model_state import read_weights_only, write_state_file

# The files of a save, each name after save()'s prefix: the info file (piano version, class, constructor arguments and
# the files the save wrote; JSON, written last), the model's state (torch.save's format, read back weights-only:
# settings, encodings, weights, training results and the model class's own attributes) and, with save_anndata, the
# AnnData
SAVE_FILES = {'info': 'piano_model.json', 'state': 'model_state.pt', 'adata': 'adata.h5ad'}
# The file scvi-tools' save() writes its model to (seen in folders it saved), by which load() recognizes such folders
SCVI_TOOLS_MODEL_FILE = 'model.pt'
RETRAIN_FIX = "Train the model again with this version and save it"


def read_checkpoint(path, model_name, var_names):
    """Read checkpoint weights. Check the gene order against the model's var_names tuple before shape checks."""
    if os.path.isdir(path):
        raise ValueError(f"{path} is a folder, not a weights file: give a weights file such as checkpoint_dir's "
                         f"model_checkpoint.pt; for a folder that save() wrote, use "
                         f"piano.model.{model_name}.load(dir_path)")

    weights = read_weights_only(path)
    genes_path = os.path.join(os.path.dirname(path), 'var_names.csv')
    if os.path.isfile(genes_path):
        # Names such as 'NA', '1', and the empty string must survive the CSV round trip.
        genes = pd.read_csv(genes_path, header=None, dtype=str, keep_default_na=False,
                            skip_blank_lines=False).iloc[:, 0]
        if tuple(genes) != var_names:
            raise ValueError(f"{genes_path}, beside {path}, lists other genes than this model's ({len(genes)} "
                             f"genes, the model has {len(var_names)}, or another order): build the model on the "
                             "genes of the run that wrote the weights, in its order, then load them")
    return weights


def check_prefix(prefix):
    """Raise a ValueError if prefix holds a path separator: it goes before file names, in the save folder."""
    if os.sep in prefix or (os.altsep is not None and os.altsep in prefix):
        raise ValueError(f"prefix={prefix!r} holds a path separator, but it only goes before the file names: put the "
                         "folders in dir_path")


def get_save_path(dir_path, prefix, key):
    """The path of the save file key (of SAVE_FILES) with prefix in the folder dir_path."""
    return os.path.join(dir_path, prefix + SAVE_FILES[key])


def get_save_file_names(prefix, save_anndata):
    """The names of the files a save with prefix writes (the AnnData only with save_anndata)."""
    keys = ['info', 'state', 'adata'] if save_anndata else ['info', 'state']
    return [prefix + SAVE_FILES[key] for key in keys]


def holds_save(dir_path, prefix):
    """Return True if the folder dir_path holds a save with prefix: its info file, which save() writes last."""
    return os.path.exists(get_save_path(dir_path, prefix, 'info'))


def get_saved_file_names(dir_path, prefix):
    """
    The names of the files that the save with prefix in dir_path wrote, from its info file; none without a save. Only
    the names a save with prefix can write count, so that an edited info file cannot name other files.
    """
    if not holds_save(dir_path, prefix):
        return []
    try:
        recorded = read_info(dir_path, prefix)['files']
    except ValueError:
        # An info file that cannot be read names no files: the folder is treated as holding other files
        return []
    return [name for name in get_save_file_names(prefix, save_anndata=True) if name in recorded]


def read_saved_adata(dir_path, prefix, info, memory_mode):
    """Return the AnnData listed in the save, or None when the model was saved without data."""
    if prefix + SAVE_FILES['adata'] not in info['files']:
        return None
    path = get_save_path(dir_path, prefix, 'adata')
    return ad.read_h5ad(path, backed='r' if memory_mode == 'backed' else None)


def read_saved_state(path, saved_version):
    """Read the state file, naming the version that saved it if the read fails."""
    if not os.path.isfile(path):
        folder, name = os.path.split(path)
        raise ValueError(f"{folder} holds no {name}: it was saved by piano {saved_version}, in a save format that this "
                         f"version ({__version__}) cannot load. {RETRAIN_FIX}")
    try:
        return read_weights_only(path)
    except ValueError as err:
        raise ValueError(f"The model saved by piano {saved_version} cannot be loaded: {err}") from err


def get_blocking_file_names(dir_path, names, replaceable_names):
    """The files of names that already exist in dir_path, other than replaceable_names, which a save must not touch."""
    return [name for name in names if os.path.exists(os.path.join(dir_path, name)) and name not in replaceable_names]


def remove_saved_files(dir_path, names):
    """
    Remove the files names (an earlier save's) from dir_path, the info file first, so that a save replaced halfway is
    never loadable; files already removed (e.g. by the user) are skipped.
    """
    for name in sorted(names, key=lambda name: not name.endswith(SAVE_FILES['info'])):
        path = os.path.join(dir_path, name)
        if os.path.exists(path):
            os.remove(path)


def _timestamp():
    """The current local time as YYYYmmdd_HHMMSS, for the name of a new save folder."""
    return datetime.datetime.now().strftime('%Y%m%d_%H%M%S')


def make_folder_beside(dir_path):
    """
    Create and return a new folder beside dir_path: dir_path_<YYYYmmdd_HHMMSS>, or that name with _1, _2, ... added
    when it exists. Each name is created atomically, so two saves at the same time get two folders.
    """
    stamped = f'{dir_path}_{_timestamp()}'
    for number in itertools.count():
        path = stamped if number == 0 else f'{stamped}_{number}'
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            continue


def check_is_not_a_file(dir_path):
    """Raise a ValueError if dir_path is an existing file, which cannot hold a save."""
    if os.path.isfile(dir_path):
        raise ValueError(f"{dir_path} is a file, not a folder: give a folder to save the model to")


def check_holds_save(dir_path, prefix):
    """
    Raise if the folder dir_path holds no save of save() with prefix: FileNotFoundError, or NotImplementedError for a
    folder saved by scvi-tools.
    """
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"There is no folder {dir_path}: give the folder that save() wrote the model to")
    if holds_save(dir_path, prefix):
        return
    if os.path.exists(os.path.join(dir_path, prefix + SCVI_TOOLS_MODEL_FILE)):
        raise NotImplementedError(f"{dir_path} holds a model saved by scvi-tools, which piano cannot load yet: load it "
                                  "with scvi-tools, or train it again with piano.model")
    raise FileNotFoundError(f"{dir_path} holds no model saved by piano ({prefix + SAVE_FILES['info']} is missing): "
                            "check dir_path and prefix")


def prepare_save_folder(dir_path, prefix, names, overwrite):
    """
    Make the folder for a save and return its absolute path.

    The folder is dir_path, created if missing. With overwrite, the files of the earlier save there are removed first.
    If dir_path already holds one of these files and this save may not replace it, the save goes to a new folder beside
    dir_path instead, with a warning that names it.

    :param prefix: The save's file name prefix.
    :param names: The names of the files the save writes.
    :raises ValueError: if dir_path is a file.
    """
    dir_path = os.path.abspath(os.fspath(dir_path))
    check_is_not_a_file(dir_path)
    earlier_names = get_saved_file_names(dir_path, prefix)
    replaced_names = earlier_names if overwrite else []
    blocking_names = get_blocking_file_names(dir_path, names, replaced_names)

    # Nothing in the way: save in dir_path, after removing the save this one replaces
    if not blocking_names:
        os.makedirs(dir_path, exist_ok=True)
        remove_saved_files(dir_path, replaced_names)
        return dir_path

    # Files in the way: save beside dir_path. overwrite=True would have saved in place only if every blocking file is
    # an earlier save's, so the hint says so only then
    overwrite_would_replace = not overwrite and all(name in earlier_names for name in blocking_names)
    hint = ("Pass overwrite=True to replace the earlier save" if overwrite_would_replace else
            "overwrite=True replaces only files that an earlier save there wrote")
    beside = make_folder_beside(dir_path)
    warn(f"{dir_path} already holds {', '.join(blocking_names)}: the model was saved to {beside} instead, leaving "
         f"those files unchanged. {hint}")
    return beside


# The entries of an info file, with their types
INFO_ENTRIES = {'piano_version': str, 'class': str, 'init_args': dict, 'files': list}


def read_info(dir_path, prefix):
    """
    The info file of the save with prefix in dir_path. A file that is not JSON (e.g. truncated) or lacks an entry
    (INFO_ENTRIES) raises a ValueError.
    """
    path = get_save_path(dir_path, prefix, 'info')
    with open(path) as file:
        try:
            info = json.load(file)
        except json.JSONDecodeError as err:
            raise ValueError(f"{path} cannot be read as a save's info file ({err}): save the model again") from err
    if not isinstance(info, dict) or any(not isinstance(info.get(key), kind) for key, kind in INFO_ENTRIES.items()):
        raise ValueError(f"{path} lacks entries of a save's info file ({', '.join(INFO_ENTRIES)}): it was edited or "
                         "written by another program; save the model again")
    return info


def write_model(dir_path, prefix, overwrite, *, state, adata, model_name, init_args):
    """Save a validated model. Return the folder used."""
    names = get_save_file_names(prefix, save_anndata=adata is not None)
    dir_path = prepare_save_folder(dir_path, prefix, names, overwrite)
    write_state_file(get_save_path(dir_path, prefix, 'state'), state)
    if adata is not None:
        adata.write_h5ad(get_save_path(dir_path, prefix, 'adata'))

    # Write the info file last so load() only sees complete saves.
    info = {
        'piano_version': __version__, 'class': model_name, 'init_args': init_args, 'files': names,
    }
    text = json.dumps(info, indent=1, default=_numpy_to_json)
    with open(get_save_path(dir_path, prefix, 'info'), 'w') as file:
        file.write(text)
    return dir_path


def _numpy_to_json(value):
    """The JSON form of numpy scalars, numpy arrays and pandas Indexes as Python values; others raise TypeError."""
    # longdouble.item() can return another NumPy scalar, causing recursive JSON conversion.
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.ndarray, pd.Index)):
        return value.tolist()
    raise TypeError(f"A {type(value).__name__} cannot be saved in a JSON file")


def _record_to_json(value):
    """The JSON form of a constructor argument, kept for the record only: as _numpy_to_json, else its repr."""
    try:
        return _numpy_to_json(value)
    except TypeError:
        return repr(value)


def as_record(init_args):
    """init_args (the constructor arguments) as JSON values: values JSON cannot hold become their repr."""
    return json.loads(json.dumps(init_args, default=_record_to_json))
