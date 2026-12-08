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

The saved model, and the pickle writer and restricted unpickler that save and read it.

ModelState holds a network with its settings, encodings and training results. The model classes save it.
read_restricted_pickle reads back a model's state or a Composer. It unpickles only the globals a save holds
(ALLOWED_PICKLE_GLOBALS) and loads the tensors to a given device. Only load files you trust: this is not a sandbox.
"""

import copy
import dataclasses
import io
import pickle

import numpy as np
import torch
from torch import nn

from piano.core.config import Config
from piano.core.training_data import Encodings
from piano.models.base_models import Etude

# Error of every load for pickled tensor bytes that hold more than tensor data
TENSOR_BYTES_REFUSED_MESSAGE = (
    "piano refuses to load the tensors in this file: their bytes hold objects other than tensor data, which a file "
    "saved by piano does not hold, so this file was changed or written by another program. Only load files you trust: "
    "unpickling a file can run code."
)

# Every global (module, name) a save holds (a Composer pickle or a model's state), so the only ones a load unpickles.
# Recorded from Composers saved on master in every memory mode and model configuration, by both CLI entry points, and
# before #89 (tensors on a GPU), and for scVI mode (EtudeSCVI) in every memory mode and distribution. A new type stored
# in a save (or a new layer class of its model) must be added here, else load refuses it
ALLOWED_PICKLE_GLOBALS = frozenset({
    # Python: getattr rebuilds the model's bound methods (see _restricted_getattr)
    ('builtins', 'getattr'), ('collections', 'OrderedDict'),
    # numpy arrays and scalars
    ('numpy', 'dtype'), ('numpy', 'ndarray'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy._core.multiarray', 'scalar'),
    # pandas indexes
    ('pandas.core.indexes.base', 'Index'), ('pandas.core.indexes.base', '_new_Index'),
    # piano
    ('piano.models.base_models', 'Etude'), ('piano.models.base_models', 'EtudeMuTheta'),
    ('piano.models.scvi_models', 'EtudeSCVI'), ('piano.models.scvi_models', 'ExactEtudeSCVI'),
    ('piano.utils.composer', 'Composer'), ('piano.core.model_state', 'ModelState'),
    # The settings (Composer._config, ModelState.config)
    ('piano.core.config', 'Config'), ('piano.core.config', 'ModelConfig'), ('piano.core.config', 'DataConfig'),
    ('piano.core.config', 'TrainingConfig'), ('piano.core.config', 'OutputConfig'),
    # The encodings (Composer._encodings, ModelState.encodings); the training data (Composer._data) is never pickled
    ('piano.core.training_data', 'Encodings'),
    # torch tensors (torch.storage._load_from_bytes is replaced by _RestrictedUnpickler._load_tensor_bytes)
    ('torch._utils', '_rebuild_tensor_v2'), ('torch._utils', '_rebuild_parameter'),
    ('torch.storage', '_load_from_bytes'),
    # torch layer classes of the model (any number of each)
    ('torch.nn.modules.linear', 'Linear'), ('torch.nn.modules.batchnorm', 'BatchNorm1d'),
    ('torch.nn.modules.dropout', 'Dropout'), ('torch.nn.modules.activation', 'ReLU'),
    ('torch.nn.modules.activation', 'Softmax'), ('torch.nn.modules.container', 'Sequential'),
    ('torch.nn.modules.container', 'ModuleList'),  # EtudeSCVI's encoder and decoder layers
    # The device a Composer without a model will build it on (Composer._requested_device, a torch.device)
    ('torch', 'device'),
})
# The methods an Etude stores as bound-method attributes (_decode_latent, _nll_loss and forward, set in Etude.__init__
# by distribution and adversarial), which a pickle rebuilds as getattr(model, name)
_PICKLED_MODEL_METHODS = frozenset({
    '_decode_latent_nb', '_decode_latent_zinb', '_nll_loss_nb', '_nll_loss_zinb', '_forward_adv', '_forward_no_adv',
})
# Error of every load for a global outside ALLOWED_PICKLE_GLOBALS, filled in with its module and name
GLOBAL_REFUSED_MESSAGE = (
    "piano refuses to unpickle {module}.{name}: a file saved by piano holds only piano, torch, numpy and pandas "
    "objects, so this file was changed or written by another program. Only load files you trust: unpickling a file "
    "can run code."
)
# Error of every load for a pickled getattr other than a model method, filled in with the type and attribute name
GETATTR_REFUSED_MESSAGE = (
    "piano refuses to unpickle getattr({type_name}, {name!r}): a file saved by piano only gets the methods {methods} "
    "of its model, so this file was changed or written by another program. Only load files you trust: unpickling a "
    "file can run code."
)


def _restricted_getattr(obj, name):
    """
    Return obj's bound method name, if obj is an Etude and name is one of the methods it stores.

    This is the restricted unpickler's getattr. Any other request raises pickle.UnpicklingError. Plain getattr would let
    a pickle reach any object, for example os.system through Composer.__init__.__globals__.
    """
    if isinstance(obj, Etude) and name in _PICKLED_MODEL_METHODS:
        return getattr(obj, name)
    raise pickle.UnpicklingError(GETATTR_REFUSED_MESSAGE.format(
        type_name=type(obj).__name__, name=name, methods=', '.join(sorted(_PICKLED_MODEL_METHODS)),
    ))


class _RestrictedUnpickler(pickle.Unpickler):
    """
    Unpickle only what a piano save holds, with the tensors on a chosen device.

    Every load uses this unpickler, for a model's state and for a Composer. Any global outside ALLOWED_PICKLE_GLOBALS
    raises pickle.UnpicklingError before the pickle can call it. Pickled getattr reaches only the model's methods.

    torch rebuilds a pickled tensor with torch.load and no map_location, so a model pickled on a GPU would fail to
    unpickle on a machine without one ("Attempting to deserialize object on a CUDA device"). This unpickler loads the
    tensor bytes with map_location=device instead, and weights-only, so they cannot run code.
    """
    def __init__(self, file, device):
        super().__init__(file)
        self.device = device

    def find_class(self, module, name):
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(GLOBAL_REFUSED_MESSAGE.format(module=module, name=name))
        if (module, name) == ('torch.storage', '_load_from_bytes'):
            return self._load_tensor_bytes
        if (module, name) == ('builtins', 'getattr'):
            return _restricted_getattr
        return super().find_class(module, name)

    def _load_tensor_bytes(self, data):
        # The bytes of a pickled tensor hold only tensor data, so torch.load unpickles them weights-only: other objects
        # raise instead of running code (weights_only=False would let these bytes run any code)
        try:
            return torch.load(io.BytesIO(data), map_location=self.device, weights_only=True)
        except pickle.UnpicklingError as err:
            # torch's message suggests weights_only=False, which no load takes and which is unsafe
            raise pickle.UnpicklingError(TENSOR_BYTES_REFUSED_MESSAGE) from err


def write_pickle(path, obj):
    """
    Pickle obj to the file path.

    What obj pickles is up to its __getstate__, as for a Composer.
    """
    with open(path, 'wb') as file:
        pickle.dump(obj, file)


def read_restricted_pickle(path, device):
    """
    Return the object pickled in the file path, with its tensors on device.

    :raises pickle.UnpicklingError: for a global outside ALLOWED_PICKLE_GLOBALS, before the pickle can call it.
    """
    with open(path, 'rb') as file:
        return _RestrictedUnpickler(file, device).load()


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
    # The results of the last training call (TrainingResult): best epoch (1-based), each epoch's metrics, scVI's split
    # and the folder of its training files
    best_epoch: int | None = None
    history: dict | None = None
    train_indices: np.ndarray | None = None
    validation_indices: np.ndarray | None = None
    checkpoint_path: str | None = None

    def keep_training_result(self, config, result):
        """
        Store a finished training call's settings and results.

        The network already holds the call's final weights.

        :param config: The call's settings.
        :param result: The call's TrainingResult.
        """
        self.config = config
        self.best_epoch = result.best_epoch
        self.history = result.history
        self.train_indices = result.train_indices
        self.validation_indices = result.validation_indices
        self.checkpoint_path = result.checkpoint_path
        self.is_trained = True

    def cpu_copy(self):
        """
        Return a copy to pickle, with the network copied to the CPU so that the file loads without a GPU.

        This state and its network are left unchanged. The copy briefly holds a second copy of the network on its
        device, which is fine for piano's small networks.
        """
        return dataclasses.replace(self, network=copy.deepcopy(self.network).to('cpu'))
