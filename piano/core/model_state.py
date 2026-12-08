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

The saved model: the pickle writer and the restricted unpickler that reads a save back.

read_restricted_pickle unpickles only the globals a save holds (ALLOWED_PICKLE_GLOBALS) and loads the tensors to a given
device. Only load files you trust: this is not a sandbox.
"""

import io
import pickle

import torch

from piano.models.base_models import Etude

# Error of Composer.load for pickled tensor bytes that hold more than tensor data
TENSOR_BYTES_REFUSED_MESSAGE = (
    "Composer.load refuses to load the tensors in this file: their bytes hold objects other than tensor data, which a "
    "Composer saved by Composer.save does not hold, so this file was changed or written by another program. Only load "
    "files you trust: unpickling a file can run code."
)

# Every global (module, name) a Composer pickle holds, so the only ones Composer.load unpickles. Recorded from Composers
# saved on master in every memory mode and model configuration, by both CLI entry points, and before #89 (tensors on a
# GPU), and for scVI mode (EtudeSCVI) in every memory mode and distribution. A new type stored in a Composer (or a new
# layer class of its model) must be added here, else load refuses it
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
    ('piano.utils.composer', 'Composer'),
    # The Composer's settings (Composer._config)
    ('piano.core.config', 'Config'), ('piano.core.config', 'ModelConfig'), ('piano.core.config', 'DataConfig'),
    ('piano.core.config', 'TrainingConfig'), ('piano.core.config', 'OutputConfig'),
    # The Composer's encodings (Composer._encodings); its training data (Composer._data) is never pickled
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
# Error of Composer.load for a global outside ALLOWED_PICKLE_GLOBALS, filled in with its module and name
GLOBAL_REFUSED_MESSAGE = (
    "Composer.load refuses to unpickle {module}.{name}: a Composer saved by Composer.save holds only piano, torch, "
    "numpy and pandas objects, so this file was changed or written by another program. Only load files you trust: "
    "unpickling a file can run code."
)
# Error of Composer.load for a pickled getattr other than a model method, filled in with the type and attribute name
GETATTR_REFUSED_MESSAGE = (
    "Composer.load refuses to unpickle getattr({type_name}, {name!r}): a Composer saved by Composer.save only gets "
    "the methods {methods} of its model, so this file was changed or written by another program. Only load files you "
    "trust: unpickling a file can run code."
)


def _restricted_getattr(obj, name):
    """
    The getattr of Composer.load's unpickler: returns the bound method name of an Etude if it is one the model stores
    (_PICKLED_MODEL_METHODS), else raises pickle.UnpicklingError. Plain getattr would let a pickle reach any object,
    e.g. os.system through Composer.__init__.__globals__.
    """
    if isinstance(obj, Etude) and name in _PICKLED_MODEL_METHODS:
        return getattr(obj, name)
    raise pickle.UnpicklingError(GETATTR_REFUSED_MESSAGE.format(
        type_name=type(obj).__name__, name=name, methods=', '.join(sorted(_PICKLED_MODEL_METHODS)),
    ))


class _RestrictedUnpickler(pickle.Unpickler):
    """
    Unpickle only what a piano save holds, with the tensors on a chosen device.

    Any global outside ALLOWED_PICKLE_GLOBALS raises pickle.UnpicklingError before the pickle can call it. Pickled
    getattr reaches only the model's methods.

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
            # torch's message suggests weights_only=False, which Composer.load does not take and which is unsafe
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
