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
"""

# Tests of the model classes' load_weights(path): the weights files training writes, and torch.save of the module's
# state dict, load into a model built with the same settings on the same genes; inference uses them and train() trains
# on from them (a fine-tune: the optimizer, warm-ups and random state start again, as in a second train() call). Files
# that do not fit raise before any weight changes. load_weights chooses the model's device as load() does.

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 64
N_GENES = 12
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
TRAINING = {'max_epochs': 2, 'batch_size': 16, 'accelerator': 'cpu'}
CLASSES = {'SCVI': piano.model.SCVI, 'PIANO': piano.model.PIANO}
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
# The trained models below trained on the CPU, so a new model compares latents with them on the CPU too: load_weights
# would otherwise move it to a GPU, where the latents may differ in the last bits
ON_CPU = {'accelerator': 'cpu'}


def make_adata(seed=0, genes=None, batches=('a', 'b')):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': np.resize(list(batches), N_CELLS)}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = genes if genes is not None else [f'gene_{i}' for i in range(N_GENES)]
    return adata


@pytest.fixture(params=list(CLASSES))
def model_class(request):
    return CLASSES[request.param]


def make_model(model_class, adata=None, **kwargs):
    return model_class(make_adata() if adata is None else adata, batch_key='batch', **{**SMALL, **kwargs})


@pytest.fixture
def trained_dir(model_class, tmp_path):
    """A model trained for 3 epochs with every training file written, and its checkpoint folder."""
    model = make_model(model_class)
    model.train(**{**TRAINING, 'max_epochs': 3}, checkpoint_dir=str(tmp_path / 'run'), checkpoint_epochs=[1, 2, 3])
    return model, tmp_path / 'run'


def latent(model):
    return model.get_latent_representation()


def weights_of(model):
    return {key: value.clone() for key, value in model.module.state_dict().items()}


def assert_same_weights(first, second):
    assert first.keys() == second.keys()
    for key in first:
        assert torch.equal(first[key].cpu(), second[key].cpu()), key


# ---------------------------------------------------------------------------
# Weights files load, and inference and training use them
# ---------------------------------------------------------------------------
def test_final_weights_give_the_trained_models_latents(model_class, trained_dir):
    model, folder = trained_dir
    other = make_model(model_class, random_seed=1)
    other.load_weights(folder / 'model_checkpoint.pt', **ON_CPU)

    np.testing.assert_array_equal(latent(other), latent(model))


@pytest.mark.parametrize('name', ['model_last.pt', 'model_best.pt', 'model_epochs=1.pt', 'model_epochs=2.pt'])
def test_each_training_weights_file_loads(model_class, trained_dir, name):
    _, folder = trained_dir
    other = make_model(model_class)
    other.load_weights(str(folder / name))

    assert_same_weights(weights_of(other), torch.load(folder / name, weights_only=True))


def test_train_after_load_weights_fine_tunes_as_a_second_call(model_class, tmp_path):
    # Every call reseeds from the construction seed and restarts the optimizer and warm-ups, so training the loaded
    # weights equals the original model's second call, bit for bit (uncompiled, on the CPU)
    original = make_model(model_class)
    original.train(**TRAINING, checkpoint_dir=str(tmp_path / 'run'))
    loaded = make_model(model_class)
    loaded.load_weights(tmp_path / 'run' / 'model_checkpoint.pt', **ON_CPU)

    original.train(**TRAINING)
    loaded.train(**TRAINING)
    np.testing.assert_array_equal(latent(loaded), latent(original))


def test_module_state_dict_round_trip(model_class, trained_dir, tmp_path):
    model, _ = trained_dir
    torch.save(model.module.state_dict(), tmp_path / 'weights.pt')
    other = make_model(model_class)
    other.load_weights(tmp_path / 'weights.pt', **ON_CPU)
    np.testing.assert_array_equal(latent(other), latent(model))


def test_load_weights_after_load(model_class, trained_dir, tmp_path):
    # A loaded model is built again from its settings, so its tensors are a new model's
    model, folder = trained_dir
    make_model(model_class).save(tmp_path / 'untrained')
    loaded = model_class.load(tmp_path / 'untrained', adata=make_adata(), accelerator='cpu')
    loaded.load_weights(folder / 'model_checkpoint.pt')  # Stays on the CPU that load() chose
    np.testing.assert_array_equal(latent(loaded), latent(model))


def test_state_after_load_weights(model_class, trained_dir):
    # The weights count as trained; the best epoch and the split belonged to a train() call whose weights are gone
    model, folder = trained_dir
    history = model.history
    model.load_weights(folder / 'model_epochs=1.pt')  # Stays on the CPU that train() chose

    assert model.is_trained
    assert model.best_epoch is None
    assert model.train_indices is None and model.validation_indices is None
    # The history is kept (PIANO keeps none)
    if history is None:
        assert model.history is None
    else:
        assert model.history.keys() == history.keys()


def test_save_and_load_after_load_weights(model_class, trained_dir, tmp_path):
    # The migration workflow: load weights into a new model, save it, and load the save
    model, folder = trained_dir
    other = make_model(model_class)
    other.load_weights(folder / 'model_checkpoint.pt')
    other.save(tmp_path / 'saved')
    loaded = model_class.load(tmp_path / 'saved', adata=make_adata(), accelerator='cpu')

    np.testing.assert_array_equal(latent(loaded), latent(model))
    assert loaded.is_trained and loaded.best_epoch is None


def test_untrained_model_counts_as_trained_after_load_weights(model_class, trained_dir):
    _, folder = trained_dir
    other = make_model(model_class)
    assert not other.is_trained
    other.load_weights(folder / 'model_checkpoint.pt')
    assert other.is_trained and other.best_epoch is None


def test_genes_named_like_missing_values_or_numbers_match(model_class, tmp_path):
    # var_names.csv is read with every name as written: 'NA' and '1' are no missing value or number
    genes = ['NA', '1', 'None', 'nan'] + [f'gene_{i}' for i in range(N_GENES - 4)]
    model = make_model(model_class, make_adata(genes=genes))
    model.train(**TRAINING, checkpoint_dir=str(tmp_path / 'run'))
    other = make_model(model_class, make_adata(genes=genes))
    other.load_weights(tmp_path / 'run' / 'model_checkpoint.pt', **ON_CPU)
    np.testing.assert_array_equal(latent(other), latent(model))


# ---------------------------------------------------------------------------
# Files that do not fit raise a ValueError naming the file, and change no weight
# ---------------------------------------------------------------------------
def assert_refused(model, path, match):
    before, device = weights_of(model), model.device
    with pytest.raises(ValueError, match=match) as error:
        model.load_weights(path)
    assert str(path) in str(error.value)
    assert_same_weights(weights_of(model), before)
    assert model.device == device
    # torch's own advice would let the file run code
    assert 'weights_only=False' not in str(error.value)


@pytest.mark.parametrize('kwargs', [{'n_hidden': 16}, {'n_latent': 3}], ids=['n_hidden', 'n_latent'])
def test_weights_of_another_network_raise(model_class, trained_dir, kwargs):
    _, folder = trained_dir
    assert_refused(make_model(model_class, **kwargs), folder / 'model_checkpoint.pt', 'does not fit this model')


def test_weights_of_another_number_of_categories_raise(model_class, trained_dir):
    _, folder = trained_dir
    other = make_model(model_class, make_adata(batches=('a', 'b', 'c')))
    assert_refused(other, folder / 'model_checkpoint.pt', 'does not fit this model')


def test_weights_of_other_genes_raise(model_class, trained_dir):
    # The same number of genes, so the tensors fit by shape; var_names.csv beside the file tells the genes apart
    _, folder = trained_dir
    other = make_model(model_class, make_adata(genes=[f'other_{i}' for i in range(N_GENES)]))
    assert_refused(other, folder / 'model_checkpoint.pt', 'lists other genes than this model')


def test_weights_of_another_number_of_genes_name_the_genes(model_class, trained_dir):
    # The shapes differ too, but the genes are the clearer cause and fix
    _, folder = trained_dir
    adata = make_adata()
    more_genes = ad.AnnData(X=csr_matrix(np.ones((N_CELLS, N_GENES + 2), dtype=np.float32)), obs=adata.obs)
    more_genes.var_names = [*adata.var_names, 'extra_1', 'extra_2']
    assert_refused(make_model(model_class, more_genes), folder / 'model_checkpoint.pt',
                   'lists other genes than this model')


def test_a_folder_names_load(model_class, trained_dir, tmp_path):
    # The folder save() wrote is a likely mistake: the error names load() for it
    model, _ = trained_dir
    model.save(tmp_path / 'saved')
    assert_refused(make_model(model_class), tmp_path / 'saved', rf'is a folder.*{model_class.__name__}\.load')


def test_weights_of_the_other_class_raise(trained_dir):
    model, folder = trained_dir
    other_class = piano.model.PIANO if isinstance(model, piano.model.SCVI) else piano.model.SCVI
    assert_refused(make_model(other_class), folder / 'model_checkpoint.pt', "does not hold this model's weights")


def test_file_with_other_objects_is_refused(model_class, tmp_path):
    # Read weights-only: a pickled object other than tensors and plain values is never built
    torch.save({'weights': pd.Series([1.0])}, tmp_path / 'objects.pt')
    assert_refused(make_model(model_class), tmp_path / 'objects.pt', 'other than the plain values and tensors')


def test_file_without_tensors_is_refused(model_class, tmp_path):
    torch.save({'lr': 0.1}, tmp_path / 'values.pt')
    assert_refused(make_model(model_class), tmp_path / 'values.pt', "not a network's weights")


def test_missing_file_raises(model_class, tmp_path):
    assert_refused(make_model(model_class), tmp_path / 'none.pt', 'There is no file')


# ---------------------------------------------------------------------------
# Devices: load_weights chooses the model's device as load() does
# ---------------------------------------------------------------------------
@GPU
def test_weights_written_on_a_gpu_load_into_a_cpu_model_and_back(model_class, tmp_path):
    gpu_model = make_model(model_class)
    gpu_model.train(**{**TRAINING, 'accelerator': 'gpu'}, checkpoint_dir=str(tmp_path / 'gpu'))
    cpu_model = make_model(model_class)
    cpu_model.load_weights(tmp_path / 'gpu' / 'model_checkpoint.pt', accelerator='cpu')
    assert cpu_model.device.type == 'cpu'
    assert_same_weights(weights_of(cpu_model), weights_of(gpu_model))

    torch.save(cpu_model.module.state_dict(), tmp_path / 'cpu.pt')
    gpu_model.load_weights(tmp_path / 'cpu.pt')
    assert gpu_model.device.type == 'cuda'
    assert_same_weights(weights_of(gpu_model), weights_of(cpu_model))


@pytest.fixture
def no_gpu(monkeypatch):
    """Pretend that no CUDA GPU is available, so the CPU rules are tested on GPU nodes too."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


# The training settings without an accelerator, so train() uses the device chosen earlier, if any
TRAINING_ON_THE_CHOSEN_DEVICE = {'max_epochs': 1, 'batch_size': 16}


@GPU
def test_load_weights_puts_a_new_model_on_the_gpu(model_class, trained_dir):
    # A new model moves to the GPU, so inference after load_weights runs there
    _, folder = trained_dir
    other = make_model(model_class)
    other.load_weights(folder / 'model_checkpoint.pt')
    assert other.device.type == 'cuda'


@GPU
@pytest.mark.parametrize('accelerator', ['cpu', 'CPU'])
def test_load_weights_on_the_cpu_keeps_the_model_there(model_class, trained_dir, accelerator):
    _, folder = trained_dir
    other = make_model(model_class)
    other.load_weights(folder / 'model_checkpoint.pt', accelerator=accelerator)
    assert other.device.type == 'cpu'


@GPU
def test_load_weights_takes_a_gpu_index(model_class, trained_dir):
    _, folder = trained_dir
    other = make_model(model_class)
    other.load_weights(folder / 'model_checkpoint.pt', device=0)
    assert other.device == torch.device('cuda:0')


@GPU
def test_load_weights_gives_the_latents_of_load(model_class, trained_dir, tmp_path):
    # Both on the GPU: the same weights give the same latents, whether loaded from a save or a weights file
    model, folder = trained_dir
    model.save(tmp_path / 'saved')
    loaded = model_class.load(tmp_path / 'saved', adata=make_adata())
    other = make_model(model_class)
    other.load_weights(folder / 'model_checkpoint.pt')

    assert loaded.device.type == other.device.type == 'cuda'
    np.testing.assert_array_equal(latent(other), latent(loaded))


@GPU
@pytest.mark.parametrize('accelerator, device_type', [('cpu', 'cpu'), ('gpu', 'cuda')])
def test_the_device_load_weights_chose_sticks_for_train(model_class, trained_dir, accelerator, device_type):
    _, folder = trained_dir
    other = make_model(model_class)
    other.load_weights(folder / 'model_checkpoint.pt', accelerator=accelerator)
    other.train(**TRAINING_ON_THE_CHOSEN_DEVICE)
    assert other.device.type == device_type


@GPU
def test_load_weights_keeps_the_device_train_chose(model_class, trained_dir):
    # The model trained with accelerator='cpu'; load_weights with both arguments at 'auto' keeps that choice, as a
    # later train() call would
    model, folder = trained_dir
    model.load_weights(folder / 'model_epochs=1.pt')
    assert model.device.type == 'cpu'


@GPU
@pytest.mark.parametrize('memory_mode, fallback', [('GPU', 'CPU'), ('SparseGPU', 'SparseCPU')])
def test_load_weights_on_the_cpu_moves_a_gpu_memory_mode_to_the_cpu(model_class, trained_dir, memory_mode, fallback):
    # As load(accelerator='cpu'): the model then trains on the CPU in the CPU memory mode of the same layout, where
    # train(accelerator='cpu') would raise for the GPU memory mode it was built with
    _, folder = trained_dir
    other = make_model(model_class, memory_mode=memory_mode)
    with pytest.warns(UserWarning, match=fallback):
        other.load_weights(folder / 'model_checkpoint.pt', accelerator='cpu')
    other.train(**TRAINING_ON_THE_CHOSEN_DEVICE)
    assert other.device.type == 'cpu'


def test_load_weights_without_a_gpu_uses_the_cpu_with_a_warning(model_class, trained_dir, no_gpu):
    _, folder = trained_dir
    other = make_model(model_class)
    with pytest.warns(UserWarning, match="accelerator='cpu'"):
        other.load_weights(folder / 'model_checkpoint.pt')
    assert other.device.type == 'cpu'


def test_load_weights_on_the_cpu_does_not_warn_without_a_gpu(model_class, trained_dir, no_gpu):
    _, folder = trained_dir
    other = make_model(model_class)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        other.load_weights(folder / 'model_checkpoint.pt', accelerator='cpu')


@pytest.mark.parametrize('kwargs, error, match', [
    ({'accelerator': 'gpu'}, ValueError, 'accelerator'),
    ({'accelerator': 'cpu', 'device': 0}, ValueError, 'device'),
    ({'device': 'first'}, ValueError, 'device'),
    ({'accelerator': 'tpu'}, NotImplementedError, 'accelerator'),
    ({'accelerator': 'quantum'}, ValueError, 'accelerator'),
], ids=['gpu', 'cpu_with_index', 'bad_device', 'tpu', 'unknown'])
def test_device_requests_this_machine_cannot_run_raise_before_any_change(model_class, tmp_path, no_gpu, kwargs,
                                                                          error, match):
    # As load(): the request raises before the file is read (here a missing file, whose error would name no device),
    # with no warning, and the model keeps its weights
    other = make_model(model_class)
    before = weights_of(other)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(error, match=match):
            other.load_weights(tmp_path / 'none.pt', **kwargs)
    assert_same_weights(weights_of(other), before)
    assert other.device.type == 'cpu'


@GPU
def test_load_weights_keeps_the_gpu_train_chose(model_class, trained_dir):
    # train(devices=[0]) keeps devices=[0], one GPU index, which load_weights follows
    _, folder = trained_dir
    other = make_model(model_class)
    other.train(**{**TRAINING_ON_THE_CHOSEN_DEVICE, 'devices': [0]})
    other.load_weights(folder / 'model_checkpoint.pt')
    assert other.device == torch.device('cuda:0')


@GPU
@pytest.mark.parametrize('memory_mode', [None, 'GPU', 'SparseGPU'])
def test_load_weights_on_the_cpu_after_training_in_gpu_memory_raises(model_class, trained_dir, memory_mode):
    # The training data stay in GPU memory for later train() calls, which could no longer use them on the CPU
    _, folder = trained_dir
    other = make_model(model_class, memory_mode=memory_mode)
    other.train(**{**TRAINING_ON_THE_CHOSEN_DEVICE, 'accelerator': 'gpu'})
    before = weights_of(other)
    with pytest.raises(ValueError, match='memory_mode'):
        other.load_weights(folder / 'model_checkpoint.pt', accelerator='cpu')
    assert_same_weights(weights_of(other), before)
    assert other.device.type == 'cuda'
    other.train(**TRAINING_ON_THE_CHOSEN_DEVICE)  # Still trains on the GPU


@GPU
def test_latents_after_load_weights_on_the_cpu(model_class, trained_dir):
    # A model built on a GPU machine with the default memory mode, moved to the CPU before it trained
    model, folder = trained_dir
    other = make_model(model_class, memory_mode=None)
    other.load_weights(folder / 'model_checkpoint.pt', accelerator='cpu')
    np.testing.assert_array_equal(latent(other), latent(model))


@GPU
def test_load_weights_on_the_gpu_replaces_the_cpu_train_chose(model_class, trained_dir):
    # The model trained with accelerator='cpu'; a call that chooses a device replaces that choice
    model, folder = trained_dir
    model.load_weights(folder / 'model_checkpoint.pt', accelerator='gpu')
    model.train(**TRAINING_ON_THE_CHOSEN_DEVICE)
    assert model.device.type == 'cuda'
