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

The model factory: one row per implementation (MODEL_IMPLEMENTATIONS), keyed by the implementation name of the model
settings (piano.core.config.implementation_name), and build_network, which builds a row's torch module for a Config and
the encodings of the training data. The implementation is picked here, once, from the settings: the units and front ends
take the row's pieces (network, training plan, covariate numbering, inference batch size and context, extra AnnData
checks) and never ask which implementation they run. Nothing here prints or warns.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

from piano.core.adata_checks import check_exact_categorical_labels, check_one_adata
from piano.core.config import implementation_name
from piano.core.random_state import seeded_cpu_generator
from piano.core.scvi_mode import SCVI_INFERENCE_BATCH_SIZE
from piano.core.torch_settings import scvi_tools_backend_settings
from piano.core.training_plans import ExactScviTrainingPlan, PianoTrainingPlan, ScviTrainingPlan
from piano.models.base_models import Etude, EtudeMuTheta
from piano.models.scvi_models import EtudeSCVI, ExactEtudeSCVI
from piano.utils.covariates import encode_categorical_covariates, encode_categorical_covariates_as_pandas

# Cells per minibatch of the Composer's get_latent_representation, unless given (exact scVI mode:
# scvi_mode.SCVI_INFERENCE_BATCH_SIZE, scvi-tools' own)
DEFAULT_INFERENCE_BATCH_SIZE = 4096

# The model kwargs scVI mode's networks take; the others have no meaning in scVI's model and are not passed
SCVI_NETWORK_SETTINGS = (
    'n_hidden', 'latent_size', 'n_layers', 'dropout_rate', 'distribution', 'batchnorm_eps', 'batchnorm_momentum',
    'epsilon',
)


def piano_network_arguments(model_kwargs, config, encodings):
    """
    The keyword arguments of PIANO mode's networks (Etude, EtudeMuTheta): every model kwarg, and the sizes of the genes
    and covariate columns. config is unused: PIANO mode has no batch block.
    """
    return {
        **model_kwargs,
        'n_categorical_covariate_dims': encodings.n_categorical_dims,
        'n_total_covariate_dims': encodings.n_total_dims,
        'input_size': len(encodings.var_names),
    }


def scvi_network_arguments(model_kwargs, config, encodings):
    """
    The keyword arguments of scVI mode's networks (EtudeSCVI, ExactEtudeSCVI): the categorical covariates encoded with
    the batch first (without a batch column one batch for all cells and the others alone), the continuous covariates
    (raw values, as scvi-tools), the dispersion and the network settings scVI mode uses (SCVI_NETWORK_SETTINGS).
    """
    n_categories = encodings.n_categories
    if config.has_batch_column:
        n_batch, n_cats_per_cov = n_categories[0], n_categories[1:]
    else:
        n_batch, n_cats_per_cov = 1, n_categories
    return {
        'input_size': len(encodings.var_names), 'n_batch': n_batch, 'n_cats_per_cov': n_cats_per_cov,
        **{name: model_kwargs[name] for name in SCVI_NETWORK_SETTINGS},
        'n_continuous_cov': encodings.n_continuous_dims, 'dispersion': config.model.dispersion,
        'has_batch_column': config.has_batch_column,
    }


@dataclass(frozen=True)
class ModelImplementation:
    """One implementation: the classes and rules a front end uses for the settings that map to it."""
    # The torch module class, and the function giving its keyword arguments: (model kwargs, Config, Encodings) -> dict
    network: type
    network_arguments: Callable
    # The training plan class (piano.core.training_plans); a Composer keeps no plan instance, so its pickle holds none
    plan: type
    # The covariate numbering (piano.utils.covariates), passed to training_data.encode_covariates
    encode_categorical: Callable
    # Cells per minibatch of inference when the caller gives none, and the context manager factory its passes run in
    inference_batch_size: int
    inference_context: Callable
    # Extra training-AnnData checks (callables check(adatas, config)), passed to adata_checks' entry points
    adata_checks: tuple = ()


# Each implementation, by its name. A front end stores only the settings and looks its row up when it needs it, so
# a Composer pickle holds no factory, plan or function. Exact scVI mode's row keeps scvi-tools' random draws and order
# of operations (ExactEtudeSCVI, ExactScviTrainingPlan), numbers the categories in pandas' order as scvi-tools does,
# infers with scvi-tools' batch size and cuDNN settings, and needs one training AnnData with a label in every cell
MODEL_IMPLEMENTATIONS = {
    'piano-ksi-psi': ModelImplementation(
        network=Etude, network_arguments=piano_network_arguments, plan=PianoTrainingPlan,
        encode_categorical=encode_categorical_covariates, inference_batch_size=DEFAULT_INFERENCE_BATCH_SIZE,
        inference_context=nullcontext,
    ),
    'piano-mu-theta': ModelImplementation(
        network=EtudeMuTheta, network_arguments=piano_network_arguments, plan=PianoTrainingPlan,
        encode_categorical=encode_categorical_covariates, inference_batch_size=DEFAULT_INFERENCE_BATCH_SIZE,
        inference_context=nullcontext,
    ),
    'scvi': ModelImplementation(
        network=EtudeSCVI, network_arguments=scvi_network_arguments, plan=ScviTrainingPlan,
        encode_categorical=encode_categorical_covariates, inference_batch_size=DEFAULT_INFERENCE_BATCH_SIZE,
        inference_context=nullcontext,
    ),
    'scvi-exact': ModelImplementation(
        network=ExactEtudeSCVI, network_arguments=scvi_network_arguments, plan=ExactScviTrainingPlan,
        encode_categorical=encode_categorical_covariates_as_pandas, inference_batch_size=SCVI_INFERENCE_BATCH_SIZE,
        inference_context=scvi_tools_backend_settings, adata_checks=(check_one_adata, check_exact_categorical_labels),
    ),
}


def model_implementation(model_config):
    """The row of MODEL_IMPLEMENTATIONS for the model settings (a ModelConfig, checked at creation, so it has one)."""
    return MODEL_IMPLEMENTATIONS[implementation_name(model_config)]


def build_network(config, encodings, seed, model_kwargs=None):
    """
    Build the network of config's implementation for the encodings, with model_kwargs (default: config.model_kwargs; the
    Composer's prepare_model passes its overrides), on the CPU. Returns the network and torch's CPU generator state
    right after building it (a numpy uint8 array, which a pickle may hold; exact scVI mode trains on from it).

    With an integer seed, the initial weights come from a fork of the CPU generator seeded with seed, so they do not
    depend on earlier draws and the caller's generator is unchanged; with seed None, from (and advancing) the caller's
    generator. Only the CPU generator: the caller moves the network to its device afterwards.
    """
    row = model_implementation(config.model)
    if model_kwargs is None:
        model_kwargs = config.model_kwargs
    # The arguments are computed before the fork: they draw nothing
    arguments = row.network_arguments(model_kwargs, config, encodings)
    with seeded_cpu_generator(seed) as cpu_generator_state:
        network = row.network(**arguments)
        state = cpu_generator_state()
    return network, state
