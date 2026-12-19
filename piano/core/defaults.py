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

# Model and command-line defaults. Keep the dictionaries used by build_config limited to settings
# for which an explicit None means "use the mode default". Other arguments have Python defaults.
MIN_KLD_WEIGHT = 0.0
MIN_ADV_WEIGHT = 0.5
MAX_ADV_WEIGHT = 0.5
SHUFFLE = True
PIANO_DISTRIBUTION = 'nb'
SCVI_DISTRIBUTION = 'zinb'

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
    # The network's numerical constants: torch's batch normalization defaults, and the floor of the posterior's standard
    # deviation
    'batchnorm_eps': 1e-5,
    'batchnorm_momentum': 0.1,
    'epsilon': 1e-5,
}

# Settings in scVI mode when not passed: those of scvi.model.SCVI and its train() in scvi-tools 1.4.2, except the
# architecture (PIANO mode's), the batch size and the matmul precision (larger and faster, with equivalent results).
# max_epochs is scvi_max_epochs(number of cells). piano trains on every gene it is given in both modes, as scVI does
SCVI_DEFAULTS = {
    # PIANO mode's network: 3 hidden layers of 256 units and 32 latent dimensions, larger than scvi-tools' default of
    # 1 x 128 with 10, which is rarely used as is; for larger datasets such as whole-brain integrations, 4 x 512 is
    # recommended
    'n_hidden': 256,
    'n_layers': 3,
    'latent_size': 32,
    'adversarial': False,
    'batch_size': 512,  # scvi-tools: 128
    'lr': 1e-3,
    'weight_decay': 1e-6,
    'max_kld_weight': 1.0,
    'n_annealing_epochs': 400,
    'drop_last': False,
    'early_stopping': False,
    'min_delta': 0.0,
    'patience': 45,
    'matmul_precision': 'high',  # TF32 on Ampere and newer GPUs; scvi-tools trains in FP32
    # scvi-tools' batch normalization constants, and its var_eps, added to the posterior variance
    'batchnorm_eps': 1e-3,
    'batchnorm_momentum': 0.01,
    'epsilon': 1e-4,
}

# Python SCVI uses scvi-tools' batch size, precision, and gene dispersion in both modes.
# The CLI uses the batch size and precision in SCVI_DEFAULTS, except for precision in exact mode.
SCVI_PYTHON_BATCH_SIZE = 128
SCVI_PYTHON_MATMUL_PRECISION = 'highest'
SCVI_PYTHON_DISPERSION = 'gene'
SCVI_CLI_DISPERSION = 'gene-batch'
EXACT_SCVI_DEFAULTS = {**SCVI_DEFAULTS, 'matmul_precision': SCVI_PYTHON_MATMUL_PRECISION}

# The settings left as None that each implementation fills in, by implementation name (implementation_name): the mode's
# defaults, and whether to compile the training step (exact scVI mode's training is bit-identical to scvi-tools' only
# uncompiled)
DEFAULTS_BY_IMPLEMENTATION = {
    'piano-ksi-psi': {**PIANO_DEFAULTS, 'compile_model': True},
    'piano-mu-theta': {**PIANO_DEFAULTS, 'compile_model': True},
    'scvi': {**SCVI_DEFAULTS, 'compile_model': True},
    'scvi-exact': {**EXACT_SCVI_DEFAULTS, 'compile_model': False},
}
