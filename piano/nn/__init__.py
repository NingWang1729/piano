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

from ._base import Etude
from ._piano import EtudeKsiPsi, EtudeMuTheta, GradReverse, grad_reverse
from ._scvi import EtudeSCVI, ExactEtudeSCVI

__all__ = ['Etude', 'EtudeKsiPsi', 'EtudeMuTheta', 'EtudeSCVI', 'ExactEtudeSCVI', 'GradReverse', 'grad_reverse']
