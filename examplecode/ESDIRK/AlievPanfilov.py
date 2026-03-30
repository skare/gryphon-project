# coding: utf-8
"""
Aliev–Panfilov model (3D), FEniCSx / DOLFINx.

Original demo used a compiled C++ expression for cell-wise diffusion;
here the tensor is diagonal constant (same numeric values everywhere).

Article: https://www.sciencedirect.com/science/article/pii/0960077995000895
"""
# Copyright (C) 2015 Vladimir Zverev (vladimir.zverev@urfu.ru, Ural Federal University)
# Copyright (C) 2012-2026 - Knut Erik Skare
#
# Gryphon is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Gryphon is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with Gryphon. If not, see <http://www.gnu.org/licenses/>.

from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

_repo = Path(__file__).resolve().parents[2]
_ex = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo / "source"))
sys.path.insert(0, str(_ex))
from mixed_interpolate import set_mixed_from_scalar_interpolants
from src.ESDIRK import ESDIRK


def set_output_dir():
    return "./Results/_" + datetime.today().strftime("%y_%m_%d_%H_%M")


def initial_phi(x):
    vals = np.zeros(x.shape[1])
    z = x[2]
    mask = (z >= 0.0) & (z <= 0.25)
    vals[mask] = 1.0
    return vals


def initial_r(x):
    return np.zeros(x.shape[1])


if __name__ == "__main__":
    output_dir = str(set_output_dir())

    comm = MPI.COMM_WORLD
    domain = mesh.create_box(
        comm,
        [
            np.array([0.0, 0.0, 0.0], dtype=np.float64),
            np.array([1.0, 1.0, 4.0], dtype=np.float64),
        ],
        [2, 2, 8],
    )

    P1 = element("Lagrange", domain.topology.cell_type.name.lower(), 1)
    ME = fem.functionspace(domain, mixed_element([P1, P1]))
    q = ufl.TestFunction(ME)
    q1, q2 = ufl.split(q)

    W = fem.Function(ME)
    set_mixed_from_scalar_interpolants(ME, W, (initial_phi, initial_r))
    phi, r = ufl.split(W)

    beta_t = 13
    d_along_dimensional = 0.3
    d_across_dimensional = 0.033
    d_along = d_along_dimensional * beta_t
    d_across = d_across_dimensional * beta_t
    alpha = fem.Constant(domain, default_scalar_type(0.01))
    b = fem.Constant(domain, default_scalar_type(0.15))
    c = fem.Constant(domain, default_scalar_type(8))
    gamma = fem.Constant(domain, default_scalar_type(0.002))
    mu_1 = fem.Constant(domain, default_scalar_type(0.2))
    mu_2 = fem.Constant(domain, default_scalar_type(0.3))

    D = ufl.as_matrix(
        (
            (d_across, 0, 0),
            (0, d_across, 0),
            (0, 0, d_along),
        )
    )

    F1 = (
        -ufl.inner(D * ufl.grad(phi), ufl.grad(q1))
        + c * phi * (phi - alpha) * (1 - phi) * q1
        - r * phi * q1
    ) * ufl.dx
    F2 = (gamma + r * mu_1 / (mu_2 + phi)) * (-r - c * phi * (phi - b - 1)) * q2 * ufl.dx

    T = [0, 10]
    obj = ESDIRK(T, W, [F1, F2])
    obj.parameters["timestepping"]["absolute_tolerance"] = 1e-3
    obj.parameters["verbose"] = True
    obj.parameters["drawplot"] = False
    obj.parameters["output"]["reuseoutputfolder"] = True
    obj.parameters["output"]["path"] = output_dir
    obj.parameters["output"]["statistics"] = True
    obj.parameters["output"]["plot"] = True

    obj.solve()
