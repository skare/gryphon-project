# Copyright (C) 2012-2026 - Knut Erik Skare
#
# This file shows an example of the usage of Gryphon.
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

"""Gray–Scott reaction–diffusion (FEniCSx / DOLFINx)."""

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

comm = MPI.COMM_WORLD
domain = mesh.create_rectangle(
    comm, [np.array([0.0, 0.0]), np.array([2.0, 2.0])], [49, 49], mesh.CellType.triangle
)

P1 = element("Lagrange", domain.topology.cell_type.name.lower(), 1)
V = fem.functionspace(domain, mixed_element([P1, P1]))

q = ufl.TestFunction(V)
q1, q2 = ufl.split(q)


def gray_scott_ic_u(x):
    vals = np.zeros(x.shape[1])
    for i in range(x.shape[1]):
        px, py = x[0, i], x[1, i]
        if 0.75 <= px <= 1.25 and 0.75 <= py <= 1.25:
            v = 0.25 * (np.sin(4 * np.pi * px) ** 2) * (np.sin(4 * np.pi * py) ** 2)
            vals[i] = 1.0 - 2.0 * v
        else:
            vals[i] = 1.0
    return vals


def gray_scott_ic_v(x):
    vals = np.zeros(x.shape[1])
    for i in range(x.shape[1]):
        px, py = x[0, i], x[1, i]
        if 0.75 <= px <= 1.25 and 0.75 <= py <= 1.25:
            vals[i] = 0.25 * (np.sin(4 * np.pi * px) ** 2) * (np.sin(4 * np.pi * py) ** 2)
    return vals


W = fem.Function(V)
set_mixed_from_scalar_interpolants(V, W, (gray_scott_ic_u, gray_scott_ic_v))
u, v_ = ufl.split(W)

Du = fem.Constant(domain, default_scalar_type(8.0e-5))
Dv = fem.Constant(domain, default_scalar_type(4.0e-5))
F_const = fem.Constant(domain, default_scalar_type(0.024))
k = fem.Constant(domain, default_scalar_type(0.06))

F1 = (-Du * ufl.inner(ufl.grad(u), ufl.grad(q1)) - u * (v_**2) * q1 + F_const * (1 - u) * q1) * ufl.dx
F2 = (-Dv * ufl.inner(ufl.grad(v_), ufl.grad(q2)) + u * (v_**2) * q2 - (F_const + k) * v_ * q2) * ufl.dx

T = [0, 2500]
obj = ESDIRK(T, W, [F1, F2])
obj.parameters["timestepping"]["absolute_tolerance"] = 1e-3
obj.parameters["verbose"] = True
obj.parameters["drawplot"] = True
obj.parameters["output"]["path"] = "GrayScott"
obj.parameters["output"]["statistics"] = True
obj.parameters["output"]["plot"] = False

obj.solve()
