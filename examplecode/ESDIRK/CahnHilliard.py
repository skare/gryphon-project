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

"""Cahn–Hilliard with DAE-style algebraic equation (FEniCSx / DOLFINx)."""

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
domain = mesh.create_unit_square(comm, 49, 49)

P1 = element("Lagrange", domain.topology.cell_type.name.lower(), 1)
V = fem.functionspace(domain, mixed_element([P1, P1]))

q = ufl.TestFunction(V)
v = ufl.split(q)[1]
q0 = ufl.split(q)[0]

rng = np.random.default_rng(seed=314)


def initial_c0(x):
    return 0.63 + 0.02 * (0.5 - rng.random(x.shape[1]))


def initial_c1(x):
    return np.zeros(x.shape[1])


u = fem.Function(V)
set_mixed_from_scalar_interpolants(V, u, (initial_c0, initial_c1))
c, mu = ufl.split(u)
c = ufl.variable(c)
f_bulk = 100 * c**2 * (1 - c) ** 2
dfdc = ufl.diff(f_bulk, c)
lmbda = fem.Constant(domain, default_scalar_type(1.0e-2))

f_weak = -ufl.inner(ufl.grad(mu), ufl.grad(q0)) * ufl.dx
g_weak = mu * v * ufl.dx - dfdc * v * ufl.dx - lmbda * ufl.inner(ufl.grad(c), ufl.grad(v)) * ufl.dx

T = [0, 5e-5]
myobj = ESDIRK(T, u, f_weak, g=g_weak)
myobj.parameters["timestepping"]["absolute_tolerance"] = 1e-2
myobj.parameters["timestepping"]["inconsistent_initialdata"] = True
myobj.parameters["verbose"] = True
myobj.parameters["drawplot"] = True
myobj.parameters["output"]["statistics"] = True

myobj.solve()
