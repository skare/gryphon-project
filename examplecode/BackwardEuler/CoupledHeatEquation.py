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

"""Coupled heat-type system, backward Euler (FEniCSx / DOLFINx)."""

from pathlib import Path
import sys

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
from src.backwardEuler import backwardEuler

comm = MPI.COMM_WORLD
domain = mesh.create_rectangle(
    comm, [np.array([0.0, 0.0]), np.array([1.0, 1.0])], [49, 49], mesh.CellType.triangle
)

P1 = element("Lagrange", domain.topology.cell_type.name.lower(), 1)
ME = fem.functionspace(domain, mixed_element([P1, P1]))

q = ufl.TestFunction(ME)
q1, q2 = ufl.split(q)
U = ufl.TrialFunction(ME)
U1, U2 = ufl.split(U)


W = fem.Function(ME)
W.x.array[:] = 0.0
W.x.scatter_forward()
u, v_ = ufl.split(W)

t_c = fem.Constant(domain, default_scalar_type(0.0))
xc = ufl.SpatialCoordinate(domain)
domain_source = (
    0.1
    * t_c
    * ufl.exp(-((xc[0] - 0.7) * (xc[0] - 0.7) + (xc[1] - 0.5) * (xc[1] - 0.5)) / 0.01)
)

F1 = (-ufl.inner(ufl.grad(U1), ufl.grad(q1)) + U2 * q1 + domain_source * q1) * ufl.dx
F2 = (-ufl.inner(ufl.grad(U2), ufl.grad(q2)) - U1 * q2) * ufl.dx

fdim = domain.topology.dim - 1


def boundary_all(x):
    return np.full(x.shape[1], True, dtype=bool)


facets = mesh.locate_entities_boundary(domain, fdim, boundary_all)
dofs_u = fem.locate_dofs_topological(ME.sub(0), fdim, facets)
dofs_v = fem.locate_dofs_topological(ME.sub(1), fdim, facets)
bc_u = fem.dirichletbc(default_scalar_type(0.0), dofs_u, ME.sub(0))
bc_v = fem.dirichletbc(default_scalar_type(0.0), dofs_v, ME.sub(1))

T = [0, 10]
obj = backwardEuler(T, W, [F1, F2], tdf=[t_c], bcs=[bc_u, bc_v])

obj.parameters["verbose"] = True
obj.parameters["drawplot"] = False
obj.parameters["output"]["path"] = "CoupledHeatEquation_folder"
obj.parameters["output"]["statistics"] = True
obj.parameters["timestepping"]["dt"] = T[1] / 40.0

obj.solve()
