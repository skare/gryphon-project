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

"""Heat equation on the unit square (FEniCSx / DOLFINx)."""

from pathlib import Path
import sys

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
from src.ESDIRK import ESDIRK

comm = MPI.COMM_WORLD
domain = mesh.create_unit_square(comm, 29, 29)
V = fem.functionspace(domain, ("Lagrange", 1))

u_trial = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

t_c = fem.Constant(domain, default_scalar_type(0.0))
D = fem.Constant(domain, default_scalar_type(0.1))
xc = ufl.SpatialCoordinate(domain)
domain_source = (
    10
    * ufl.sin(ufl.pi / 2 * t_c)
    * ufl.exp(-((xc[0] - 0.7) * (xc[0] - 0.7) + (xc[1] - 0.5) * (xc[1] - 0.5)) / 0.01)
)
rhs_form = -D * ufl.inner(ufl.grad(u_trial), ufl.grad(v)) * ufl.dx + domain_source * v * ufl.dx

W = fem.Function(V)
W.interpolate(lambda x: np.zeros(x.shape[1]))

fdim = domain.topology.dim - 1


def boundary_left(x):
    return np.isclose(x[0], 0.0)


def boundary_right(x):
    return np.isclose(x[0], 1.0)


left_facets = mesh.locate_entities_boundary(domain, fdim, boundary_left)
right_facets = mesh.locate_entities_boundary(domain, fdim, boundary_right)
left_dofs = fem.locate_dofs_topological(V, fdim, left_facets)
right_dofs = fem.locate_dofs_topological(V, fdim, right_facets)

boundary_t = fem.Constant(domain, default_scalar_type(0.0))
bc_left = fem.dirichletbc(boundary_t, left_dofs, V)
bc_right = fem.dirichletbc(default_scalar_type(0.0), right_dofs, V)

T = [0, 1]
obj = ESDIRK(
    T,
    W,
    rhs_form,
    bcs=[bc_left, bc_right],
    tdf=[t_c, boundary_t],
    tdfBC=[boundary_t],
)

obj.parameters["verbose"] = True
obj.parameters["drawplot"] = True
obj.parameters["output"]["statistics"] = False
obj.parameters["output"]["plot"] = False
obj.parameters["output"]["imgformat"] = "jpg"

obj.solve()
