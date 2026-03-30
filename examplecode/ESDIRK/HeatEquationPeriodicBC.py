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

"""
Heat equation inspired by the legacy FEniCS periodic-boundary demo:

http://fenicsproject.org/documentation/dolfin/1.4.0/python/demo/documented/periodic/python/documentation.html

The original used ``FunctionSpace(..., constrained_domain=PeriodicBoundary())``.
Gryphon assembles standard ``LinearProblem`` objects and does **not** apply
multipoint constraints, so **true** x-periodicity is not reproduced here.

This port keeps the same source term and **Dirichlet** :math:`u=0` on
:math:`y \\in \\{0,1\\}`. On **x = 0** and **x = 1** we use the default
**homogeneous Neumann** (natural) condition instead of periodicity.

For full periodic coupling in FEniCSx, use ``dolfinx_mpc`` (or similar) and a
custom time integrator, or extend Gryphon to accept MPC-aware linear solves.
"""

from pathlib import Path
import sys

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
from src.ESDIRK import ESDIRK

comm = MPI.COMM_WORLD
domain = mesh.create_unit_square(comm, 39, 39)
V = fem.functionspace(domain, ("Lagrange", 1))

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

D = fem.Constant(domain, default_scalar_type(0.1))
t_c = fem.Constant(domain, default_scalar_type(0.0))
xc = ufl.SpatialCoordinate(domain)
domain_source = (
    10
    * ufl.sin(ufl.pi / 2 * t_c)
    * ufl.exp(-((xc[0] - 1.0) * (xc[0] - 1.0) + (xc[1] - 0.5) * (xc[1] - 0.5)) / 0.01)
)
rhs_form = -D * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + domain_source * v * ufl.dx

W = fem.Function(V)
W.interpolate(lambda x: np.zeros(x.shape[1]))

fdim = domain.topology.dim - 1


def boundary_top_bottom(x):
    return np.logical_or(np.isclose(x[1], 0.0), np.isclose(x[1], 1.0))


facets_tb = mesh.locate_entities_boundary(domain, fdim, boundary_top_bottom)
dofs_tb = fem.locate_dofs_topological(V, fdim, facets_tb)
zero_c = fem.Constant(domain, default_scalar_type(0.0))
bc_dirichlet = fem.dirichletbc(zero_c, dofs_tb, V)

T = [0, 1]
obj = ESDIRK(T, W, rhs_form, bcs=[bc_dirichlet], tdf=[t_c])

obj.parameters["verbose"] = True
obj.parameters["drawplot"] = True
obj.parameters["output"]["statistics"] = True
obj.parameters["output"]["path"] = "Heat_Equation_Relative_Path"
obj.parameters["output"]["reuseoutputfolder"] = True

obj.solve()
