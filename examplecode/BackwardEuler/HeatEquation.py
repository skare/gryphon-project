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
#
# Heat equation with backward Euler (FEniCSx / DOLFINx).
# Left Dirichlet u = t/5 (legacy ``Expression("t/5")``).

from pathlib import Path
import sys

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
from src.backwardEuler import backwardEuler


class _TimeToConstant:
    """Gryphon sets ``.t`` to stage time; we write ``target.value = f(t)``."""

    def __init__(self, target: fem.Constant, fn):
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "t", 0.0)
        self._apply()

    def _apply(self):
        y = self._fn(self.t)
        v = np.asarray(y, dtype=self._target.value.dtype)
        self._target.value = v

    def __setattr__(self, name, val):
        if name == "t":
            object.__setattr__(self, "t", float(val))
            self._apply()
        else:
            object.__setattr__(self, name, val)


comm = MPI.COMM_WORLD
domain = mesh.create_unit_square(comm, 99, 99)
V = fem.functionspace(domain, ("Lagrange", 1))

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

t_c = fem.Constant(domain, default_scalar_type(0.0))
D = fem.Constant(domain, default_scalar_type(0.1))
xc = ufl.SpatialCoordinate(domain)
domain_source = (
    10
    * ufl.sin(ufl.pi / 2 * t_c)
    * ufl.exp(-((xc[0] - 0.7) * (xc[0] - 0.7) + (xc[1] - 0.5) * (xc[1] - 0.5)) / 0.01)
)
rhs_form = -D * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + domain_source * v * ufl.dx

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

boundary_left_val = fem.Constant(domain, default_scalar_type(0.0))
hook_left = _TimeToConstant(boundary_left_val, lambda t: t / 5.0)
bc_left = fem.dirichletbc(boundary_left_val, left_dofs, V)
bc_right = fem.dirichletbc(default_scalar_type(0.0), right_dofs, V)

T = [0, 0.5]
obj = backwardEuler(
    T,
    W,
    rhs_form,
    bcs=[bc_left, bc_right],
    tdfBC=[hook_left],
    tdf=[t_c],
)

obj.parameters["verbose"] = True
obj.parameters["drawplot"] = False
obj.parameters["output"]["path"] = "HeatEquation"
obj.parameters["output"]["statistics"] = False
obj.parameters["timestepping"]["dt"] = 0.01

obj.solve()
