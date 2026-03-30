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
Time-dependent Dirichlet data on tagged boundary facets (unit square).

Legacy version used ``dolfin_fine.xml.gz``. Here facet tags match that intent:

- tag 0: y = 0 and y = 1 — :math:`u = \\sin(\\pi t)`
- tag 1: x = 1 — :math:`u = -t`
- tag 2: x = 0 — :math:`u = t`

Gryphon updates ``.t`` on ``tdfBC`` entries with the stage time. We use small
hooks that copy that into the ``fem.Constant`` values passed to ``dirichletbc``.
"""

from pathlib import Path
import sys

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
from src.ESDIRK import ESDIRK


class _TimeToConstant:
    """Maps stage time ``t`` (set by Gryphon) into ``target.value = f(t)``."""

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
domain = mesh.create_unit_square(comm, 32, 32)
V = fem.functionspace(domain, ("Lagrange", 1))

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

rhs_form = -default_scalar_type(0.1) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

W = fem.Function(V)
W.interpolate(lambda x: np.zeros(x.shape[1]))

d0 = fem.Constant(domain, default_scalar_type(0.0))
d1 = fem.Constant(domain, default_scalar_type(0.0))
d2 = fem.Constant(domain, default_scalar_type(0.0))

fdim = domain.topology.dim - 1
boundary_facets = mesh.locate_entities_boundary(
    domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
)
midpoints = mesh.compute_midpoints(domain, fdim, boundary_facets)
tags = np.full(len(boundary_facets), -1, dtype=np.int32)
tol = 50 * np.finfo(np.float64).eps
for i, xi in enumerate(midpoints):
    if np.isclose(xi[0], 0.0, atol=tol):
        tags[i] = 2
    elif np.isclose(xi[0], 1.0, atol=tol):
        tags[i] = 1
    elif np.isclose(xi[1], 0.0, atol=tol) or np.isclose(xi[1], 1.0, atol=tol):
        tags[i] = 0
facet_tags = mesh.meshtags(domain, fdim, boundary_facets, tags)

bcs = []
for tag, g in ((0, d0), (1, d1), (2, d2)):
    tfacets = facet_tags.find(tag)
    if tfacets.size == 0:
        continue
    dofs = fem.locate_dofs_topological(V, fdim, tfacets)
    bcs.append(fem.dirichletbc(g, dofs, V))

hook0 = _TimeToConstant(d0, lambda t: np.sin(np.pi * t))
hook1 = _TimeToConstant(d1, lambda t: -t)
hook2 = _TimeToConstant(d2, lambda t: t)

T = [0.0, 5.0]
obj = ESDIRK(T, W, rhs_form, bcs=bcs, tdfBC=[hook0, hook1, hook2])

obj.parameters["verbose"] = True
obj.parameters["drawplot"] = True
obj.parameters["output"]["statistics"] = False
obj.parameters["timestepping"]["absolute_tolerance"] = 1e-4

obj.solve()
