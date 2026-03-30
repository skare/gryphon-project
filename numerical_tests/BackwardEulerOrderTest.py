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

"""Backward Euler temporal order check (reference: fine ESDIRK) — FEniCSx / DOLFINx."""

from pathlib import Path
import sys

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "source"))

from src.backwardEuler import backwardEuler
from src.ESDIRK import ESDIRK

comm = MPI.COMM_WORLD
domain = mesh.create_unit_square(comm, 29, 29)
V = fem.functionspace(domain, ("Lagrange", 1))

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

D = fem.Constant(domain, default_scalar_type(0.1))
t_c = fem.Constant(domain, default_scalar_type(0.0))
x = ufl.SpatialCoordinate(domain)
domain_source = 10 * ufl.sin(t_c) * ufl.exp(
    -((x[0] - 0.7) * (x[0] - 0.7) + (x[1] - 0.5) * (x[1] - 0.5)) / 0.01
)
rhs = -D * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + domain_source * v * ufl.dx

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

T = [0, 1.0]

W_exact = fem.Function(V)
W_exact.interpolate(lambda x: np.zeros(x.shape[1]))

exact_solver = ESDIRK(
    T,
    W_exact,
    rhs,
    bcs=[bc_left, bc_right],
    tdfBC=[boundary_t],
    tdf=[t_c],
)
exact_solver.parameters["timestepping"]["adaptive"] = False
exact_solver.parameters["verbose"] = comm.rank == 0
exact_solver.parameters["timestepping"]["dt"] = 1e-4
exact_solver.solve()

timestep_vector = [1e-4 * np.power(2, i) for i in range(0, 5)]
error_vector = []


def l2_error(reference: fem.Function, approx: fem.Function) -> float:
    diff = fem.Function(V)
    diff.x.array[:] = reference.x.array - approx.x.array
    diff.x.scatter_forward()
    sq = fem.assemble_scalar(fem.form(ufl.inner(diff, diff) * ufl.dx))
    return float(np.sqrt(comm.allreduce(sq, op=MPI.SUM)))


for dt in timestep_vector:
    W = fem.Function(V)
    W.interpolate(lambda x: np.zeros(x.shape[1]))

    obj = backwardEuler(
        T,
        W,
        rhs,
        bcs=[bc_left, bc_right],
        tdfBC=[boundary_t],
        tdf=[t_c],
    )
    obj.parameters["verbose"] = comm.rank == 0
    obj.parameters["timestepping"]["dt"] = dt
    obj.solve()

    error_vector.append(l2_error(W_exact, W))

result = np.polyfit(np.log(timestep_vector), np.log(error_vector), 1)
if comm.rank == 0:
    print(
        "Resulting order coefficient: "
        + str(result[0])
        + " should be close to 1.0 for Backward Euler."
    )
