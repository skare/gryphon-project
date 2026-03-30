# Copyright (C) 2012-2026 - Knut Erik Skare
#
# This file is part of Gryphon.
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

import time as time
from datetime import timedelta
from functools import reduce

from ufl import derivative, dx, lhs, replace, rhs

from .gryphon_toolbox import _copy_function_values, gryphon_toolbox, linearStage, nonlinearStage, set_tdf_time


def _tdf_butcher_single(tdf_j):
    if tdf_j.__class__.__name__ == "CompiledExpression":
        raise RuntimeError(
            "Gryphon (FEniCSx): CompiledExpression is not supported. "
            "Use dolfinx.fem.Constant(mesh, t) for time in your forms."
        )
    return [tdf_j]


class backwardEuler(gryphon_toolbox):
    def __init__(self, T, u, f, bcs=[], tdf=[], tdfBC=[]):
        self.supportsAdaptivity = False

        gryphon_toolbox.__init__(self, T, u, f, bcs, tdf, tdfBC)

        self.parameters.add("method", "Backward Euler")
        self.parameters.set_range("method", {"Backward Euler"})

    def getLinearVariationalForms(self, X):
        self.tdfButcher = [_tdf_butcher_single(self.tdf[j]) for j in range(len(self.tdf))]

        if self.n == 1:
            L = [self.U * self.Q * dx - self.u * self.Q * dx]
            R = {}
            for k in range(0, len(self.tdf)):
                R[self.tdf[k]] = self.tdfButcher[k][0]

            L[0] -= self.DT * replace(self.f[0], R)

        else:
            L = [reduce((lambda x, y: x + y),
                        [self.U[alpha] * self.Q[alpha] * dx - self.u[alpha] * self.Q[alpha] * dx for alpha in
                         range(self.n)])]
            for alpha in range(0, self.n):
                R = {}
                for k in range(0, len(self.tdf)):
                    R[self.tdf[k]] = self.tdfButcher[k][0]

                L[0] -= self.DT * replace(self.f[alpha], R)
        return L

    def getNonlinearVariationalForms(self, X):
        self.tdfButcher = [_tdf_butcher_single(self.tdf[j]) for j in range(len(self.tdf))]

        if self.n == 1:
            L = [X[0] * self.Q * dx - self.u * self.Q * dx]
            replaceDict = {self.u: X[0]}
            for k in range(0, len(self.tdf)):
                replaceDict[self.tdf[k]] = self.tdfButcher[k][0]
            L[0] -= self.DT * replace(self.f[0], replaceDict)
        else:
            L = [reduce((lambda x, y: x + y),
                        [X[0][alpha] * self.Q[alpha] * dx - self.u[alpha] * self.Q[alpha] * dx for alpha in
                         range(self.n)])]
            for alpha in range(0, self.n):
                replaceDict = {self.u: X[0]}
                for k in range(len(self.tdf)):
                    replaceDict[self.tdf[k]] = self.tdfButcher[k][0]
                L[0] -= self.DT * replace(self.f[alpha], replaceDict)
        return L

    def solve(self):
        super(backwardEuler, self).solve()

        X = [self.u.copy()]

        if self.linear:
            l = self.getLinearVariationalForms(X)
            p = [linearStage(lhs(l[0]), rhs(l[0]), self.bcs, self._petsc_options)]
        else:
            l = self.getNonlinearVariationalForms(X)
            a = [derivative(l[0], X[0], self.U)]
            p = [nonlinearStage(l[0], X[0], a[0], self.bcs, self._comm)]

        self.figureHandling(Init=True)

        while True:
            timestepStart = time.time()

            for i in range(len(self.tdfButcher)):
                for j in range(0, 1):
                    set_tdf_time(self.tdfButcher[i][j], self.t + self.dt)

            for F in self.tdfBC:
                set_tdf_time(F, self.t + self.dt)

            if self.linear:
                p[0].solve(X[0])
            else:
                p[0].solve()

            _copy_function_values(self.u, X[0])
            self.t += self.dt
            self.nAcc += 1
            if self.parameters['verbose']:
                self.printProgress(self.estimateRuntime)

            self.figureHandling(Update=True)

            if self.breakTimeLoop:
                terminateReason = "Success"
                break

            self.timestepTimer = time.time() - timestepStart
            self.verifyStepsize()

        super(backwardEuler, self).terminateTimeLoop(terminateReason)

    def estimateRuntime(self):
        steps = (self.tend - self.t) / self.dt
        return str(timedelta(seconds=round(self.timestepTimer * steps)))
