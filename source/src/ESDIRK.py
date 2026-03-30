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

import time
from datetime import timedelta
from functools import reduce

import numpy as np
import ufl
from ufl import action, derivative, dx, lhs, replace, rhs

from .ESDIRK_tables import getTable
from .gryphon_toolbox import (
    _assign_dt,
    _copy_function_values,
    gryphon_toolbox,
    linearStage,
    nonlinearStage,
    set_tdf_time,
)


def _tdf_butcher_column(tdf_j, s: int):
    """One Butcher-tableau column per stage (legacy CompiledExpression not supported)."""
    col = []
    for _ in range(s):
        if tdf_j.__class__.__name__ == "CompiledExpression":
            raise RuntimeError(
                "Gryphon (FEniCSx): CompiledExpression is not supported. "
                "Use dolfinx.fem.Constant(mesh, t) for time in your forms."
            )
        col.append(tdf_j)
    return col


class ESDIRK(gryphon_toolbox):
    def __init__(self, T, u, f, g=[], bcs=[], tdf=[], tdfBC=[]):
        self.supportsAdaptivity = True

        gryphon_toolbox.__init__(self, T, u, f, bcs, tdf, tdfBC)

        self.parameters.add("method", "ESDIRK43a")
        self.parameters.set_range("method", {"ESDIRK43a", "ESDIRK43b", "ESDIRK32a", "ESDIRK32b"})
        self.parameters['timestepping'].add("inconsistent_initialdata", False)

        self.g = g
        if type(self.g) != list:
            self.g = [self.g]
        if any([type(self.g[i]) != ufl.form.Form for i in range(len(self.g))]):
            self.gryphonError("Error in keyword argument: 'g'.",
                              "The right hand side must be given as either a single Form-object or a list of Form-objects.")

        self.m = len(self.g)
        self.n = self.n + self.m

    def getLinearVariationalForms(self, B, X):
        s = B.shape[0]
        self.tdfButcher = [_tdf_butcher_column(self.tdf[j], s) for j in range(len(self.tdf))]

        if self.n == 1:
            L = [self.U * self.Q * dx - self.u * self.Q * dx for j in range(s - 1)]
            for j in range(0, s - 1):
                R = {}
                for k in range(0, len(self.tdf)):
                    R[self.tdf[k]] = self.tdfButcher[k][j + 1]
                L[j] -= self.DT * B[1, 1] * replace(self.f[0], R)

            for i in range(0, s - 1):
                for j in range(0, i + 1):
                    R = {}
                    for k in range(0, len(self.tdf)):
                        R[self.tdf[k]] = self.tdfButcher[k][j]
                    L[i] -= self.DT * B[i + 1, j] * action(replace(self.f[0], R), X[j])
        else:
            L = [reduce((lambda x, y: x + y),
                        [self.U[alpha] * self.Q[alpha] * dx - self.u[alpha] * self.Q[alpha] * dx for alpha in
                         range(self.n - self.m)]) for i in range(s - 1)]
            for alpha in range(0, self.n - self.m):
                for i in range(s - 1):
                    R = {}
                    for k in range(0, len(self.tdf)):
                        R[self.tdf[k]] = self.tdfButcher[k][i + 1]
                    L[i] -= self.DT * B[1, 1] * replace(self.f[alpha], R)
                    for j in range(i + 1):
                        R = {}
                        for k in range(0, len(self.tdf)):
                            R[self.tdf[k]] = self.tdfButcher[k][j]
                        L[i] -= self.DT * B[i + 1, j] * action(replace(self.f[alpha], R), X[j])

            for beta in range(self.m):
                for i in range(s - 1):
                    R = {}
                    for k in range(len(self.tdf)):
                        R[self.tdf[k]] = self.tdfButcher[k][i + 1]
                    L[i] += replace(self.g[beta], R)

        return L

    def getNonlinearVariationalForms(self, B, X):
        s = B.shape[0]

        self.tdfButcher = [_tdf_butcher_column(self.tdf[j], s) for j in range(len(self.tdf))]

        if self.n == 1:
            L = [X[j + 1] * self.Q * dx - self.u * self.Q * dx for j in range(s - 1)]
            for i in range(s - 1):
                for j in range(s):
                    replaceDict = {self.u: X[j]}
                    for k in range(0, len(self.tdf)):
                        replaceDict[self.tdf[k]] = self.tdfButcher[k][j]
                    L[i] -= self.DT * B[i + 1, j] * replace(self.f[0], replaceDict)
        else:
            L = [reduce((lambda x, y: x + y),
                        [X[j + 1][alpha] * self.Q[alpha] * dx - self.u[alpha] * self.Q[alpha] * dx for alpha in
                         range(self.n - self.m)]) for j in range(s - 1)]
            for alpha in range(self.n - self.m):
                for i in range(s - 1):
                    for j in range(s):
                        replaceDict = {self.u: X[j]}
                        for k in range(len(self.tdf)):
                            replaceDict[self.tdf[k]] = self.tdfButcher[k][j]
                        L[i] -= self.DT * B[i + 1, j] * replace(self.f[alpha], replaceDict)

            for beta in range(self.m):
                for i in range(s - 1):
                    replaceDict = {self.u: X[i + 1]}
                    for k in range(len(self.tdf)):
                        replaceDict[self.tdf[k]] = self.tdfButcher[k][i + 1]
                    L[i] += replace(self.g[beta], replaceDict)
        return L

    def solve(self):
        super(ESDIRK, self).solve()

        B = getTable(self.parameters['method'])
        s = B['tableau'].shape[0]

        X = [self.u.copy() for i in range(s)]

        if self.linear:
            l = self.getLinearVariationalForms(B['tableau'], X)
            p = [linearStage(lhs(l[j]), rhs(l[j]), self.bcs, self._petsc_options) for j in range(s - 1)]
        else:
            l = self.getNonlinearVariationalForms(B['tableau'], X)
            a = [derivative(l[i], X[i + 1], self.U) for i in range(s - 1)]
            p = [nonlinearStage(l[i], X[i + 1], a[i], self.bcs, self._comm) for i in range(s - 1)]

        self.figureHandling(Init=True)

        initdt = self.dt
        stepAccepted = True
        le = 0.0

        while True:
            timestepStart = time.time()
            _copy_function_values(X[0], self.u)

            if self.parameters['timestepping']['adaptive']:
                S = s - 1
            else:
                S = B['advSt']

            if self.parameters['timestepping']['inconsistent_initialdata'] and (self.nAcc + self.nRej) == 0:
                initdt = self.dt
                self.dt = self.dtmin
                _assign_dt(self.DT, self.dtmin)
            elif self.parameters['timestepping']['inconsistent_initialdata'] and (self.nAcc + self.nRej) == 1:
                self.dt = initdt
                _assign_dt(self.DT, initdt)

            for i in range(len(self.tdfButcher)):
                for j in range(0, s):
                    set_tdf_time(self.tdfButcher[i][j], self.t + sum(B['tableau'][j, :]) * self.dt)

            for j in range(0, S):
                for F in self.tdfBC:
                    set_tdf_time(F, self.t + sum(B['tableau'][j + 1, :]) * self.dt)

                if self.linear:
                    p[j].solve(X[j + 1])
                else:
                    p[j].solve()

            if self.parameters['timestepping']['adaptive']:
                le = float(np.linalg.norm(X[s - 1].x.array - X[s - 2].x.array))
                if self.acceptStep(le, X[B['advSt']]):
                    _copy_function_values(self.u, X[B['advSt']])
                    if not self.breakTimeLoop:
                        self.accepted_steps.append(self.dt)
                    self.t += self.dt
                    self.nAcc += 1
                    stepAccepted = True
                    self.consecutive_rejects = 0
                    if self.parameters['verbose']:
                        self.printProgress(self.estimateRuntime)
                else:
                    self.nRej += 1
                    self.consecutive_rejects += 1
                    stepAccepted = False
                    self.stepRejected = True
                    self.rejected_steps[0].append(self.t + self.dt)
                    self.rejected_steps[1].append(self.dt)
                    if self.parameters['verbose']:
                        self.printProgress(rejectedStep=True)

            elif not self.parameters['timestepping']['adaptive']:
                _copy_function_values(self.u, X[B['advSt']])
                self.t += self.dt
                self.nAcc += 1
                if self.parameters['verbose']:
                    self.printProgress(self.estimateRuntime)

            self.figureHandling(Update=True)

            if self.parameters['timestepping']['adaptive']:
                try:
                    self.currentStepsizeSelector(le, B['order'], stepAccepted)
                except ZeroDivisionError:
                    terminateReason = "StationarySolution"
                    break

            if self.breakTimeLoop:
                terminateReason = "Success"
                break

            self.timestepTimer = time.time() - timestepStart
            self.verifyStepsize()

        if not self.linear:
            for i in range(len(p)):
                self.Feval += p[i].Feval
                self.Jeval += p[i].Jeval
        super(ESDIRK, self).terminateTimeLoop(terminateReason)

    def estimateRuntime(self):
        if self.parameters['timestepping']['adaptive']:
            steps = (self.tend - self.t) / np.mean(self.accepted_steps)
        else:
            steps = (self.tend - self.t) / self.dt
        return str(timedelta(seconds=round(self.timestepTimer * steps)))
