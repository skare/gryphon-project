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

import inspect
import sys as s
import time as time
from datetime import timedelta
from os import getcwd, makedirs
from os.path import isabs, join

import matplotlib.pyplot as plt
import numpy as np
import ufl as UFL
import ufl.constantvalue
from dolfinx import default_scalar_type, fem, io
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver

try:
    from dolfinx.fem.petsc import NewtonSolverNonlinearProblem
except ImportError:
    NewtonSolverNonlinearProblem = None
from mpi4py import MPI

from .gryphon_parameters import GryphonParameters


def _assign_dt(constant: fem.Constant, value: float) -> None:
    """Update a scalar fem.Constant holding the time step."""
    v = np.asarray(value, dtype=default_scalar_type)
    val = constant.value
    if isinstance(val, np.ndarray):
        val[...] = v
    else:
        constant.value = v


def _l2_vector_norm(u: fem.Function) -> float:
    """Discrete l2 norm of global DOF vector (serial-friendly)."""
    return float(np.linalg.norm(u.x.array))


def _copy_function_values(target: fem.Function, source: fem.Function) -> None:
    target.x.array[:] = source.x.array[:]
    target.x.scatter_forward()


def set_tdf_time(obj, val: float) -> None:
    """Support legacy `.t` and dolfinx `fem.Constant` `.value` for time-dependent data."""
    if hasattr(obj, "t"):
        obj.t = val
        return
    if hasattr(obj, "value"):
        v = np.asarray(val, dtype=default_scalar_type)
        ov = obj.value
        if isinstance(ov, np.ndarray):
            ov[...] = v
        else:
            obj.value = v
        return
    raise TypeError(
        "Time-dependent coefficient must expose `.t` or `.value` (use fem.Constant(mesh, t) in FEniCSx)."
    )


class gryphon_toolbox(object):
    # -----------------------------------------------------------------
    #
    # 						CONSTRUCTOR
    #
    # -----------------------------------------------------------------

    def __init__(self, T, u, f, bcs=[], tdf=[], tdfBC=[]):
        self.u = u  # Initial condition
        self.bcs = bcs  # Boundary conditions
        self.f = f  # Right hand side
        self.tdf = tdf  # Time dependent functions
        self.tdfBC = tdfBC  # Time dependent functions on the boundary
        self.T = T  # Time domain
        self.t = T[0]  # Current time
        self.tstart = T[0]  # Start of domain
        self.tend = T[len(T) - 1]  # End of domain
        self.dt = (self.tend - self.tstart) / 1000.0  # Initial time step
        V = self.u.function_space
        self._mesh = V.mesh
        self._comm = self._mesh.comm
        self.Q = UFL.TestFunction(V)
        self.U = UFL.TrialFunction(V)
        self.DT = fem.Constant(self._mesh, default_scalar_type(self.dt))
        self.savepath = ''  # Path to store program data if requested
        self.dtmax = (T[len(T) - 1] - T[0]) / 10.0  # Max time step
        self.dtmin = 1e-14  # Min time step
        self.nAcc = 0  # Number of accepted steps
        self.nRej = 0  # Number of rejected steps
        self.accepted_steps = []  # Accepted steps
        self.rejected_steps = [[], []]  # Rejected steps
        self.Feval = 0  # Number of function assemblies
        self.Jeval = 0  # Number of Jacobian assemblies

        self.le_acc = 0
        self.le_rej = 0
        self.dt_acc = 0
        self.dt_rej = 0

        self.pfactor = 0.8
        self.stepRejected = False
        self.consecutive_rejects = 0
        self.breakTimeLoop = False

        self._vtk_files = None
        self._drawplot_warned = False
        self._pv_plotter = None
        self._pv_grids = None
        self._pv_comp_indices = None

        if V.num_sub_spaces > 0:
            self.plotcomponents = list(range(V.num_sub_spaces))
        else:
            self.plotcomponents = []

        self.verifyInput()
        self.setupSolver()
        self.setupParameters()

    def setupParameters(self):
        self.parameters = GryphonParameters("gryphon")
        self.parameters.add("verbose", False)
        self.parameters.add("drawplot", False)

        self.parameters.add(GryphonParameters("output"))
        self.parameters["output"].add("plot", False)
        self.parameters["output"].add("path", "")
        self.parameters["output"].add("imgformat", "png")
        self.parameters["output"].set_range("imgformat", {"png", "jpg", "eps"})
        self.parameters["output"].add("reuseoutputfolder", False)
        self.parameters["output"].add("statistics", False)

        self.parameters.add(GryphonParameters("timestepping"))
        self.parameters["timestepping"].add("dt", self.dt)
        if self.supportsAdaptivity:
            self.parameters["timestepping"].add("adaptive", True)
            self.parameters["timestepping"].add("pessimistic_factor", self.pfactor)
            self.parameters["timestepping"].add("absolute_tolerance", 1e-7)
            self.parameters["timestepping"].add("relative_tolerance", 1e-6)
            self.parameters["timestepping"].add("convergence_criterion", "absolute")
            self.parameters["timestepping"].add("dtmax", self.dtmax)
            self.parameters["timestepping"].add("dtmin", self.dtmin)
            self.parameters["timestepping"].set_range("convergence_criterion", {"relative", "absolute"})
            self.parameters["timestepping"].set_range("pessimistic_factor", 0.0, 1.0)
            self.parameters["timestepping"].add("stepsizeselector", "gustafsson")
            self.parameters["timestepping"].set_range("stepsizeselector", {"gustafsson", "standard"})
            self.stepsizeselector = {"gustafsson": self.dtGustafsson, "standard": self.dtStandard}

    def setupSolver(self):
        if isinstance(self.f, list):
            self.n = len(self.f)
            if type(UFL.lhs(self.f[0]).integrals()[0].integrand()) == type(ufl.constantvalue.Zero()):
                self.rank = 1
            else:
                self.rank = 2
        else:
            self.n = 1
            if type(UFL.lhs(self.f).integrals()[0].integrand()) == type(ufl.constantvalue.Zero()):
                self.rank = 1
            else:
                self.rank = 2

        if self.rank == 2:
            if self._comm.rank == 0:
                print("Using direct linear solver (PETSc LU) for linear systems.")
            self.linear = True
            # Plain LU; add e.g. "pc_factor_mat_solver_type": "mumps" if available.
            self._petsc_options = {"ksp_type": "preonly", "pc_type": "lu"}
        else:
            if self._comm.rank == 0:
                print("Using Newton solver for nonlinear systems.")
            self.linear = False
            self._petsc_options = None

    def updateParameters(self):
        self.dt = self.parameters["timestepping"]["dt"]
        if self.dt <= 0.0:
            self.gryphonError("Unable to start time integration", "Start step size is 0.0",
                              "Set \"parameters['timestepping']['dt']\" to something greater than zero.")
        _assign_dt(self.DT, self.dt)

        if self.supportsAdaptivity:
            self.dtmax = self.parameters["timestepping"]["dtmax"]
            self.dtmin = self.parameters["timestepping"]["dtmin"]
            self.pfactor = self.parameters["timestepping"]["pessimistic_factor"]

            if self.parameters["timestepping"]["convergence_criterion"] == "relative":
                self.tol = self.parameters["timestepping"]["relative_tolerance"]
            elif self.parameters["timestepping"]["convergence_criterion"] == "absolute":
                self.tol = self.parameters["timestepping"]["absolute_tolerance"]

    def savePlot(self):
        try:
            import matplotlib.pyplot
        except ImportError:
            print("Package 'matplotlib' not installed. Unable to save plot of selected step sizes.")
            return

        fig = matplotlib.pyplot.figure()
        fig.add_axes([0.1, 0.1, 0.8, 0.7])

        matplotlib.pyplot.plot(np.cumsum(self.accepted_steps),
                               np.mean(self.accepted_steps) * np.ones(len(self.accepted_steps)),
                               '--r',
                               label="Avg. step size")
        matplotlib.pyplot.plot(np.cumsum(self.accepted_steps),
                               self.accepted_steps,
                               '-o',
                               markersize=3.5,
                               label="Selected step sizes")
        matplotlib.pyplot.plot(self.rejected_steps[0],
                               self.rejected_steps[1],
                               's',
                               markersize=5.0,
                               label="Rejected step sizes",
                               markerfacecolor='None')

        matplotlib.pyplot.xlabel("Time t")
        matplotlib.pyplot.ylabel("Step size dt")

        maxAcc = max(self.accepted_steps)
        if self.nRej > 0:
            maxRej = max(self.rejected_steps[1])
        else:
            maxRej = 0.0

        matplotlib.pyplot.axis(
            [0, max(np.cumsum(self.accepted_steps)), min(self.accepted_steps) * 0.99, max(maxRej, maxAcc) * 1.01])
        matplotlib.pyplot.legend(bbox_to_anchor=(0., 1.02, 1., .102), loc=3,
                                 ncol=2, mode="expand", borderaxespad=0.,
                                 title="Step size selector: %s" % self.parameters["timestepping"]["stepsizeselector"])
        matplotlib.pyplot.savefig("%s/steps.%s" % (self.savepath, self.parameters["output"]["imgformat"]))
        if self._comm.rank == 0:
            print("Plot of accepted time steps successfully written to '%s'." % self.savepath)

    def gryphonOutput(self, terminateReason):
        O = "\n"
        O += "  ********************************************\n"
        if terminateReason == "Success":
            O += "      ODE solver terminated successfully!\n"
        else:
            O += "      ODE solver terminated with an error!\n"
        O += "  ********************************************\n"

        if terminateReason == "StationarySolution" and self.nAcc > 1:
            O += "\n"
            O += "  The local error measured in the current time\n"
            O += "  step is zero to machine precision. The solution\n"
            O += "  may have converged into a stationary state.\n"
        if terminateReason == "StationarySolution" and self.nAcc == 1:
            self.gryphonError("Unable to start time integration.",
                              "The local error measured in the first time step is zero to machine precision.",
                              "Increase the initial step size by altering ESDIRK_object.parameters['timestepping']['dt'].")
        O += "  Method used:\t\t\t%s\n" % self.parameters["method"]
        if terminateReason == "Success":
            O += "  Domain: \t\t\t[%s,%s]\n" % (self.tstart, self.tend)
        else:
            O += "  Successful domain:\t\t[%s,%s] of [%s,%s]\n" % (self.tstart, self.t, self.tstart, self.tend)
        O += "  CPU-time:\t\t\t%g\n" % self.cputime
        O += "  Walltime:\t\t\t%s\n" % timedelta(seconds=round(self.walltime))
        if self.supportsAdaptivity and self.parameters["timestepping"]["adaptive"]:
            if not self.linear:
                O += "  Function evaluations:\t\t%s\n" % self.Feval
                O += "  Jacobian evaluations:\t\t%s\n" % self.Jeval
            O += "  Step size selector:\t\t%s\n" % self.parameters["timestepping"]["stepsizeselector"]
            O += "  Pessimistic factor:\t\t%s\n" % self.parameters["timestepping"]["pessimistic_factor"]
            O += "  Convergence criterion:\t%s\n" % self.parameters["timestepping"]["convergence_criterion"]
            O += "  Absolute tolerance:\t\t%g\n" % self.parameters["timestepping"]["absolute_tolerance"]
            O += "  Relative tolerance:\t\t%g\n" % self.parameters["timestepping"]["relative_tolerance"]
            O += "  Number of steps accepted:\t%s (%g%%)\n" % (
                self.nAcc, round(100.0 * self.nAcc / (self.nAcc + self.nRej), 2))
            O += "  Number of steps rejected:\t%s (%g%%)\n" % (
                self.nRej, round(100.0 * self.nRej / (self.nAcc + self.nRej), 2))
            O += "  Maximum step size selected:\t%g\n" % max(self.accepted_steps)
            O += "  Minimum step size selected:\t%g\n" % min(self.accepted_steps)
            O += "  Mean step size:\t\t%g\n" % np.mean(self.accepted_steps)
            O += "  Variance in step sizes:\t%g\n" % np.var(self.accepted_steps)
        else:
            O += "  Step size used (dt):\t\t%g\n" % self.dt
            O += "  Steps used:\t\t\t%g\n" % self.nAcc

        return O

    def saveStatistics(self, terminateReason):
        pa = round(100.0 * self.nAcc / (self.nAcc + self.nRej), 2)
        pr = round(100.0 * self.nRej / (self.nAcc + self.nRej), 2)

        if terminateReason == "Success":
            f = open("%s/statistics.tex" % self.savepath, "w")
            f.write("\\begin{table}\n")
            f.write("\\begin{tabular}{l|l}\hline\n")
            f.write("CPU/wall time & %g/%s \\\\ \n" % (self.cputime, timedelta(seconds=round(self.walltime))))
            if self.supportsAdaptivity:
                f.write("No.accepted/rejected steps & %s (%s\\%%)/%s (%s\\%%) \\\\ \n" % (self.nAcc, pa, self.nRej, pr))
                f.write("Convergence criterion & %s \\\\ \n" % self.parameters["timestepping"]["convergence_criterion"])
                f.write("Absolute/relative tolerance & %g/%g \\\\ \n" % (
                    self.parameters["timestepping"]["absolute_tolerance"],
                    self.parameters["timestepping"]["relative_tolerance"]))
                f.write("Pessimistic factor & %g \\\\ \n" % self.pfactor)
                f.write("Step size selector & %s \\\\ \n" % self.parameters["timestepping"]["stepsizeselector"])
                if not self.linear:
                    f.write("Function/Jacobian calls & %s/%s \\\\ \n" % (self.Feval, self.Jeval))
                f.write("$t_{min} / t_{max}$ & %g/%g \\\\ \n" % (min(self.accepted_steps), max(self.accepted_steps)))
                f.write("$t_{mean} / t_{var}$ & %g/%g \\\\ \hline \n" % (
                    np.mean(self.accepted_steps), np.var(self.accepted_steps)))
            else:
                f.write(("Step size used & %s \\\\ \n") % self.dt)
                f.write(("No. steps & %s \\\\ \n") % self.nAcc)

            f.write("\end{tabular} \n")
            f.write("\caption{Results using %s on domain [%s,%s].} \n" % (
                self.parameters["method"], self.tstart, self.tend))
            f.write("\end{table} \n")
            f.close()

        f = open("%s/statistics.txt" % self.savepath, "w")
        f.write(self.gryphonOutput(terminateReason))
        f.close()

        if self._comm.rank == 0:
            print("Job statistics file successfully written to '%s'." % self.savepath)

    def generateOutput(self, terminateReason):
        if terminateReason != "success":
            if self._comm.rank == 0:
                print(self.gryphonOutput(terminateReason))
        elif self.parameters["verbose"]:
            if self._comm.rank == 0:
                print(self.gryphonOutput(terminateReason))
        if self.parameters["output"]["statistics"]:
            self.saveStatistics(terminateReason)
            try:
                if self.supportsAdaptivity and self.parameters["timestepping"]["adaptive"]:
                    self.savePlot()
            except Exception:
                if self._comm.rank == 0:
                    print("** ERROR: Unable to save plot of selected step sizes.\n"
                          "          If you are running in an environment without graphics (i.e. on a computational server), be sure that matplotlib is using the 'Agg'-backend.\n"
                          "          You can set this by writing matplotlib.use('Agg')")

    def dtGustafsson(self, le, p, stepAccepted):
        k1 = 1.0 / p
        k2 = 1.0 / p

        if stepAccepted:
            if self.nAcc + self.nRej == 1 or self.dt_restricted or self.stepRejected:
                dt = np.power(self.tol / le, 1.0 / p) * self.dt
                self.stepRejected = False
            else:
                dt = (self.dt / self.dt_acc) * np.power(self.tol / le, k2) * np.power(self.le_acc / le, k1) * self.dt
            self.dt_acc = self.dt
            self.le_acc = le
        else:
            if self.consecutive_rejects > 1:
                k_est = np.log(le / self.le_rej) / np.log(self.dt / self.dt_rej)
                if k_est > p:
                    k_est = p
                elif k_est < 0.1:
                    k_est = 0.1
                dt = np.power(self.tol / le, 1.0 / k_est) * self.dt
            else:
                dt = np.power(self.tol / le, 1.0 / p) * self.dt
            self.dt_rej = self.dt
            self.le_rej = le

        self.dt = self.pfactor * dt

    def dtStandard(self, le, p, stepAccepted):
        self.dt_acc = self.dt
        self.dt = self.pfactor * np.power(self.tol / le, 1.0 / p) * self.dt

    def verifyStepsize(self):
        if self.supportsAdaptivity:
            C1 = 1.5
            C2 = 0.1
            if self.parameters['timestepping']['adaptive']:
                if self.dt > self.dtmax:
                    self.dt = self.dtmax
                    self.dt_restricted = True
                elif self.dt_acc > 0.0 and self.dt > C1 * self.dt_acc:
                    self.dt = C1 * self.dt_acc
                    self.dt_restricted = True
                elif self.dt_acc > 0.0 and self.dt < C2 * self.dt_acc:
                    self.dt = C2 * self.dt_acc
                    self.dt_restricted = True
                elif self.dt < self.dtmin:
                    self.gryphonError("Unable to integrate system to user given tolerance tol = %g." % self.tol,
                                      "Minimum step size dt = %g selected." % self.dtmin)
                else:
                    self.dt_restricted = False

        if self.t + self.dt >= self.tend:
            self.dt = self.tend - self.t
            self.breakTimeLoop = True

        _assign_dt(self.DT, self.dt)

    def acceptStep(self, le, u):
        if self.parameters['timestepping']['convergence_criterion'] == "relative":
            nu = _l2_vector_norm(u)
            if le <= max(self.parameters['timestepping']['relative_tolerance'] * nu,
                         self.parameters['timestepping']['absolute_tolerance']):
                self.tol = max(self.parameters['timestepping']['relative_tolerance'] * nu,
                               self.parameters['timestepping']['absolute_tolerance'])
                return True
            return False
        if self.parameters['timestepping']['convergence_criterion'] == "absolute":
            return le <= self.parameters['timestepping']['absolute_tolerance']
        return False

    def _write_vtk(self, t_val: float):
        if self._vtk_files is None:
            return
        if not self.plotcomponents:
            self._vtk_files[0].write_function(self.u, float(t_val))
        else:
            for vtk, i in zip(self._vtk_files, self.plotcomponents):
                vtk.write_function(self.u.sub(i).collapse(), float(t_val))

    def _drawplot_init(self):
        """Open PyVista window(s) for live solution plots (rank 0 only)."""
        if self._comm.rank != 0:
            return
        try:
            import pyvista as pv
            from dolfinx import plot as dxplot
        except ImportError:
            if not self._drawplot_warned:
                print(
                    "drawplot requires PyVista and dolfinx.plot "
                    "(e.g. pip install pyvista). Install or set drawplot=False."
                )
                self._drawplot_warned = True
            self.parameters["drawplot"] = False
            return

        if pv.OFF_SCREEN:
            if not self._drawplot_warned:
                print("drawplot disabled: PYVISTA_OFF_SCREEN is set (no display).")
                self._drawplot_warned = True
            self.parameters["drawplot"] = False
            return

        self._pv_grids = []
        self._pv_comp_indices = []

        def _grid_from_function(uh):
            Vh = uh.function_space
            cells, cell_types, x = dxplot.vtk_mesh(Vh)
            grid = pv.UnstructuredGrid(cells, cell_types, x)
            grid.point_data["u"] = np.ascontiguousarray(np.asarray(uh.x.array))
            return grid

        def _show_live(pl):
            try:
                pl.show(interactive_update=True, auto_close=False)
            except TypeError:
                pl.show(interactive=True, auto_close=False)

        if not self.plotcomponents:
            grid = _grid_from_function(self.u)
            self._pv_grids.append(grid)
            self._pv_comp_indices.append(None)
            pl = pv.Plotter()
            pl.add_mesh(grid, scalars="u", show_edges=True, show_scalar_bar=True)
            gdim = self._mesh.geometry.dim
            if gdim == 2:
                pl.view_xy()
            _show_live(pl)
            self._pv_plotter = pl
            return

        n = len(self.plotcomponents)
        pl = pv.Plotter(shape=(1, n))
        for j, i in enumerate(self.plotcomponents):
            pl.subplot(0, j)
            ui = self.u.sub(i).collapse()
            grid = _grid_from_function(ui)
            self._pv_grids.append(grid)
            self._pv_comp_indices.append(i)
            pl.add_mesh(grid, scalars="u", show_edges=True, show_scalar_bar=True)
            if self._mesh.geometry.dim == 2:
                pl.view_xy()
        try:
            pl.link_views()
        except Exception:
            pass
        _show_live(pl)
        self._pv_plotter = pl

    def _drawplot_refresh(self):
        """Push current ``self.u`` values into PyVista grids and redraw."""
        if self._pv_plotter is None or self._comm.rank != 0:
            return
        try:
            if not self.plotcomponents:
                self._pv_grids[0].point_data["u"] = np.ascontiguousarray(np.asarray(self.u.x.array))
            else:
                for grid, i in zip(self._pv_grids, self._pv_comp_indices):
                    ui = self.u.sub(i).collapse()
                    grid.point_data["u"] = np.ascontiguousarray(np.asarray(ui.x.array))
            self._pv_plotter.update()
            if hasattr(self._pv_plotter, "render"):
                self._pv_plotter.render()
        except Exception as ex:
            if not self._drawplot_warned:
                print("drawplot update failed (%s); disabling drawplot." % ex)
                self._drawplot_warned = True
            self.parameters["drawplot"] = False

    def figureHandling(self, Init=False, Update=False):
        if Init:
            if self.parameters['output']['plot']:
                makedirs(join(self.savepath, "plot"), exist_ok=True)
                if not self.plotcomponents:
                    self._vtk_files = [
                        io.VTKFile(self._comm, join(self.savepath, "plot", "u_0.pvd"), "w")
                    ]
                else:
                    self._vtk_files = [
                        io.VTKFile(self._comm, join(self.savepath, "plot", "u%s_0.pvd" % i), "w")
                        for i in self.plotcomponents
                    ]
                self._write_vtk(self.t)
            if self.parameters['drawplot']:
                self._drawplot_init()

        if Update:
            if self.parameters['output']['plot']:
                self._write_vtk(self.t)
            if self.parameters['drawplot'] and self._pv_plotter is not None:
                self._drawplot_refresh()

    def solve(self):
        if self.parameters["output"]["statistics"] or self.parameters["output"]["plot"]:
            self.verifyOutputPath()
        self.cpustart = time.perf_counter()
        self.wallclockstart = time.time()

        self.timestepTimer = 0.0
        self.updateParameters()
        if self.supportsAdaptivity:
            self.currentStepsizeSelector = self.stepsizeselector[self.parameters['timestepping']['stepsizeselector']]

    def terminateTimeLoop(self, terminateReason):
        self.cputime = time.perf_counter() - self.cpustart
        self.walltime = time.time() - self.wallclockstart
        if self._vtk_files is not None:
            for f in self._vtk_files:
                close = getattr(f, "close", None)
                if callable(close):
                    close()
            self._vtk_files = None
        if self._pv_plotter is not None and self._comm.rank == 0:
            try:
                self._pv_plotter.close()
            except Exception:
                pass
            self._pv_plotter = None
            self._pv_grids = None
            self._pv_comp_indices = None
        self.generateOutput(terminateReason)

    def gryphonError(self, task, reason, remedy=False):
        EM = "\n----------------------------------------------------------------------------"
        EM += "\n                *** Gryphon encountered an error ***"
        EM += "\n----------------------------------------------------------------------------"
        EM += "\n*** " + "Error : " + task
        EM += "\n*** " + "Reason: " + reason
        if remedy:
            EM += "\n*** " + "Remedy: " + remedy
        EM += "\n----------------------------------------------------------------------------"
        EM += "\n"
        raise RuntimeError(EM)

    def verifyOutputPath(self):
        path = self.parameters['output']['path']

        if path == "":
            path = s.argv[0].replace(".py", "") + "_gryphon_data"

        try:
            if isabs(path):
                self.savepath = path
            else:
                self.savepath = join(getcwd(), path)

            makedirs(self.savepath, exist_ok=True)
        except OSError as E:
            if E.errno == 13:
                self.gryphonError(
                    str(E),
                    "User running script has insuficient access to specified path.",
                    remedy="Change output folder to a folder you know you own.")
            elif E.errno == 17:
                if self.parameters["output"]["reuseoutputfolder"]:
                    pass
                else:
                    userResponse = False
                    while not userResponse:
                        print(
                            "!! WARNING: The folder '" + self.savepath + "' already exists.\nPress Y and ENTER to reuse folder (FILES MIGHT BE OVERWRITTEN!!). Press N and ENTER to exit.")
                        print(
                            "To always reuse the folder, set the option 'parameters['output']['reuseoutputfolder'] = True'")
                        userinput = input('Y/N: ')
                        if userinput.upper() == 'N':
                            s.exit(0)
                        elif userinput.upper() == 'Y':
                            userResponse = True
            else:
                raise (E)

        try:
            finaltest = open(join(self.savepath, ".gryphonwritetest"), "w")
            finaltest.close()
        except IOError as E:
            if E.errno == 13:
                self.gryphonError(
                    "Unable to write to folder '" + self.savepath + "'",
                    "User running script has insuficient access to specified path.",
                    remedy="Change output folder to a folder you know you own.")
            else:
                raise (E)

    def printProgress(self, timeEstimate=False, rejectedStep=False):
        if self._comm.rank != 0:
            return
        n = 20
        totalTime = self.tend - self.tstart
        elapsedTime = self.t - self.tstart
        progress = round(100.0 * elapsedTime / totalTime, 1)
        dots = int(round(n * progress / 100.0))

        progressBar = "|" + "=" * dots + ">" + "." * (n - dots) + "| " + (str(progress) + " %").ljust(7) + (
                " t=%g" % (self.t)).ljust(15)
        if rejectedStep:
            progressBar += "Step rejected, dt=%g" % self.dt

        if timeEstimate and (self.tstart + self.t) / (self.tend - self.tstart) > 0.01 and not rejectedStep:
            progressBar += "Completion in ~ %s" % (timeEstimate())

        print(progressBar)

    def verifyInput(self):
        if type(self.T) != list:
            self.gryphonError("Error in first required argument: Time domain.",
                              "Domain must be speficied as a list with two floats representing t_start and t_end.")
        elif self.T[1] - self.T[0] < 0:
            self.gryphonError("Error in first required argument: Time domain.",
                              "Specified time domain [%s,%s] is negative." % (self.T[0], self.T[1]))

        if not isinstance(self.u, fem.Function):
            self.gryphonError("Error in second required argument: Initial condition.",
                              "The initial condition must be given as a dolfinx.fem.Function-object.")

        if not isinstance(self.f, list):
            self.f = [self.f]
        if any([type(self.f[i]) != UFL.form.Form for i in range(len(self.f))]):
            self.gryphonError("Error in third required argument: Right hand side.",
                              "The right hand side must be given as either a single Form-object or a list of Form-objects.")

        if self.bcs != []:
            if type(self.bcs) != list:
                self.bcs = [self.bcs]
            if any([not isinstance(self.bcs[i], fem.DirichletBC) for i in range(len(self.bcs))]):
                self.gryphonError("Error in keyword argument: 'bcs'.",
                                  "Boundary conditions must be given as either a single DirichletBC object"
                                  "\n            or a list of DirichletBC objects.")

        if self.tdf != []:
            if type(self.tdf) != list:
                self.tdf = [self.tdf]

        if self.tdfBC != []:
            if type(self.tdfBC) != list:
                self.tdfBC = [self.tdfBC]


class nonlinearStage:
    def __init__(self, F, u, J, bcs, comm):
        self.F = F
        self.u = u
        # dolfinx.nls.petsc.NewtonSolver expects NewtonSolverNonlinearProblem (compiled
        # residual/Jacobian forms with .a, .L, .F, .J). fem.petsc.NonlinearProblem is the
        # SNES high-level API and is not compatible with NewtonSolver.
        if NewtonSolverNonlinearProblem is not None:
            self.problem = NewtonSolverNonlinearProblem(F, u, bcs=bcs, J=J)
        else:
            nl_kw = {"bcs": bcs, "J": J}
            if "petsc_options_prefix" in inspect.signature(NonlinearProblem.__init__).parameters:
                nl_kw["petsc_options_prefix"] = f"gryph_nl_{id(self)}_"
            self.problem = NonlinearProblem(F, u, **nl_kw)
        self.solver = NewtonSolver(comm, self.problem)
        self.Feval = 0
        self.Jeval = 0

    def solve(self):
        ret = self.solver.solve(self.u)
        if isinstance(ret, tuple):
            n = int(ret[0])
        else:
            n = int(ret)
        self.Feval += n + 1
        self.Jeval += n


class linearStage:
    def __init__(self, a, l, bcs, petsc_options):
        self.a = a
        self.l = l
        self.bcs = bcs
        self._petsc_options = petsc_options
        self._solve_count = 0

    def solve(self, u_out):
        opts = self._petsc_options
        if opts is None:
            opts = {"ksp_type": "preonly", "pc_type": "lu"}
        self._solve_count += 1
        # DOLFINx 0.10+ requires a unique petsc_options_prefix per LinearProblem.
        kwargs = {
            "bcs": self.bcs,
            "u": u_out,
            "petsc_options": opts,
        }
        if "petsc_options_prefix" in inspect.signature(LinearProblem.__init__).parameters:
            kwargs["petsc_options_prefix"] = f"gryph_{id(self)}_{self._solve_count}_"
        problem = LinearProblem(self.a, self.l, **kwargs)
        problem.solve()
        u_out.x.scatter_forward()
