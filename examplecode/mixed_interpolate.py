"""Helpers for setting initial data on mixed ``fem.Function`` spaces (DOLFINx)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from dolfinx import fem


def set_mixed_from_scalar_interpolants(
    V: fem.FunctionSpace,
    W: fem.Function,
    interpolants: tuple[Callable[..., np.ndarray], ...],
) -> None:
    """
    Interpolate each scalar block on its collapsed subspace, then scatter into ``W``.

    Each ``interpolants[i]`` is ``f(x) -> ndarray`` of shape ``(x.shape[1],)`` with
    ``x`` the usual interpolation point array (shape ``(gdim, npoints)``).
    """
    for i, fn in enumerate(interpolants):
        Vi, dofmap = V.sub(i).collapse()
        wi = fem.Function(Vi)
        wi.interpolate(fn)
        W.x.array[dofmap] = wi.x.array
    W.x.scatter_forward()
