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

"""Lightweight nested parameter tree (replaces dolfin.Parameters for FEniCSx)."""


class GryphonParameters:
    """Nested parameters with dolfin.Parameters-like add / __getitem__ usage."""

    def __init__(self, name="gryphon"):
        self._name = name
        self._store = {}

    def add(self, key, value=None):
        if isinstance(key, GryphonParameters):
            self._store[key._name] = key
        else:
            self._store[key] = value

    def set_range(self, key, *args):
        # Legacy API: ranges are stored for documentation; not enforced here.
        if not hasattr(self, "_ranges"):
            self._ranges = {}
        if len(args) == 1:
            self._ranges[key] = args[0]
        else:
            self._ranges[key] = args

    def __getitem__(self, key):
        return self._store[key]

    def __setitem__(self, key, value):
        self._store[key] = value

    def __contains__(self, key):
        return key in self._store
