"""Conditions that end a study."""

import numpy as np

from .crack_energy import thickness_mean


def steady_load(points):
    """The load varied by less than 1 % over the last 10 mm of crack length. `points`: (crack length, load)."""
    if len(points) < 2:
        return False
    limit = points[-1][0] - 10.
    since = [points[-1][1]]
    for (left, f_left), (right, f_right) in zip(reversed(points[:-1]), reversed(points[1:])):
        if left <= limit < right:
            start = f_left + (f_right - f_left) * (limit - left) / (right - left)
            since.append(start)
            return max(since) - min(since) < .01 * abs(start)
        since.append(f_left)
    return False


def split_end(points, force, peak, grip_damage):
    """Splits that run towards the grips, at fibre angles of 75 and 90 degrees."""
    if force < .3 * peak:
        return "The load fell below 0.3 of its maximum"
    if grip_damage > .9:
        return "A crack field exceeded 0.9 within 10 mm of a grip"
    if steady_load(points):
        return "The load varied by less than 1 % over the last 10 mm of crack length"
    return None


class Burst:
    """The first pressure maximum that is followed by a drop of 1 %, and 5 mm of crack growth after it."""

    def __init__(self):
        self.maximum = None
        self.first = None
        self.drop = None
        self.later_maximum = None
        self.end = None

    def accept(self, number, opening, pressure, crack):
        state = {"step": number, "opening_mm": opening, "pressure_mpa": pressure, "crack_mm": crack}
        if self.first is None:
            if self.maximum is None or pressure > self.maximum["pressure_mpa"]:
                self.maximum = state
            elif self.maximum["pressure_mpa"] > 0 and pressure <= .99 * self.maximum["pressure_mpa"]:
                self.first = self.maximum
                self.drop = state
        if self.first is not None:
            if self.later_maximum is None or pressure > self.later_maximum["pressure_mpa"]:
                self.later_maximum = state
            if self.end is None and crack - self.first["crack_mm"] >= 5:
                self.end = state
        return self.end is not None

    def report(self):
        return {"first_maximum": self.first, "confirming_drop": self.drop,
                "later_maximum": self.later_maximum, "first_5mm_state": self.end}


def tip_position(y, phi, start, level=.95):
    """Where phi falls through `level` on an edge, from `start` on and linear between nodes; None without an open crack."""
    order = np.argsort(y)
    y, phi = np.asarray(y)[order], np.asarray(phi)[order]
    ahead = y >= start - 1e-9
    y, phi = y[ahead], phi[ahead]
    if not len(y) or not np.any(phi >= level):
        return None
    first = int(np.argmax(phi >= level))
    below = np.flatnonzero(phi[first:] < level)
    if not len(below):
        return float(y[-1])
    j = first + int(below[0])
    return float(y[j - 1] + (phi[j - 1] - level) / (phi[j - 1] - phi[j]) * (y[j] - y[j - 1]))


class EdgeTip:
    """Crack tip on the symmetry edge x = 0 of a tube, from the thickness mean of phi_n."""

    def __init__(self, space, layers, start):
        self.comm, self.start = space.mesh.comm, start
        owned = space.dofmap.index_map.size_local
        xy = space.tabulate_dof_coordinates()[:owned, :2]
        self.owned, self.size = owned, sum(n + 1 for n in layers)
        self.levels = slice(layers[0] + 1, layers[0] + layers[1] + 2)
        self.edge = np.flatnonzero(np.abs(xy[:, 0]) <= 1e-9)
        self.y = xy[self.edge, 1]

    def __call__(self, damage):
        phi = thickness_mean(tuple(damage.reshape(-1, self.size)[:self.owned][self.edge, self.levels].T))
        return tip_position(np.concatenate(self.comm.allgather(self.y)), np.concatenate(self.comm.allgather(phi)), self.start)
