"""Restart of a run on another number of processes.

`run.py --repartition` reads the last accepted state on the old number of processes and writes it as one file with
nodal coordinates. The next start on another number of processes finds its values by these coordinates.
"""

import json

import numpy as np


def components(fields):
    for index in range(2):
        space, indices = fields.motion.function_space.sub(index).collapse()
        yield fields.motion, space, indices
    yield fields.damage, fields.damage.function_space, None


def write_state(fields, root):
    """Convert the last accepted state in `root`."""
    comm = fields.motion.function_space.mesh.comm
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    if checkpoint["nprocs"] != comm.size:
        raise ValueError(f"The state was written by {checkpoint['nprocs']} processes; use the same number to convert it")
    directory = root / checkpoint["directory"]
    with np.load(directory / f"rank_{comm.rank:04d}.npz") as stored:
        fields.motion.x.array[:], fields.damage.x.array[:] = stored["motion"], stored["damage"]
    data = {}
    for i, (function, space, indices) in enumerate(components(fields)):
        dofmap = space.dofmap
        owned = dofmap.index_map.size_local
        values = function.x.array if indices is None else function.x.array[indices]
        pieces = comm.gather((space.tabulate_dof_coordinates()[:owned],
                              values.reshape((-1, dofmap.index_map_bs))[:owned]), root=0)
        if comm.rank == 0:
            data[f"x{i}"] = np.concatenate([piece[0] for piece in pieces])
            data[f"v{i}"] = np.concatenate([piece[1] for piece in pieces])
    if comm.rank == 0:
        np.savez_compressed(directory / "any_nprocs.npz", **data)
    comm.barrier()


def read_state(fields, path):
    from scipy.spatial import cKDTree

    if not path.is_file():
        raise ValueError("A restart on another number of processes needs `run.py --repartition` on the old number first")
    with np.load(path) as data:
        for i, (function, space, indices) in enumerate(components(fields)):
            count = space.dofmap.index_map.size_global
            coordinates, values = data[f"x{i}"], data[f"v{i}"]
            if len(coordinates) != count:
                raise ValueError("The saved state belongs to another mesh")
            distance, location = cKDTree(coordinates).query(space.tabulate_dof_coordinates(), k=2)
            if np.any(distance[:, 0] > 1e-10) or np.any(distance[:, 1] <= 1e-10):
                raise ValueError("The saved coordinates do not identify the nodes of this mesh")
            transferred = values[location[:, 0]].ravel()
            if indices is None:
                function.x.array[:] = transferred
            else:
                function.x.array[indices] = transferred
