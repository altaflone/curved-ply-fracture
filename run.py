"""Run one study: python run.py cases/NAME.yaml [--output DIR] [--mesh FILE], also under mpirun.

A run that finds a restart state in its output folder continues it. The mesh is taken from --mesh, or from the folder
`meshes` if the archive of the meshes has been unpacked there (data/meshes.csv names the mesh of each case); otherwise
it is generated.
"""

import argparse
import csv
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent


def case_file(path):
    import yaml

    case = yaml.safe_load(path.read_text())
    for key in ("replay_openings", "opening_history"):  # data files, relative to this folder
        if key in case:
            case[key] = str(ROOT / case[key])
    return case


def stored_mesh_of(name):
    """The mesh of a case in the unpacked archive, if it is there."""
    with open(ROOT / "data" / "meshes.csv", newline="") as stream:
        meshes = {row["case"]: ROOT / "meshes" / row["mesh"] for row in csv.DictReader(stream)}
    path = meshes.get(name)
    return path if path is not None and path.is_file() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", type=Path)
    parser.add_argument("--output", type=Path, help="default: results/NAME")
    parser.add_argument("--mesh", type=Path, help="stored mesh in Gmsh format")
    parser.add_argument("--generate-mesh", action="store_true", help="do not use the folder `meshes`")
    parser.add_argument("--repartition", action="store_true",
                        help="write the last accepted state for a restart on another number of processes, and stop")
    arguments = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    case = case_file(arguments.case)
    output = arguments.output or Path("results") / arguments.case.stem
    mesh = arguments.mesh
    if mesh is None and not arguments.generate_mesh:
        mesh = stored_mesh_of(arguments.case.stem)
    if mesh is not None and not mesh.is_file():
        parser.error(f"{mesh} does not exist")

    problem = case["problem"]
    if problem in ("tension", "bending", "curvature", "pressure"):
        from plyshell.problems.fracture import FractureRun, attempt
        from plyshell.refinement import current_attempt, run_with_restarts

        if arguments.repartition:
            FractureRun(*current_attempt(case, output, comm, mesh), repartition=True)
        else:
            run_with_restarts(attempt, case, output, comm, mesh)
        return
    if problem == "benchmark":
        from plyshell.problems.benchmarks import run
    elif problem == "strip":
        from plyshell.problems.strip import run
    elif problem == "bar":
        from plyshell.problems.bar import run
    elif problem == "uniform_crack":
        from plyshell.problems.uniform_crack import run
    elif problem == "tube":
        from plyshell.problems.tube import run
    elif problem == "tube_3d":
        from reference3d.tube import run
    else:
        parser.error(f"Unknown problem {problem!r}")
    run(case, output, comm, mesh)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        from mpi4py import MPI

        traceback.print_exc()
        sys.stderr.flush()
        if MPI.COMM_WORLD.size > 1:
            MPI.COMM_WORLD.Abort(1)
        raise SystemExit(1)
