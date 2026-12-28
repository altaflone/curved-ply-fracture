"""Compiler options of the finite-element kernels."""

from functools import lru_cache, partial
import resource


@lru_cache(maxsize=1)
def optimise_kernels():
    """Compile all kernels for the present processor. The results of a run change by round-off only."""
    from dolfinx import fem

    fem.form = partial(fem.form, jit_options={"cffi_extra_compile_args": ["-O3", "-march=native"]})


def raise_stack_limit():
    """The compiler needs more than the usual stack for the kernels of a ply with many sub-layers."""
    _, hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
