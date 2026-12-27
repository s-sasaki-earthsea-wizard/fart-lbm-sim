"""Taichi initialization shared by all entry points."""

import taichi as ti


def init_taichi(require_gpu: bool = False, **kwargs) -> str:
    """Initialize Taichi on CUDA, falling back to the CPU if unavailable.

    Taichi itself falls back to the CPU with only a log warning, so the backend
    that was actually selected is checked here instead of being assumed.

    Args:
        require_gpu: Raise an error instead of falling back to the CPU.
        **kwargs: Extra arguments passed to ``ti.init``.

    Returns:
        Name of the selected backend, e.g. ``"cuda"`` or ``"x64"``.

    Raises:
        RuntimeError: If ``require_gpu`` is set and CUDA is not available.
    """
    ti.init(arch=ti.cuda, **kwargs)
    arch = ti.lang.impl.current_cfg().arch
    if arch != ti.cuda:
        message = f"CUDA backend is unavailable; Taichi selected '{arch.name}'"
        if require_gpu:
            raise RuntimeError(message)
        print(f"WARNING: {message}")
    return arch.name


def init_taichi_cpu(threads: int | None = None) -> None:
    """Initialize Taichi on the CPU in double precision, for models without a grid.

    Args:
        threads: Number of threads, to share the cores with other runs; default: all.
    """
    limit = {"cpu_max_num_threads": threads} if threads else {}
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN, **limit)
