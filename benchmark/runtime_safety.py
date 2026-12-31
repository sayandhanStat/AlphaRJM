"""Process-local runtime safeguards for mixed macOS scientific environments."""

from __future__ import annotations

from collections.abc import Mapping
import importlib.util
import os
from pathlib import Path
import sys


LIGHTGBM_OMP_SENTINEL = "ALPHARJM_LIGHTGBM_OMP_RUNTIME"


def torch_openmp_library_dir() -> Path:
    """Locate the OpenMP runtime bundled with the active PyTorch package."""

    spec = importlib.util.find_spec("torch")
    if spec is None:
        raise RuntimeError("PyTorch is required before launching LightGBM")

    if spec.submodule_search_locations:
        package_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
    elif spec.origin:
        package_dir = Path(spec.origin).resolve().parent
    else:
        raise RuntimeError("Unable to locate the installed PyTorch package")

    library_dir = package_dir / "lib"
    library = library_dir / "libomp.dylib"
    if not library.is_file():
        raise RuntimeError(
            "The active macOS PyTorch package has no bundled libomp.dylib: "
            f"{library}"
        )
    return library_dir


def build_lightgbm_openmp_environment(
    environ: Mapping[str, str],
    library_dir: Path,
) -> dict[str, str]:
    """Return an environment that resolves every libomp reference identically."""

    library_dir = library_dir.resolve()
    paths = [str(library_dir)]
    paths.extend(
        path
        for path in environ.get("DYLD_LIBRARY_PATH", "").split(os.pathsep)
        if path
    )
    unique_paths = list(dict.fromkeys(paths))

    updated = dict(environ)
    updated["DYLD_LIBRARY_PATH"] = os.pathsep.join(unique_paths)
    updated[LIGHTGBM_OMP_SENTINEL] = str(library_dir)
    updated["PYTHONUNBUFFERED"] = "1"
    # If unification ever fails, prefer a clear OpenMP error to silent memory
    # corruption from permitting duplicate runtimes.
    updated.pop("KMP_DUPLICATE_LIB_OK", None)
    return updated


def ensure_macos_lightgbm_openmp_runtime() -> Path | None:
    """Re-exec once so LightGBM, PyTorch, and sklearn share one libomp.

    The guard is macOS-only and changes neither LightGBM parameters nor data.
    It must run before importing PyTorch, sklearn, or LightGBM.
    """

    if sys.platform != "darwin":
        return None

    library_dir = torch_openmp_library_dir()
    if os.environ.get(LIGHTGBM_OMP_SENTINEL) == str(library_dir):
        return library_dir

    updated = build_lightgbm_openmp_environment(os.environ, library_dir)
    os.execve(sys.executable, [sys.executable, *sys.argv], updated)
    raise RuntimeError("os.execve returned while installing the OpenMP guard")
