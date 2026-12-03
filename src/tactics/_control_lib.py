"""Typed interface to the CMake-built C++17 control library."""
import ctypes as ct
import sys
from pathlib import Path

_extension = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
_path = Path(__file__).resolve().with_name("control." + _extension)
try:
    library = ct.CDLL(str(_path))
except OSError as error:
    raise ImportError(f"Cannot load {_path.name}. Build and install the native library as described in README.md.") from error


def bind(name, result, *arguments):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = arguments
    return function
