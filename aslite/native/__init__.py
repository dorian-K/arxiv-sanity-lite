"""
Native (C) parts, loaded with ctypes: each library is optional. load(name) gives the library, or
None when it isn't built (python aslite/native/build.py) or doesn't match this code's API version, and
callers then use their Python fallback. See build.py.
"""

import ctypes
import os

from aslite.native.build import lib_path

API_VERSIONS = {'fastlr': 2, 'fastscore': 1}
_libs = {}


def load(name):
    if name not in _libs:
        lib = None
        path = lib_path(name)
        if os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                if getattr(lib, f'{name}_version')() != API_VERSIONS[name]:
                    print(f"{path} is from another version of the code: rebuild it (python aslite/native/build.py)")
                    lib = None
            except (OSError, AttributeError) as e:
                print(f"loading {path} failed: {e}")
                lib = None
        _libs[name] = lib
    return _libs[name]
