"""
Builds the native solvers in this folder (stdlib only, so the Docker build can run it before any
dependency is installed):

    python aslite/native/build.py            # portable: runs on any x86-64 / arm64
    NATIVE_MARCH=native python aslite/native/build.py   # tuned to this machine's CPU (don't ship it elsewhere)

Needs a C compiler (cc). Without the built library everything still works: aslite/solvers.py falls back
to sklearn.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {
    'fastlr': 'fastlr.c',
    'fastscore': 'fastscore.c',
}  # library name -> source; a new native module is one more line


def lib_path(name):
    return os.path.join(HERE, f'_{name}.so')


def build(names=None, cc=None):
    cc = cc or os.environ.get('CC', 'cc')
    march = os.environ.get('NATIVE_MARCH')
    for name in names or SOURCES:
        flags = ['-O3', '-fopenmp-simd', '-fPIC', '-shared', '-fno-math-errno']
        if march:
            flags.append(f'-march={march}')
        out = lib_path(name)
        tmp = out + '.tmp'
        subprocess.run([cc, *flags, '-o', tmp, os.path.join(HERE, SOURCES[name]), '-lm'], check=True)
        os.replace(tmp, out)  # atomic: a running process keeps the old file
        print(f'built {out}')


if __name__ == '__main__':
    build(sys.argv[1:] or None)
