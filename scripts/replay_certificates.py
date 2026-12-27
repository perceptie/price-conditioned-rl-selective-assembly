"""Replay the frozen degree-of-precision certificates with MPFR 4.2.1.

On macOS supply MPFR_PREFIX and GMP_PREFIX if installed outside default search paths.
Use an empty scratch directory. No reference files in certificates/ are changed.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import hashlib
import argparse

ROOT = Path(__file__).resolve().parents[1]/'certificates'
T6, T7 = ROOT/'theorem6_mpfr', ROOT/'theorem7_directed'
CXX = os.environ.get('CXX','c++')
PY = sys.executable


def verify(directory):
    for line in (directory/'SHA256SUMS').read_text().splitlines():
        sha, file = line.split(None, 1)
        if hashlib.sha256((directory/file).read_bytes()).hexdigest() != sha:
            raise ValueError(f'Input mismatch in {file}')


def compile_one(work, name, flags):
    cmd = [CXX, '-std=c++17', *flags, '-o', name]
    run(cmd, cwd=work, check=True)


def replay(work, selected):
    lib = []
    for prefix in ['MPFR_PREFIX', 'GMP_PREFIX']:
        if prefix in os.environ:
            lib += ['-L' + str(Path(os.environ[prefix]).resolve()/'lib')]
    if sys.platform == 'darwin' and 'MPFR_PREFIX' in os.environ:
        # ctypes resolves only explicit exports by default with the two-level namespace.
        mpfr = ['-Wl,-reexport_library,' + str(Path(os.environ['MPFR_PREFIX']).resolve()/'lib/libmpfr.6.dylib')]
    else:
        mpfr = ['-lmpfr']
    if selected in ('6','both'):
        verify(T6)
        def one(kind):
            compile_one(work,kind,['-O2','-I'+str(T6/'include'),T6/'cert_thm6_mpfr.cpp',*lib,'-lmpfr','-lgmp'])
            data = run([work/kind],cwd=work,capture_output=True,check=True).stdout
            if data != (T6/'expected.json').read_bytes():
                raise ValueError('Theorem 6 replay failed')
            (work/(kind+'.json')).write_bytes(data)
            return hashlib.sha256(data).hexdigest()
        with ThreadPoolExecutor(max_workers=2) as pool:
            print('Theorem 6', *pool.map(one,['first','second']),flush=True)
        run([PY,'-B',T6/'check_endpoints.py','first.json'],cwd=work,check=True)
    if selected in ('7','both'):
        import shutil
        verify(T7)
        shutil.copytree(T7/'inputs',work/'results/thm7')
        (work/'build').mkdir()
        compile_one(work,'build/cert_round.so',['-O2','-fPIC','-shared',T7/'src/cert_round.cpp',*lib,*mpfr])
        compile_one(work,'build/tight_directed.so',['-O3','-frounding-math','-ffp-contract=off',
                                                     '-fPIC','-shared',T7/'src/tight_directed.cpp'])
        run([PY,'-B',T7/'src/t7_verify.py',T7,work/'verified.json'],cwd=work,check=True)
        print('Theorem 7 matched all 9 configurations (54 endpoints)',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--theorem',choices=['6','7','both'],default='both')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Certificate checks require Python assertions.')
    with TemporaryDirectory() as tmp:
        replay(Path(tmp),args.theorem)
