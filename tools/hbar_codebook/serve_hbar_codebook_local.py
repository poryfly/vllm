#!/usr/bin/env python3
'''Serve with the repo sources of hbar_codebook*.py loaded in-process.

The installed vllm package is not modified; the modules are loaded at import
time so engine core subprocesses inherit them.

Usage: serve_hbar_codebook_local.py <model> [vllm serve options]
'''

import importlib.util
import os
import pathlib
import sys

os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')

def _source_dir():
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / 'vllm',
                 here.parents[2] / 'vllm' / 'vllm'):
        q = base / 'model_executor' / 'layers' / 'quantization' / 'hbar_codebook.py'
        if q.exists():
            return q.parent
    raise SystemExit(f'cannot locate hbar_codebook.py from {here}')


SRC = _source_dir()
PKG = 'vllm.model_executor.layers.quantization'

import vllm.model_executor.layers.quantization as qpkg  # noqa: E402

for name in ('hbar_codebook_triton', 'hbar_codebook'):
    spec = importlib.util.spec_from_file_location(f'{PKG}.{name}', SRC / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f'{PKG}.{name}'] = mod
    spec.loader.exec_module(mod)
    setattr(qpkg, name, mod)

cls = qpkg.get_quantization_config('hbar_codebook')
active = pathlib.Path(sys.modules[cls.__module__].__file__).resolve()
assert active == SRC / 'hbar_codebook.py', f'installed module active: {active}'
print('using repo sources:', SRC, flush=True)

from vllm.entrypoints.cli.main import main  # noqa: E402

if __name__ == '__main__':
    # Engine core subprocesses re-import __main__ (spawn), so the CLI must only
    # run in the parent; children still get the repo modules loaded above.
    sys.argv = ['vllm', 'serve', *sys.argv[1:]]
    main()
