"""Fresh run directories, strict JSON, source/array hashes and provenance."""
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
from uuid import uuid4
import os
import numpy as np


def clean(value):
    if is_dataclass(value):
        return clean(asdict(value))
    if isinstance(value, dict):
        return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False)+'\n')


def array_hash(array: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(str(array.shape).encode())
    h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def fresh_directory(root: Path, label: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = root / (stamp+'-'+label+'-'+uuid4().hex[:8])
    path.mkdir(exist_ok=False)
    return path


def provenance(root: Path) -> dict:
    hashes = {}
    files = [root/'pyproject.toml',root/'spec.md',root/'docs/archive/PILOT.md']
    for directory in ['src','configs','test']:
        files += sorted((root/directory).rglob('*.py')) + sorted((root/directory).rglob('*.toml'))
    for path in files:
        if path.is_file():
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    def git(*args):
        try:
            run = subprocess.run(['git','-C',str(root),*args], capture_output=True, text=True, timeout=5)
            return run.stdout.strip() if run.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    # Do not describe an enclosing repository as this independent project's revision.
    top = git('rev-parse','--show-toplevel')
    own_git = top is not None and Path(top).resolve() == root.resolve()
    from contextlib import redirect_stdout
    stream = io.StringIO()
    with redirect_stdout(stream):
        np.show_config()
    import matplotlib
    return {'created_utc': datetime.now(timezone.utc).isoformat(), 'python':sys.version,
            'platform':platform.platform(), 'numpy':np.__version__, 'matplotlib':matplotlib.__version__,
            'device':'cpu', 'checkpoint':None, 'learned_model':False,
            'revision':git('rev-parse','HEAD') if own_git else None,
            'dirty_status':git('status','--porcelain') if own_git else None,
            'revision_note':'independent project; source hashes authoritative when no own Git revision',
            'source_hashes':hashes, 'numpy_build':stream.getvalue(),
            'thread_environment':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']}}
