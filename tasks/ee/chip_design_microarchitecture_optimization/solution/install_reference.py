"""Install manifest-bound editable RTL; verify original capture identity, never score."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile


def sha(data):return hashlib.sha256(data).hexdigest()


def install(bundle, app, baseline, tools):
    sys.path.insert(0,str(tools))
    from submission import EDITABLE_MODULES,PARAMETERS,HELPERS,read_submission,capture,open_root
    from rtl_snapshot import verify_snapshot
    record=json.loads((bundle/'manifest.json').read_text())
    if record.get('format')!=1 or record.get('purpose')!='reference-source-installation':
        raise ValueError('Expected explicit source installation manifest')
    original=verify_snapshot(baseline)
    if original['rtl_sha256']!=record['baseline_sha256']:raise ValueError('Baseline differs')
    data=read_submission(bundle)
    if {n:sha(raw) for n,raw in data.items()}!=record['files']:raise ValueError('Bundled editable source differs')
    required={f'hw/{n}.sv' for n in EDITABLE_MODULES}|{PARAMETERS}
    if not required<=data.keys() or any(n not in required and not n.startswith(HELPERS+'/') for n in data):
        raise ValueError('Source exceeds original editable boundary')
    # Verify reconstruction before changing the workspace, using the original capture.
    with tempfile.TemporaryDirectory(prefix='noc-reference-check-') as directory:
        checked=capture(bundle,baseline,Path(directory)/'capture')
        if checked['rtl_sha256']!=record['accepted_rtl_sha256']:raise ValueError('Manifest/full capture mismatch')
    app=Path(os.path.abspath(app))
    fd=open_root(app);os.close(fd)  # Reject symlinks in every root ancestor.
    def safe_parent(relative):
        path=app
        for component in Path(relative).parts[:-1]:
            path=path/component
            if path.is_symlink():raise ValueError('Symlink in installation path')
            if path.exists() and not path.is_dir():raise ValueError('Non-directory installation path')
            path.mkdir(exist_ok=True)
        target=app/relative
        if target.is_symlink() or (target.exists() and not target.is_file()):raise ValueError('Nonregular installation target')
        return target
    # Preflight all targets before cleanup; never delete outside declared helper root.
    for name in data:safe_parent(name)
    helper=safe_parent(HELPERS+'/placeholder').parent
    for path in helper.rglob('*'):
        mode=path.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):raise ValueError('Nonregular old helper entry')
    shutil.rmtree(helper)
    helper.mkdir()
    for name,raw in data.items():
        target=safe_parent(name)
        with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.reference-',delete=False) as stream:
            temporary=Path(stream.name)
            try:
                stream.write(raw);stream.flush();os.fsync(stream.fileno());temporary.chmod(0o644)
                os.replace(temporary,target)
            finally:temporary.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix='noc-reference-installed-') as directory:
        observed=capture(app,baseline,Path(directory)/'capture')
        if observed['rtl_sha256']!=record['accepted_rtl_sha256']:raise ValueError('Installed source capture differs')
    return {'installed_rtl_sha256':observed['rtl_sha256'],'bundle_manifest_sha256':sha((bundle/'manifest.json').read_bytes()),
            'baseline_sha256':original['rtl_sha256'],'editable_files':len(data),'evaluation_executed':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent/'reference')
    p.add_argument('--app',type=Path,default=Path('/app'))
    p.add_argument('--baseline',type=Path,default=Path('/opt/task_noc/baseline'))
    p.add_argument('--tools',type=Path,default=Path('/opt/task_noc/public/build'))
    a=p.parse_args();print(json.dumps(install(a.bundle,a.app,a.baseline,a.tools)))
if __name__=='__main__':main()
