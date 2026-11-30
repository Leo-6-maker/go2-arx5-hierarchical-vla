"""Bind published N1 code, recheck CPU entry, register and launch once with existing owner."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path


def launch(root, commit):
    prepared = root / 'GQ/F6_N1_OVERLAY_03'
    parent = json.loads((prepared / 'PARENT_UNREGISTERED.json').read_bytes())
    runtime = Path(parent['registered_root'])
    assert os.getuid() == 2009 and os.uname().nodename == 'corelab-4080s'
    assert not (runtime / 'EXECUTION_SPEC.json').exists()
    assert not (runtime / 'LAUNCH_ACTUAL.private.json').exists()
    sys.path[:0] = parent['native_environment']['PYTHONPATH'].split(':')
    from go2arx5_vla.world_model.mfree_recovery_v2 import register, launch_service
    from scripts.pi0292.durable import OwnerLock, write
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with closing(OwnerLock(root / 'F6_N1_DISPATCH.lock')):
        with closing(OwnerLock(parent['mobile_world_lock'])):
            pass  # The actual parent reacquires and holds this lock throughout the card.
        mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        assert int(mem['MemAvailable'].split()[0]) * 1024 >= 36 * 1024**3
        disk = os.statvfs(runtime)
        assert disk.f_bavail * disk.f_frsize >= 60 * 1024**3
        authority = json.loads(Path(parent['gq_actual_authority']['path']).read_bytes())
        assert authority['actual_grant'] and authority['native_starts_max'] == 1
        assert authority['total_physics_cap'] == 6204
        assert sha(parent['gq_actual_authority']['path']) == parent['gq_actual_authority']['sha256']
        source = Path(parent['source_root'])
        for p, h in parent['source_files'].items():
            assert sha(source / p) == h, p
        deadline = min(1796445712, time.time() + 4200)
        published = runtime / 'templates' / ('published-' + commit[:8])
        published.mkdir(mode=0o700)
        templates = []
        for old in parent['gq_templates']:
            spec = json.loads(Path(old).read_bytes())
            spec.update(source_sha=commit, deadline_epoch=deadline,
                campaign_deadline_epoch=deadline, allocation_deadline_epoch=deadline)
            spec['stage_identity_sha256'] = hashlib.sha256((commit +
                sha(spec['gq_actual_authority']['path']) + sha(spec['gq_reference_CPU']['path'])).encode()).hexdigest()
            path = published / Path(old).name
            write(path, spec)
            checked = subprocess.run([spec['python'], '-B', str(source / 'scripts/sla/gq_stop_native.py'),
                '--cpu', str(path)], cwd=source, env=dict(os.environ, **spec['native_environment']),
                capture_output=True, text=True, timeout=180)
            (published / 'CPU.log').write_text(checked.stdout + checked.stderr)
            assert checked.returncode == 0, checked.stderr
            templates.append(str(path))
        assert len(templates) == 1
        parent.update(source_sha=commit, deadline_epoch=deadline, campaign_deadline_epoch=deadline,
            allocation_deadline_epoch=deadline, gq_templates=templates)
        write(prepared / ('PARENT_PUBLISHED_' + commit[:8] + '.json'), parent)
        receipt = register(parent, [(runtime, parent)])
        write(prepared / 'REGISTERED_ACTUAL.json', receipt)
        actual = launch_service(parent, 'wm02-V92-F6-GQ-N1-01',
            '--core-hopper-collection', bootstrap='v6_bootstrap.py')
        print(json.dumps(actual), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('commit')
    a = p.parse_args()
    launch(a.root, a.commit)
