"""Read-only bounded frozen-copy audit, no deletion/rebinding or weight loading."""
import argparse, json, os, stat, subprocess
from collections import Counter
from pathlib import Path
from hopper_pbs import PBS, native
from v91_runtime_audit import sha, write


def run(root):
    assert os.getuid() == 22182
    assert not subprocess.check_output([str(PBS / 'qselect'), '-q', '@hopper-m-02', '-u', 'e1192548'], text=True).split()
    canonical = root / 'F5-TREATMENT-FORMAL-0000-0250-01/STEP0000'
    original = json.loads((canonical / 'COMPLETE.json').read_bytes())
    members = {m['tree_path']: m for m in original['members'] if m['root_role'] == 'frozen'}
    candidates = ['F4-DELTA-QUALIFICATION-01/CONTROL/STEP0002',
                  'F4-DELTA-QUALIFICATION-01/TREATMENT/STEP0002',
                  'F5-PROGRESS-QUALIFICATION-01/TREATMENT/STEP0002',
                  'F5-BALANCE-ENGINEERING-01/STEP0004']
    inventory = []; cases = []; unique = {}
    for relative in candidates:
        checkpoint = root / relative
        if not (checkpoint / 'COMPLETE.json').exists():
            cases.append(dict(checkpoint=relative, present=False)); continue
        capsule = next(p for p in checkpoint.parents if (p / 'ACCEPTED_ACTUAL.json').exists())
        job = native(json.loads((capsule / 'ACCEPTED_ACTUAL.json').read_bytes())['job'])
        assert job['job_state'] == 'F' and job['Job_Owner'].split('@')[0] == 'e1192548'
        receipt = json.loads((checkpoint / 'COMPLETE.json').read_bytes()); selected = []
        for member in receipt['members']:
            if member['root_role'] != 'frozen': continue
            same = members.get(member['tree_path'])
            assert same is not None
            assert all(member[k] == same[k] for k in ['sha256', 'bytes', 'dtype', 'shape'])
            destination, source = checkpoint / member['file'], canonical / same['file']
            for path in [destination, source]:
                assert path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
                s = path.stat(); assert stat.S_ISREG(s.st_mode) and s.st_uid == 22182 and s.st_size == member['bytes']
            ds, ss = destination.stat(), source.stat()
            row = dict(destination=str(destination.relative_to(root)), canonical=str(source.relative_to(root)),
                       declared_SHA256=member['sha256'], bytes=member['bytes'],
                       allocated_blocks_bytes=ds.st_blocks * 512, links=ds.st_nlink,
                       same_inode=(ds.st_dev, ds.st_ino) == (ss.st_dev, ss.st_ino),
                       same_filesystem=ds.st_dev == ss.st_dev)
            if not row['same_inode'] and row['same_filesystem'] and ds.st_nlink == 1:
                unique[(ds.st_dev, ds.st_ino)] = ds.st_blocks * 512
            selected.append(row); inventory.append(row)
        cases.append(dict(checkpoint=relative, present=True, closed_job=job['Job_Name'],
                          frozen_members=len(selected), declared_bytes=sum(x['bytes'] for x in selected),
                          candidate_unshared_allocated_bytes=sum(x['allocated_blocks_bytes'] for x in selected
                              if not x['same_inode'] and x['same_filesystem'] and x['links'] == 1),
                          already_canonical_inodes=sum(x['same_inode'] for x in selected)))
    private = root / 'F5_FROZEN_DUPLICATE_INVENTORY.private.json'
    write(private, dict(rows=inventory))
    write(root / 'F5_FROZEN_DUPLICATE_METADATA_AUDIT_ACTUAL.json', dict(
        status='BOUNDED_CLOSED_ENGINEERING_FROZEN_COPY_METADATA_AUDIT_ONLY_NO_DELETION',
        protected_canonical=str(canonical.relative_to(root)),
        protected_canonical_complete_SHA256=sha(canonical / 'COMPLETE.json'),
        candidates=cases, candidate_unshared_allocated_bytes=sum(unique.values()),
        current_available_bytes=int(subprocess.check_output(['df', '-B1', '--output=avail', str(root)], text=True).splitlines()[-1]),
        candidate_estimate_not_actual_freed_bytes=True,
        no_weight_or_Adam_or_checkpoint_or_path_deleted_or_rebound=True,
        actual_file_SHA256_reverification_before_any_rebinding_required=True,
        full_checkpoint_reader_verification_after_any_rebinding_required=True,
        private_member_inventory_SHA256=sha(private), source_SHA256=sha(Path(__file__)),
        protected_R4_pretrained_current_formal_and_all_active_dependencies_untouched=True,
        model_calls=0, optimizer_updates=0, physics_ticks=0))
    print(json.dumps(dict(candidates=cases, candidate_allocated_bytes=sum(unique.values()),
                          actually_freed_bytes=0)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(**vars(p.parse_args()))
