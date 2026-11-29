"""Coalesce only byte-identical frozen arrays in five closed engineering states."""
import argparse, gc, hashlib, json, os, stat, subprocess, time
from collections import Counter
from contextlib import closing
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write

CANDIDATES = ['F_PERF-QUALIFICATION-02/STEP0253',
              'F4-DELTA-QUALIFICATION-01/CONTROL/STEP0002',
              'F4-DELTA-QUALIFICATION-01/TREATMENT/STEP0002',
              'F5-PROGRESS-QUALIFICATION-01/TREATMENT/STEP0002',
              'F5-BALANCE-ENGINEERING-01/STEP0004']
OUT_NAME = 'F5-FROZEN-COALESCE-03'


class HashCache(dict):
    fresh_bytes = 0
    seeded_unique_files = 0


def key(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def owned_file(path, root):
    assert path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
    s = path.stat()
    assert stat.S_ISREG(s.st_mode) and s.st_uid == os.getuid()
    return s


def verified(path, root, cache):
    owned_file(path, root)
    k = key(path)
    if k not in cache:
        value = sha(path); assert key(path) == k
        cache[k] = value
        if isinstance(cache, HashCache): cache.fresh_bytes += k[2]
    return cache[k]


def replace_identical(source, destination, root, expected, cache):
    ss, ds = owned_file(source, root), owned_file(destination, root)
    assert ss.st_dev == ds.st_dev and stat.S_IMODE(ss.st_mode) == stat.S_IMODE(ds.st_mode)
    assert verified(source, root, cache) == verified(destination, root, cache) == expected
    if (ss.st_dev, ss.st_ino) == (ds.st_dev, ds.st_ino): return dict(already_shared=True)
    temp = destination.with_name(destination.name + '.F5-coalesce-' + hashlib.sha256(str(destination).encode()).hexdigest()[:12])
    assert not temp.exists() and temp.parent.resolve().is_relative_to(root.resolve())
    os.link(source, temp)
    assert temp.samefile(source) and verified(temp, root, cache) == expected
    assert key(destination) == (ds.st_dev, ds.st_ino, ds.st_size, ds.st_mtime_ns)
    os.replace(temp, destination)
    fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    assert destination.samefile(source) and verified(destination, root, cache) == expected
    return dict(already_shared=False, destination=str(destination.relative_to(root)),
                SHA256=expected, prior_links=ds.st_nlink, prior_allocated_bytes=ds.st_blocks * 512,
                old_inode=ds.st_ino, new_inode=destination.stat().st_ino)


def read_checkpoint(checkpoint, root, cache):
    import ml_dtypes  # Registers the same bfloat16 dtype used by the original reader.
    complete = checkpoint / 'COMPLETE.json'; receipt = json.loads(complete.read_bytes())
    assert verified(checkpoint / 'structure.pkl', root, cache) == receipt['structure_sha256']
    assert verified(checkpoint / 'INFERENCE.json', root, cache) == receipt['inference_manifest_sha256']
    infer = json.loads((checkpoint / 'INFERENCE.json').read_bytes())
    assert verified(checkpoint / 'inference_tree.pkl', root, cache) == infer['tree_sha256']
    roles = Counter()
    for member in receipt['members']:
        p = checkpoint / member['file']; assert verified(p, root, cache) == member['sha256']
        value = np.load(p, mmap_mode='r', allow_pickle=False)
        if str(value.dtype) != member['dtype']:
            dtype = np.dtype(member['dtype'])
            assert value.dtype.kind == 'V' and dtype.itemsize == value.dtype.itemsize
            value = value.view(dtype)
        assert list(value.shape) == member['shape'] and str(value.dtype) == member['dtype']
        if value.size: value.reshape(-1)[0], value.reshape(-1)[-1]
        roles[member['root_role']] += 1
        del value
    assert set(roles) == {'parameters', 'frozen', 'optimizer', 'ema'}
    return dict(complete_SHA256=sha(complete), members=len(receipt['members']), roles=dict(roles),
                reader='FULL_NPY_MEMBER_READER_SAME_BFLOAT16_VIEW_AND_SHAPE_DTYPE; NO_MODEL_GRAPH_OR_GPU_RELOAD',
                full_content_SHA256_verified_by_unchanged_inode_cache=True)


def transport_ancestor_allowed(pid, name, ancestors):
    return pid in ancestors and name in {'sshd', 'sshd-session'}


def idle_transport_allowed(name, title, parent_uid, parent_name, children, state):
    return (name in {'sshd', 'sshd-session'} and
            title in {'sshd: e1192548@notty', 'sshd-session: e1192548@notty'} and
            parent_uid == 0 and parent_name in {'sshd', 'sshd-session'} and
            not children.strip() and state.startswith('S'))


def no_open_checkpoint_files(checkpoints):
    gc.collect(); opened = []; exempted = []; ancestors = set(); pid = os.getppid()
    while pid > 1:
        ancestors.add(pid)
        data = (Path('/proc') / str(pid) / 'status').read_text().splitlines()
        pid = int(next(x.split(':', 1)[1] for x in data if x.startswith('PPid:')))
    for process in Path('/proc').iterdir():
        if not process.name.isdecimal(): continue
        try:
            if process.stat().st_uid != os.getuid(): continue
            for fd in (process / 'fd').iterdir():
                try: p = Path(os.readlink(fd))
                except FileNotFoundError: continue
                if any(p.is_relative_to(c) for c in checkpoints): opened.append(dict(pid=int(process.name), fd=fd.name))
        except PermissionError:
            name = (process / 'comm').read_text().strip()
            own = transport_ancestor_allowed(int(process.name), name, ancestors)
            data = (process / 'status').read_text().splitlines()
            parent = Path('/proc') / next(x.split(':', 1)[1].strip() for x in data if x.startswith('PPid:'))
            state = next(x.split(':', 1)[1].strip() for x in data if x.startswith('State:'))
            title = (process / 'cmdline').read_bytes().split(b'\0')[0].decode()
            children = (process / 'task' / process.name / 'children').read_text()
            idle = idle_transport_allowed(name, title, parent.stat().st_uid, (parent / 'comm').read_text().strip(), children, state)
            if not (own or idle): raise
            exempted.append(dict(pid=int(process.name), name=name,
                reason='OWN_SSH_TRANSPORT_ANCESTOR' if own else 'ROOT_HOSTED_IDLE_NOTTY_NO_CHILDREN_TRANSPORT',
                title=title, children=children.strip()))
        except (FileNotFoundError, ProcessLookupError): continue
    assert not opened, opened
    return exempted


def reuse_prior_validation(root, canonical, cache):
    prior = root / 'F5-FROZEN-COALESCE-01'
    failure = json.loads((prior / 'FAILURE.json').read_bytes())
    assert failure['error_type'] == 'PermissionError' and '/proc/' in failure['error'] and '/fd' in failure['error']
    assert not (prior / 'journal').exists(), 'Old file effects are not proven absent'
    second = root / 'F5-FROZEN-COALESCE-02'
    second_failure = json.loads((second / 'FAILURE.json').read_bytes())
    assert second_failure['error_type'] == 'PermissionError' and not (second / 'journal').exists()
    old_source = root / 'CODE_F5_FROZEN_COALESCE_01/v92_frozen_coalesce.py'
    assert sha(old_source) == '08d351191f8c04b2c416381399018c2e9663294a03156f8e5b97085705ae2937'
    proof_path = prior / 'VERIFIED_PLAN.private.json'; proof = json.loads(proof_path.read_bytes())
    cutoff = proof_path.stat().st_mtime_ns
    def seed(path, expected):
        s = owned_file(path, root); k = key(path)
        if s.st_mtime_ns <= cutoff and s.st_ctime_ns <= cutoff and k not in cache:
            cache[k] = expected; cache.seeded_unique_files += 1
    for relative in CANDIDATES:
        cp = root / relative; complete = cp / 'COMPLETE.json'
        assert sha(complete) == proof['checkpoints_before'][relative]['complete_SHA256']
        receipt = json.loads(complete.read_bytes())
        for m in receipt['members']:
            assert (cp / m['file']).stat().st_size == m['bytes']
            seed(cp / m['file'], m['sha256'])
        seed(cp / 'structure.pkl', receipt['structure_sha256'])
        seed(cp / 'INFERENCE.json', receipt['inference_manifest_sha256'])
        infer = json.loads((cp / 'INFERENCE.json').read_bytes()); seed(cp / 'inference_tree.pkl', infer['tree_sha256'])
    for row in proof['files']:
        destination = Path(row['destination'])
        assert not list(destination.parent.glob(destination.name + '.F5-coalesce-*'))
        seed(Path(row['source']), row['expected'])
    return dict(prior_verified_plan_SHA256=sha(proof_path), prior_source_SHA256=sha(old_source),
                old_failure_before_journal_and_replacement=True, unchanged_mtime_ctime_size_only=True,
                seeded_unique_files=cache.seeded_unique_files)


def run(root):
    from hopper_pbs import PBS, native
    from scripts.pi0292.durable import OwnerLock
    from scripts.pi0294.e1.journal import Journal
    assert os.getuid() == 22182
    root = root.resolve(); out = root / OUT_NAME
    with closing(OwnerLock(root / 'SUBMIT.lock')):
        assert not out.exists(), 'Reconcile existing or uncertain file-management effects; no replay'
        assert not subprocess.check_output([str(PBS / 'qselect'), '-q', '@hopper-m-02', '-u', 'e1192548'], text=True).split()
        canonical = root / 'F5-TREATMENT-FORMAL-0000-0250-01/STEP0000'
        assert sha(canonical / 'COMPLETE.json') == '90f9b68338b5a9bc6589dbe0fa8c211b1f4cdbf408f4baf2264d5821eb763951'
        cm = json.loads((canonical / 'COMPLETE.json').read_bytes())
        frozen = {m['tree_path']: m for m in cm['members'] if m['root_role'] == 'frozen'}
        assert len(frozen) == 32
        plan = []; snapshots = {}; old_inodes = {}; cache = HashCache(); started = time.monotonic()
        out.mkdir(mode=0o700)
        reused = reuse_prior_validation(root, canonical, cache)
        for m in frozen.values(): assert verified(canonical / m['file'], root, cache) == m['sha256']
        for relative in CANDIDATES:
            checkpoint = root / relative
            capsule = next(p for p in checkpoint.parents if (p / 'ACCEPTED_ACTUAL.json').exists())
            job = native(json.loads((capsule / 'ACCEPTED_ACTUAL.json').read_bytes())['job'])
            assert job['job_state'] == 'F' and job['Job_Owner'].split('@')[0] == 'e1192548'
            snapshots[relative] = read_checkpoint(checkpoint, root, cache)
            for m in json.loads((checkpoint / 'COMPLETE.json').read_bytes())['members']:
                if m['root_role'] != 'frozen': continue
                c = frozen[m['tree_path']]
                assert all(m[k] == c[k] for k in ['sha256', 'bytes', 'dtype', 'shape'])
                src, dst = canonical / c['file'], checkpoint / m['file']
                ss, ds = src.stat(), dst.stat(); assert ss.st_dev == ds.st_dev
                identity = (ds.st_dev, ds.st_ino)
                old_inodes.setdefault(identity, dict(links=ds.st_nlink, selected_paths=0, allocated_bytes=ds.st_blocks * 512))['selected_paths'] += 1
                plan.append(dict(source=str(src), destination=str(dst), expected=m['sha256']))
        write(out / 'VERIFIED_PLAN.private.json', dict(files=plan, checkpoints_before=snapshots))
        transports = no_open_checkpoint_files([canonical, *(root / p for p in CANDIDATES)])
        before = int(subprocess.check_output(['df', '-B1', '--output=avail', str(root)], text=True).splitlines()[-1])
        journal = Journal(out / 'journal', out.name); changed = []
        for index, row in enumerate(plan):
            changed.append(journal.once(f'frozen-{index:03d}', row,
                lambda row=row: replace_identical(Path(row['source']), Path(row['destination']), root, row['expected'], cache)))
        after_read = {p: read_checkpoint(root / p, root, cache) for p in CANDIDATES}
        assert after_read == snapshots
        assert sha(canonical / 'COMPLETE.json') == '90f9b68338b5a9bc6589dbe0fa8c211b1f4cdbf408f4baf2264d5821eb763951'
        after = int(subprocess.check_output(['df', '-B1', '--output=avail', str(root)], text=True).splitlines()[-1])
        reclaimed = sum(x['allocated_bytes'] for x in old_inodes.values() if x['links'] == x['selected_paths'])
        assert after > 60 * 1024 ** 3
        write(out / 'ACTUAL.json', dict(
            status='FIVE_CLOSED_ENGINEERING_STATES_FROZEN_BYTES_COALESCED_FULL_MEMBER_READ_SHA_PASS',
            checkpoints=CANDIDATES, checkpoint_readers_before_after=after_read,
            protected_canonical=str(canonical.relative_to(root)), frozen_members_per_checkpoint=32,
            frozen_path_replacements=sum(not x['already_shared'] for x in changed),
            unique_old_inodes_whose_all_links_replaced=sum(x['links'] == x['selected_paths'] for x in old_inodes.values()),
            expected_released_allocated_bytes_all_old_links_covered=reclaimed,
            actual_filesystem_available_before_bytes=before, actual_filesystem_available_after_bytes=after,
            observed_net_filesystem_available_delta_bytes=after-before,
            filesystem_delta_may_include_other_users_unrelated_activity=True,
            full_file_SHA256_verified_before_replacement=True, logical_checkpoint_paths_and_all_manifest_SHA256_unchanged=True,
            prior_full_SHA_validation_reused=reused, classified_nonworkload_SSH_transports=transports,
            all_unclassified_unreadable_fd_checks_still_reject=True,
            all_nonfrozen_parameter_EMA_Adam_arrays_untouched=True, no_model_or_private_dataset_or_unique_weight_deleted=True,
            full_member_reader_after=True, additional_neural_restore_or_inference=False,
            original_formal_storage_gate_bytes=60 * 1024 ** 3, gate_currently_passes=True,
            original_frozen_model_data_scientific_receipts_unchanged=True,
            source_SHA256=sha(Path(__file__)), private_plan_SHA256=sha(out / 'VERIFIED_PLAN.private.json'),
            actual_fresh_hashed_bytes_this_run=cache.fresh_bytes,
            validated_unique_file_bytes_including_prior_proof=sum(k[2] for k in cache), elapsed_seconds=time.monotonic()-started,
            GPU_jobs=0, optimizer_updates=0, model_calls=0, physics_ticks=0))
        print(json.dumps(dict(status='FROZEN_COALESCE_COMPLETE', expected_released_bytes=reclaimed,
                              available_before=before, available_after=after,
                              original60GiB_gate_passes=True)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    args = p.parse_args()
    try: run(args.root)
    except BaseException as exc:
        out = args.root / OUT_NAME
        if out.exists() and not (out / 'FAILURE.json').exists():
            write(out / 'FAILURE.json', dict(error_type=type(exc).__name__, error=str(exc),
                preserve_journal_and_unknown_effects=True, no_automatic_retry=True))
        raise
