"""Exercise coalescing/reader failures only on small newly created CPU fixtures."""
import argparse, json, os
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write
from v92_frozen_coalesce import replace_identical, read_checkpoint, transport_ancestor_allowed


def run(root):
    out = root / 'F5_FROZEN_COALESCE_CPU_01'; out.mkdir(mode=0o700)
    assert transport_ancestor_allowed(10, 'sshd-session', {10})
    assert not transport_ancestor_allowed(10, 'python', {10})
    assert not transport_ancestor_allowed(20, 'sshd-session', {10})
    source, first, second, bad = (out / x for x in ['source.npy', 'first.npy', 'second.npy', 'bad.npy'])
    array = np.arange(8, dtype=np.float32)
    for p, value in [(source, array), (first, array), (bad, array + 1)]:
        with p.open('xb') as f: np.save(f, value, allow_pickle=False)
    os.link(first, second); expected = sha(source); cache = {}
    untouched = bad.stat().st_ino
    try: replace_identical(source, bad, out, expected, cache)
    except AssertionError: pass
    else: raise AssertionError('Different bytes accepted')
    assert bad.stat().st_ino == untouched and not bad.samefile(source)
    try: replace_identical(source, first, out / 'absent-root', expected, cache)
    except AssertionError: pass
    else: raise AssertionError('Outside root accepted')
    for destination in [first, second]:
        replace_identical(source, destination, out, expected, cache)
        assert destination.samefile(source) and sha(destination) == expected
    assert replace_identical(source, first, out, expected, cache)['already_shared']
    checkpoint = out / 'checkpoint'; checkpoint.mkdir(mode=0o700)
    members = []
    for i, role in enumerate(['parameters', 'frozen', 'optimizer', 'ema']):
        p = checkpoint / f'{i:06d}.npy'
        with p.open('xb') as f: np.save(f, np.array([i], np.float32), allow_pickle=False)
        members.append(dict(file=p.name, sha256=sha(p), bytes=p.stat().st_size,
                            dtype='float32', shape=[1], root_role=role))
    for name in ['structure.pkl', 'inference_tree.pkl']: (checkpoint / name).write_bytes(b'fixture-not-unpickled')
    write(checkpoint / 'INFERENCE.json', dict(tree_sha256=sha(checkpoint / 'inference_tree.pkl')))
    write(checkpoint / 'COMPLETE.json', dict(members=members, structure_sha256=sha(checkpoint / 'structure.pkl'),
        inference_manifest_sha256=sha(checkpoint / 'INFERENCE.json')))
    good = read_checkpoint(checkpoint, out, {})
    assert good['members'] == 4
    corrupt = checkpoint / members[2]['file']
    with corrupt.open('wb') as f: np.save(f, np.array([999], np.float32), allow_pickle=False)
    try: read_checkpoint(checkpoint, out, {})
    except AssertionError: pass
    else: raise AssertionError('Corrupt optimizer member accepted by reader')
    write(root / 'F5_FROZEN_COALESCE_CPU_ACTUAL.json', dict(
        status='FROZEN_COALESCE_IDENTICAL_SHARED_LINK_AND_REJECTION_CPU_FIXTURES_PASS',
        different_hash_rejected_before_replacement=True, outside_root_rejected=True,
        two_old_shared_links_coalesced_and_bytes_identical=True, already_shared_identity=True,
        full_four_role_member_reader_checks=True, corrupt_optimizer_member_rejected=True,
        only_own_SSH_ancestor_unreadable_fd_exemption=True,
        only_new_tiny_fixture_files_touched=True, real_checkpoint_mutations=0,
        source_SHA256=sha(Path(__file__)), coalescer_SHA256=sha(Path(__import__('v92_frozen_coalesce').__file__)),
        GPU_jobs=0, model_calls=0, optimizer_updates=0, physics_ticks=0))
    print('FROZEN_COALESCE_CPU_FIXTURE_PASS_NO_REAL_CHECKPOINT_MUTATION', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(**vars(p.parse_args()))
