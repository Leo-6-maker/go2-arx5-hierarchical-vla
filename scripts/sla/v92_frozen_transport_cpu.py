"""Check only the new SSH classifier; retain proven byte-operation fixture results."""
import argparse, ast, hashlib, json
from pathlib import Path
from v91_runtime_audit import sha, write
from v92_frozen_coalesce import idle_transport_allowed


def functions(path):
    source = path.read_text()
    return {x.name: hashlib.sha256(ast.get_source_segment(source, x).encode()).hexdigest()
            for x in ast.parse(source).body if isinstance(x, ast.FunctionDef)}


def run(root, original):
    new = Path(__import__('v92_frozen_coalesce').__file__)
    before, after = functions(original), functions(new)
    reused = ['key', 'owned_file', 'verified', 'replace_identical', 'read_checkpoint']
    assert all(before[k] == after[k] for k in reused)
    valid = ['sshd-session', 'sshd-session: e1192548@notty', 0, 'sshd-session', '', 'S (sleeping)']
    assert idle_transport_allowed(*valid)
    wrong = []
    for index, value in [(0, 'python'), (1, 'sshd-session: e1192548@internal-sftp'),
                         (1, 'sshd-session: another@notty'), (2, 22182), (3, 'python'),
                         (4, '4321'), (5, 'R (running)')]:
        case = valid.copy(); case[index] = value; assert not idle_transport_allowed(*case); wrong.append(index)
    target = root / 'F5_FROZEN_TRANSPORT_CPU_ACTUAL.json'; assert not target.exists()
    write(target, dict(status='ROOT_HOSTED_IDLE_TRANSPORT_CLASSIFIER7_NEGATIVE_CASES_PASS_BYTE_HELPERS_IDENTICAL',
        tested_negative_cases=len(wrong), byte_helpers_AST_identical=reused, original_source_SHA256=sha(original),
        coalescer_source_SHA256=sha(new), source_SHA256=sha(Path(__file__)),
        no_blanket_unreadable_process_exception=True, SFTP_children_or_unknown_workload_rejected=True,
        model_calls=0, real_checkpoint_mutations=0, optimizer_updates=0, physics_ticks=0))
    print('IDLE_TRANSPORT_CPU_PASS7_REJECTIONS_BYTE_OPERATIONS_UNCHANGED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    p.add_argument('original', type=Path); run(**vars(p.parse_args()))
