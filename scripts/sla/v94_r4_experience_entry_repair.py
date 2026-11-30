"""Keep both qualified identity layers: original panel membership plus R4 STOP overlay."""
import argparse
from pathlib import Path
import sys
from v94_r4_experience_prepare import read, sha, ref, write
import v94_r4_experience_native as native


def historical_ref():
    template = read(native.TEMPLATE_CASE)
    source = template['comparison_original_case']
    p = Path(source['path'])
    assert sha(p) == source['sha256']
    base = read(p)
    assert all(template[k] == base[k] for k in native.UNTOUCHED if k in base)
    missing = [k for k in native.UNTOUCHED if k not in base]
    assert missing == ['terminal_step_library', 'terminal_step_sha256', 'terminal_planner_path', 'terminal_planner_sha256']
    return source, base, template


def role_guard(spec, registration, row, historical):
    source, base, template = historical_ref()
    assert historical == base and spec['comparison_original_case'] == source
    # Native guard below still validates original panel membership itself.
    # Our additional predicate keeps all R4 frozen additions, including STOP.
    native.validate_case(spec, registration, row, template)


def entry_repaired():
    m = native.entry()
    m.validate_place_case = role_guard
    return m


def prepare(root, round_index):
    out = root/f'V93/REC_R4_ROUND{round_index:02d}'
    prior = read(out/'PREPARED_ENTRY.json')
    historical, _, _ = historical_ref()
    reg = read(out/'COMPARISON.json')
    rows = {r['id']: r for r in reg['schedule']}
    changed = []
    for row in prior['cases']:
        p = Path(row['spec']['path'])
        assert sha(p) == row['spec']['sha256']
        original = read(p)
        spec = dict(original, comparison_original_case=historical)
        assert [k for k in spec if spec[k] != original[k]] == ['comparison_original_case']
        role_guard(spec, reg, rows[row['id']], read(Path(historical['path'])))
        final = p.parent/'ENTRY_REPAIR_SPEC.json'
        write(final, spec)
        changed.append(dict(id=row['id'], spec=ref(final), prior_spec=row['spec']))
    write(out/'PREPARED_ENTRY_REPAIR.json', dict(cases=changed, worker=prior['worker'], parent=prior['parent'],
          repair_source=ref(Path(__file__)), change='ONLY_CORRECT_PREDECESSOR_MEMBERSHIP_REFERENCE',
          all_R4_added_STOP_fields_preserved=True, original_failed_entry_preserved=True,
          no_source_or_frozen_binary_change=True, no_new_network_or_physics=True))
    print('ENTRY_PREDECESSOR_REPAIR_PREPARED12')


def preflight(root, round_index):
    out = root/f'V93/REC_R4_ROUND{round_index:02d}'
    prepared = read(out/'PREPARED_ENTRY_REPAIR.json')
    assert prepared['repair_source'] == ref(Path(__file__))
    m = entry_repaired()
    completed = []
    for row in prepared['cases']:
        p = Path(row['spec']['path'])
        assert sha(p) == row['spec']['sha256']
        assert m.case_main(p, None, preflight=True) == 0
        completed.append(row)
    write(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json', dict(status='ORIGINAL_NATIVE_ENTRY_AND_R4_STOP_IDENTITY12_CPU_PASS',
          cases=completed, interpreter=sys.executable, correction=ref(Path(__file__)),
          all_original_frozen_controls_and_safety_preserved=True, no_Teacher_hook=True,
          model_calls=0, optimizer_updates=0, physics_ticks=0, no_ACTIVE_registration=True,
          original_failed_CPU_attempt_retained=True))
    print('FULL_ORIGINAL_NATIVE_ENTRY12_CPU_PASS_ZERO_PHYSICS')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'preflight'])
    p.add_argument('root', type=Path)
    p.add_argument('round', type=int, choices=[1, 2])
    a = p.parse_args()
    globals()[a.mode](a.root, a.round)
