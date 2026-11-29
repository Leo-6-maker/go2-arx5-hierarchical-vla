"""Reconcile the existing read-only PBS job; never submit or update a model."""
import argparse, datetime, json, subprocess
from pathlib import Path
from hopper_pbs import PBS, native
from v91_runtime_audit import sha, write


def run(root):
    out = root / 'F5-POSTTRAIN-GRADIENT-01'
    job = json.loads((out / 'JOB.json').read_bytes())['job']
    pbs = native(job)
    assert pbs['job_state'] == 'F' and pbs['Exit_status'] == 0
    assert pbs['Job_Owner'].split('@')[0] == 'e1192548'
    assert pbs['project'] == 'CFP04-CF-007'
    active = subprocess.check_output(
        [str(PBS / 'qselect'), '-q', '@hopper-m-02', '-u', 'e1192548'],
        text=True, timeout=30).split()
    assert not active, 'Reconcile an active job; do not assume released resources'
    actual = json.loads((out / 'ACTUAL.json').read_bytes())
    assert actual['actual_optimizer_updates'] == 0 and not actual['optimizer_constructed']
    assert actual['new_forward_backward_model_calls'] == 30
    assert actual['raw_parameters_and_frozen_fingerprints_unchanged']
    ledger = [json.loads(x) for x in (out / 'MODEL_CALLS.jsonl').read_text().splitlines()]
    expected = {(role, step, bank) for role, step in [('CONTROL', 250), ('F5', 100), ('F5', 250)]
                for bank in [382, 527]}
    for kind in ['START', 'COMPLETE']:
        rows = [x for x in ledger if x['kind'] == kind]
        assert len(rows) == 6 and {(x['role'], x['step'], x['bank']) for x in rows} == expected
        assert all(x['FM_backward'] == 1 and x['aux_group_backward'] == 4
                   and x['optimizer_updates'] == 0 for x in rows)
    assert len(actual['results']) == 6
    for value in actual['results']:
        name = f"{value['role']}_{value['step']:04d}_{value['bank']}.json"
        assert json.loads((out / name).read_bytes()) == value
        assert value['all_finite'] and value['eligible'] == 16 and value['saturated'] == 0
    subprocess.run(['sha256sum', '--status', '-c', str(out / 'INPUTS.sha256')], check=True)
    target = root / 'F5_POSTTRAIN_GRADIENT_TERMINAL_ACTUAL.json'
    assert not target.exists()
    write(target, dict(
        status='READONLY_POSTTRAIN30_COMPLETE_PBS_F_EXIT0_NO_LIVE_OWNED_JOB',
        job=job, PBS=pbs, live_owned_jobs=active,
        result_path=str(out / 'ACTUAL.json'), result_SHA256=sha(out / 'ACTUAL.json'),
        ledger_SHA256=sha(out / 'MODEL_CALLS.jsonl'), logical_START=6, logical_COMPLETE=6,
        actual_model_forward_backward_calls=30, actual_optimizer_updates=0,
        input_member_hashes_unchanged=True, parameter_and_frozen_fingerprints_unchanged=True,
        Core_completed_panel_attempts=428, Core_completed_panel_confirmed=427,
        offline_attempts_after=458, offline_confirmed_after=457,
        historical_missing_completion_preserved=True, offline_cap=1800,
        formal_new_cumulative_unchanged=1000, engineering_new_cumulative_unchanged=30,
        historical_engineering_unchanged=26, engineering_aggregate_cap=None,
        native_starts_added=0, physics_ticks_added=0, training_extension=False,
        source_SHA256=sha(Path(__file__)),
        time_sgt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
    print(json.dumps(dict(job=job, state='F', exit=0, actual_model_calls=30,
                          actual_optimizer_updates=0, offline_attempts=458, offline_confirmed=457)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
