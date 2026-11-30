"""Reconcile six actual engineering applies and existing PBS/cold receipts."""
import argparse, datetime, json, subprocess
from pathlib import Path
from hopper_pbs import PBS, native
from v91_runtime_audit import sha, write


def run(root):
    out = root / 'F5-BALANCE-ENGINEERING-01'
    pbs = native(json.loads((out / 'JOB.json').read_bytes())['job'])
    assert pbs['job_state'] == 'F' and pbs['Exit_status'] == 0
    assert pbs['Job_Owner'].split('@')[0] == 'e1192548' and pbs['project'] == 'CFP04-CF-007'
    active = subprocess.check_output([str(PBS / 'qselect'), '-q', '@hopper-m-02', '-u', 'e1192548'], text=True).split()
    assert not active
    q = json.loads((out / 'QUALIFICATION.json').read_bytes())
    assert q['actual_engineering_updates'] == 6 and all(q['cold_checks'].values())
    assert q['formal_updates'] == q['offline_diagnostic_calls_added'] == 0
    rows = [json.loads(x) for x in (out / 'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
    complete = [x for x in rows if x['kind'] == 'COMPLETE']
    assert len(complete) == sum(x['kind'] == 'START' for x in rows) == 6
    assert [x['label'] for x in complete] == ['CONSECUTIVE_ENGINEERING'] * 4 + ['REFERENCE_NEXT', 'COLD_NEXT']
    assert [x['logical_step'] for x in complete] == [0, 1, 2, 3, 4, 4]
    assert all(x['all_finite'] and x['eligible'] == 16 and x['weighted_aux_FM_ratio'] <= .25 + 5e-6 for x in complete)
    assert all(x['FM_backward'] == 1 and x['aux_group_backward'] == 4 and x['optimizer_updates'] == 1 for x in complete)
    subprocess.run(['sha256sum', '--status', '-c', str(out / 'INPUTS.sha256')], check=True)
    saved = json.loads((out / 'STEP0004/COMPLETE.json').read_bytes())
    assert saved['step'] == saved['next_bank_step'] == 4 and saved['optimizer_complete'] and saved['EMA_complete']
    for member in saved['members']: assert (out / 'STEP0004' / member['file']).stat().st_size == member['bytes']
    write(root / 'F5_BALANCE_ENGINEERING_TERMINAL_ACTUAL.json', dict(
        status='F5_BALANCE6_ACTUAL_ENGINEERING_COLD_PASS_PBS_F_EXIT0_NOT_SCIENTIFIC_QUALIFICATION',
        job=pbs['Job_Name'], PBS_job=json.loads((out / 'JOB.json').read_bytes())['job'], PBS=pbs,
        live_owned_jobs=active, qualification_SHA256=sha(out / 'QUALIFICATION.json'),
        optimizer_ledger_SHA256=sha(out / 'OPTIMIZER_INVOCATIONS.jsonl'),
        actual_engineering_updates=6, actual_engineering_new_cumulative=36,
        historical_engineering_separate=26, engineering_aggregate_cap=None,
        actual_engineering_forward_backward_model_calls=30, engineering_FM_visits=384, engineering_aux_trajectory_visits=96,
        actual_formal_updates_added=0, formal_new_cumulative_unchanged=1000,
        offline_attempts_unchanged=458, offline_confirmed_unchanged=457,
        all_input_member_hashes_unchanged=True, all_cold_checks=q['cold_checks'], actual_updates=complete,
        actual_maximum_weighted_gradient_ratio=max(x['weighted_aux_FM_ratio'] for x in complete),
        checkpoint_SHA256=sha(out / 'STEP0004/COMPLETE.json'),
        checkpoint_file_bytes=sum(x['bytes'] for x in saved['members']),
        compiled_memory_bound_not_measured_peak=json.loads((out / 'COMPILE.json').read_bytes()),
        actual_per_step_GPU_highwater_not_recorded=True,
        current_storage_available_bytes=int(subprocess.check_output(['df', '-B1', '--output=avail', str(root)], text=True).splitlines()[-1]),
        no_automatic_formal_or_native=True, engineering_checkpoint_never_formal_or_native_parent=True,
        no_task_retention_or_usable_policy_claim=True, physics_ticks=0,
        source_SHA256=sha(Path(__file__)),
        time_sgt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
    print(json.dumps(dict(job=json.loads((out / 'JOB.json').read_bytes())['job'], state='F', exit=0,
                          engineering_new=36, formal_new=1000, offline_attempts=458)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(**vars(p.parse_args()))
