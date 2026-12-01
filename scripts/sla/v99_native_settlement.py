"""Settle the single completed T1 card from sealed evidence; no runtime effects."""
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def run(root):
    stage = root / 'V99/NATIVE_ENTRY_03'
    card = stage / 'V99_D9_F1_T1_QUAL_01'
    native = card / 'native-01'
    out = root / 'V99/T1_NATIVE_SETTLEMENT_01'
    assert not out.exists(), 'Settlement is immutable; do not overwrite it'

    def read(path):
        return json.loads(path.read_text())

    def ref(path):
        return dict(path=str(path.relative_to(root)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    closed = read(stage / 'STAGE_CLOSE_ACTUAL.json')
    result = read(card / 'RESULT.private.json')
    data = read(native / 'V97_D9_DATA_ACTUAL.private.json')
    roles = read(native / 'V97_ROLE_PROGRESS.private.json')
    spec = read(card / 'EXECUTION_SPEC.json')
    assert closed['started_cards'] == [card.name]
    assert closed['unknown_native_results'] == 0
    assert result['completed'] and result['shutdown_clean']
    assert not result['technical_failure'] and not result['unsafe']
    assert not result['physics_stops']
    assert all(p['exit_code'] == 0 for p in result['owned_process_exits'])
    assert closed['reason'] == 'GENUINE_STUDENT_CORRECTION_SUPPORT_INSUFFICIENT'
    assert closed['worker_exit'] == 0
    # The supervisor deliberately records data-gate failure as its domain exit 1.
    assert read(stage / 'WORKER_EXIT.private.json') == dict(
        exit_code=1, stage_reason=closed['reason'])
    leases = []
    for p in sorted(stage.rglob('LEASE.json')):
        lease = read(p)
        assert lease['status'] == 'CLOSED'
        leases.append(dict(receipt=ref(p), status=lease['status'],
                           worker_exit_code=lease.get('worker_exit_code')))
    assert len(leases) == 3
    service = subprocess.run(['systemctl', '--user', 'show', 'wm02-V99-T1-QUAL-02.service',
                              '-p', 'MainPID', '-p', 'ActiveState', '-p', 'SubState',
                              '-p', 'ExecMainStatus', '-p', 'ControlGroup'],
                             capture_output=True, text=True, check=True).stdout
    assert all(s in service for s in ['MainPID=0\n', 'ActiveState=inactive\n',
                                     'SubState=dead\n', 'ExecMainStatus=0\n', 'ControlGroup=\n'])
    pids = [3019868, 3019895] + [p['pid'] for p in result['owned_process_exits']]
    assert not any(Path('/proc', str(pid)).exists() for pid in pids)
    calls = [json.loads(line) for line in (stage / 'COMPONENT_CALLS.jsonl').read_text().splitlines()]
    started = [(v['component'], v['request'])
               for v in calls if v['kind'] == 'START']
    complete = [(v['component'], v['request'])
                for v in calls if v['kind'] == 'COMPLETE']
    assert collections.Counter(started) == collections.Counter(complete)
    assert len(started) == len(set(started)) == 12
    assert closed['component_counts'] == dict(START=12, COMPLETE=12)
    query_rows = []
    total_atoms = 0
    for role in roles:
        p = native / 'g7-queries' / f"{role['query']:04d}" / 'QUERY_ACTUAL.private.json'
        q = read(p)
        assert q['full_H40_compiled'] and q['full_P10'] and q['confirmed_atoms'] == 10
        assert not q['mock_consumption'] and q['unconfirmed_native_ticks'] == q['partial_native_ticks'] == 0
        assert len(q['confirmed_intervals']) == 10 and len(q['install_ACKs']) == 2
        assert all(a['native_end_step'] - a['native_start_step'] == 25 for a in q['confirmed_intervals'])
        total_atoms += q['confirmed_atoms']
        row = {k: role[k] for k in ['query', 'native_step', 'role', 'prestate_origin',
                                    'Teacher_stage', 'wrist_Oracle_gap_m',
                                    'genuine_student_visited_correction', 'teacher_continuation']}
        row.update(full_P10=True, confirmed_atoms=10, install_ACKs=2, receipt=ref(p))
        if role['student_rejected']:
            row['student_rejected'] = {k: v for k, v in role['student_rejected'].items() if k != 'action'}
            row['rejected_action_SHA256'] = role['student_rejected']['action']['sha256']
        query_rows.append(row)
    assert len(query_rows) == 74 and total_atoms == 740
    assert data['all_genuine'] == data['selected_genuine'] == 3
    assert data['selected_continuation'] == 7 and len(data['selected']) == 10
    assert [r['role'] for r in roles[:6]] == ['STUDENT', 'TEACHER'] * 3
    assert [r['query'] for r in roles if r['genuine_student_visited_correction']] == [1, 3, 5]
    assert all(r['Teacher_stage'] == 'PREGRASP' for r in roles if r['genuine_student_visited_correction'])
    assert not data['genuine_min8_and_selected_min10_pass']
    assert not roles[6]['student_rejected']['installed']
    assert roles[6]['student_rejected']['confirmed_atoms'] == 0
    syncs = []
    for p in sorted(native.glob('g7-queries/*/V97_EXTERNAL_CONSUMPTION_SYNC.private.json')):
        sync = read(p)
        assert sync['method'] == 'T1' and sync['phase_and_jaw_clock_preserved']
        syncs.append(dict(query=int(p.parent.name), receipt=ref(p), state_estimate=sync))
    assert [v['query'] for v in syncs] == [3, 5]
    trace = result['trace_audit']
    assert trace['status'] == 'RECORDED_TRACE_CHECKS_PASS' and not trace['errors'] and not trace['missing']
    assert trace['writer']['dropped'] == 0 and trace['native_step_records'] == 24203
    score = result['detail']['score']
    old = read(root / 'V98/D9_SUCCESSOR_SETTLEMENT_01/PUBLIC_ACTUAL.json')
    gpu = closed['model_process_seconds'] + closed['noise_GPU_seconds']
    assert gpu <= 1800 and closed['noise_reused_charge_only_once']
    used = dict(starts=11, native_ticks=203171 + 24203, combos=584 + 4,
                components=1362 + 12,
                experience_GPU_seconds=old['V97_experience_GPU_seconds_including_natural'] + gpu)
    refs = {p.name: ref(p) for p in [stage/'STAGE_CLOSE_ACTUAL.json', stage/'COMPONENT_CALLS.jsonl',
            stage/'WORKER_EXIT.private.json', card/'RESULT.private.json', card/'EXECUTION_SPEC.json',
            native/'V97_D9_DATA_ACTUAL.private.json', native/'V97_ROLE_PROGRESS.private.json',
            native/'MULTITASK_SCORE_PROGRESS.private.json', root/'V99/USER_START_ALLOCATION_ACTUAL.json']}
    pub = dict(schema='V99_T1_SINGLE_NATIVE_SETTLEMENT_ACTUAL', card=card.name,
        recorded_epoch=time.time(), execution_code_SHA='1c30e8a4f2e5702e0bafa459ba9c04b5d806e83d',
        approved_proposal_SHA='0c9dcca668320a3dfdbc4655c1cbb61d5e934ca5',
        native_scope=dict(starts=1, native_ticks=24203, cap_ticks=35703, model_combos=4,
                          component_START=12, component_COMPLETE=12, optimizer_updates=0),
        model_components=dict(collections.Counter(v['component'] for v in calls if v['kind']=='START')),
        interpretation=dict(real_T1_return_handoffs_pass=2, first_Teacher_initialization_unchanged=True,
            real_role_prefix=['S','T','S','T','S','T'], full_P10_ACK_integrity=True,
            auxiliary_task_success=score['task_success'], autonomous_success=False,
            data_qualification_pass=False, failure=closed['reason'],
            F2_started=False, F9_training_started=False, automatic_replacement=False,
            all_lower_control_and_protection_frozen=True),
        task_score=score, tracking_reference_errors=result['metrics'],
        recovery_coverage=dict(genuine=3, required_minimum=8, selected_total=10, selected_continuation=7,
            all_Teacher_continuation=68, Student_consumed_P10=3, Student_proposed=4,
            genuine_queries=[1,3,5], genuine_all_PREGRASP=True,
            genuine_wrist_Oracle_gap_m=[roles[i]['wrist_Oracle_gap_m'] for i in [1,3,5]],
            near_contact_genuine_support=0, privileged_gap_not_Actor_input=True,
            Teacher_continuation_not_reclassified_as_genuine=True, no_F9_dataset_admission=True),
        actual_queries=query_rows, T1_return_syncs=syncs,
        reference_velocity_semantics='ACK-joined consumed receiver knots, not achieved TCP velocity or controller-selected MPC policy',
        controller_selected_policy_ID='UNKNOWN_NOT_EXPORTED',
        trace=dict(status=trace['status'], records=trace['records'], native_steps=trace['native_step_records'],
                   dropped=trace['writer']['dropped'], full_payloads_not_retained=trace['full_payloads_not_retained'],
                   applied_mixed_versions=trace['applied_mixed_versions'],
                   unmatched_apply_versions=trace['unmatched_apply_versions'],
                   STOP_observed=False, STOP_check='NOT_TESTED_NO_FAULT_INJECTION_THIS_CARD'),
        close=dict(service='wm02-V99-T1-QUAL-02.service', service_state='inactive/dead', MainPID=0,
                   ExecMainStatus=0, empty_cgroup=True, all_recorded_processes_absent=True,
                   original_native_process_exits=[dict(name=p['name'], exit_code=p['exit_code'])
                                                  for p in result['owned_process_exits']],
                   leases=leases, model_worker_exit=0, domain_stage_exit=1,
                   domain_stage_exit_reason=closed['reason'], technical_failure=False, safety_STOP=False),
        resources=dict(new_role_GPU_seconds=gpu, model_resident_seconds=closed['model_process_seconds'],
            noise_GPU_seconds_charged_once=closed['noise_GPU_seconds'], D9_GPU_seconds=old['D9_cumulative_GPU_seconds']+gpu,
            D9_GPU_cap_seconds=6000, cumulative_experience=used,
            cumulative_caps=dict(starts=25,native_ticks=892575,combos=2920,components=8820,experience_GPU_seconds=16000),
            original_V97_role_counters_not_rewritten=True, formal_updates_unchanged=2500,
            formal_base_cap_unchanged=7500, fixed_offline_START_unchanged=2364,
            fixed_offline_COMPLETE_unchanged=2362, fixed_offline_cap_unchanged=6600,
            reserved_critic_DATA06_10_unchanged=True, G00_quarantine3_unchanged=True,
            F2_correction_heldout_unchanged=True, no_Hopper_submission=True),
        receipt_refs=refs)
    # Only hashes/identifiers and scalar scientific summaries leave the site.
    out.mkdir(mode=0o700)
    private = dict(close=closed, result=result, data=data, roles=roles)
    for name, value in [('RAW_ACTUAL.private.json', private), ('PUBLIC_ACTUAL.json', pub)]:
        (out/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(public=ref(out/'PUBLIC_ACTUAL.json'), scope=pub['native_scope'],
                          interpretation=pub['interpretation'], resources=pub['resources']),ensure_ascii=False))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
