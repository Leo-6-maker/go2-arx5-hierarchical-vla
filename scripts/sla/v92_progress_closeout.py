"""Verify and summarize existing paired/gradient receipts without new execution."""
import argparse, json
from pathlib import Path
from v91_runtime_audit import sha, write
from v92_progress_compare import summarize


def run(reports):
    sources = {}

    def read(name):
        path = reports / name
        sources[name] = sha(path)
        return json.loads(path.read_bytes())

    terminal = read('F5_ALL_MATCHED_PANELS_TERMINAL_ACTUAL.json')
    assert terminal['actual_model_calls_started'] == terminal['actual_model_calls_completed'] == 240
    tables = []
    for step in [100, 250]:
        decision = read(f'F5_MATCHED_STEP{step:04d}_DECISION_ACTUAL.json')
        assert not decision['all_necessary_pass'] and not decision['automatic_training_extension']
        for panel in ['FIXED', 'EXTRA']:
            row = dict(panel=panel, step=step)
            for role in ['CONTROL', 'F5', 'R4']:
                if role == 'R4' and step == 100:
                    continue
                if panel == 'FIXED' and role != 'R4':
                    name = (f'F5_CURRENT_CONTROL{step}_FIXED24_ACTUAL.json' if role == 'CONTROL'
                            else f'F5_CURRENT_STEP{step:04d}_FIXED24_ACTUAL.json')
                else:
                    name = f'F5_CURRENT_{role}_{panel}_STEP{step:04d}_ACTUAL.json'
                d = read(name)
                record = next(x for x in terminal['records'] if x['condition']['role'] == role
                              and x['condition']['panel'] == panel and x['condition']['step'] == step)
                assert sources[name] == record['ACTUAL_SHA256'] and record['raw_outputs_SHA_verified'] == 24
                expected_key = {'F5': 'candidate', 'CONTROL': 'Control', 'R4': 'R4'}[role]
                assert summarize(d['rows']) == decision['panels'][panel][expected_key]
                row[role] = summarize(d['rows'])
            row['CLOSE_reduction_fraction'] = 1. - row['F5']['CLOSE_MAE_mm'] / row['CONTROL']['CLOSE_MAE_mm']
            tables.append(row)
    gradient = read('F5_POSTTRAIN_GRADIENT_ACTUAL.json')
    final = read('F5_POSTTRAIN_GRADIENT_TERMINAL_ACTUAL.json')
    assert final['result_SHA256'] == sources['F5_POSTTRAIN_GRADIENT_ACTUAL.json']
    assert gradient['actual_optimizer_updates'] == 0 and gradient['new_forward_backward_model_calls'] == 30
    assert final['offline_attempts_after'] == 458 and final['offline_confirmed_after'] == 457
    assert final['PBS']['job_state'] == 'F' and final['PBS']['Exit_status'] == 0
    assert not final['live_owned_jobs']
    assert gradient['raw_parameters_and_frozen_fingerprints_unchanged']
    read('F5_JAW_INTENT_RETENTION_CPU_ACTUAL.json')
    read('F5_GRADIENT_BALANCE_CPU_ACTUAL.json')
    read('F5_CHANNEL_COUNTERFACTUAL_CPU_ACTUAL.json')
    read('F5_SHARED_GPU_RELEASE_ACTUAL.json')
    target = reports / 'F5_FIXED24_AND_EXTRA_MATCHED_ACTUAL.json'
    assert not target.exists()
    write(target, dict(status='F5_COMPLETE250_AND_CURRENT_MATCHED240_CLOSURE_POSITIVE_RETENTION_NEGATIVE',
                       plan='89e03b01fc761acbb27999cf3aa83a591a1c7909', source_receipt_SHA256=sources,
                       results=tables,
                       actual_offline_attempts_cumulative=458, actual_offline_completed_cumulative=457,
                       earlier_incomplete_attempt_retained=True, Core_matched_calls=240,
                       readonly_Hopper_forward_backward_calls=30,
                       actual_formal_new_cumulative=1000, independent_formal_courses_of250=4,
                       F5_formal_updates=250, F5_remaining250_conditional_control_not_automatic_extension=True,
                       engineering_new_cumulative=30, historical_engineering_separate=26,
                       engineering_aggregate_cap=None,
                       F5_250_aux_FM_ratios=[x['weighted_ratio_lambda1'] for x in gradient['results'] if x['role'] == 'F5' and x['step'] == 250],
                       F5_250_cosines=[x['cosine'] for x in gradient['results'] if x['role'] == 'F5' and x['step'] == 250],
                       matched_one_training_seed_TRAIN_mechanism_not_independent_test=True,
                       usable_mobile_grasp_policy_achieved=False, native_admitted=False,
                       no_automatic_training_extension=True, new_native_or_TRAIN_or_recovery=0,
                       new_calls_from_closeout=0, updates_from_closeout=0, physics_ticks_from_closeout=0,
                       source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(results=tables, offline_attempts=458, offline_confirmed=457,
                          native_admitted=False)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path)
    run(**vars(parser.parse_args()))
