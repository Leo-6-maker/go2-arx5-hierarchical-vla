"""Score existing P10 LIFT/HOLD jaw intent; no generation or physical execution."""
import argparse, json, statistics
from pathlib import Path
from v91_runtime_audit import sha, write


def run(root):
    target = root / 'F5_JAW_INTENT_RETENTION_CPU_ACTUAL.json'
    assert not target.exists()
    results = {}
    for panel in ['FIXED', 'EXTRA']:
        results[panel] = {}
        for role in ['CONTROL', 'F5', 'R4']:
            path = root / f'F5_{role}_{panel}_STEP0250_01/ACTUAL.json'
            records = json.loads(path.read_bytes())['rows']
            assert len(records) == 24
            results[panel][role] = dict(source_SHA256=sha(path), groups={})
            for group in ['LIFT', 'HOLD']:
                values = []
                for row in records:
                    if row['group'] != group:
                        continue
                    m = row['metrics']
                    difference = m['p10_candidate_jaw_change_mm'] - m['p10_teacher_jaw_change_mm']
                    values.append(dict(id=row['id'], signed_endpoint_error_mm=difference,
                                       absolute_endpoint_error_mm=abs(difference),
                                       predicted_delta_mm=m['p10_candidate_jaw_change_mm'],
                                       teacher_delta_mm=m['p10_teacher_jaw_change_mm']))
                assert len(values) == 6
                results[panel][role]['groups'][group] = dict(
                    rows=values, endpoint_MAE_mm=statistics.mean(x['absolute_endpoint_error_mm'] for x in values),
                    signed_endpoint_error_mean_mm=statistics.mean(x['signed_endpoint_error_mm'] for x in values))
    write(target, dict(status='EXISTING48_ROWS_LIFT_HOLD_JAW_INTENT_RETENTION_CPU_DIAGNOSTIC_COMPLETE',
                       results=results,
                       positive_error_means_wider_than_teacher_not_proof_of_actual_release=True,
                       command_delta_relative_same_observation_anchor_not_new_robot_motion=True,
                       posthoc_mechanism_not_preregistered_success=True,
                       reference_legal_not_HOLD_task_success=True,
                       new_model_calls=0, optimizer_updates=0, physics_ticks=0,
                       native_admitted=False, source_SHA256=sha(Path(__file__))))
    print(json.dumps({p: {r: {g: v['endpoint_MAE_mm'] for g, v in d['groups'].items()}
                         for r, d in x.items()} for p, x in results.items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
