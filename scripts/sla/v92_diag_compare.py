"""Compare sealed fixed24 diagnostics without generating new model outputs."""
import argparse, collections, hashlib, json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(row):
    return row['metrics']['original_envelope']['original_full_H40_pass']


def gripper(row):
    return not row['metrics']['jaw']['original_execution_speed_exceeded']


def legal(row):
    return geometry(row) and gripper(row)


def run(root):
    corrected = root / 'F3_DIAG_RESCORING_V2_ACTUAL.json'
    correction = json.loads(corrected.read_text(encoding='utf-8'))
    models = {k: v['rows'] for k, v in correction['models'].items()}
    source = root / 'F3_DIAG_STEP0250_ACTUAL.json'
    candidate = json.loads(source.read_text(encoding='utf-8'))
    models['SLA250'] = candidate['rows']
    assert candidate['actual_new_model_calls'] == 24
    assert all(v['all_original_gate_values_and_decisions_exact']
               for v in correction['models'].values())
    reference = models['R4']
    for rows in models.values():
        assert len(rows) == 24
        for a, b in zip(rows, reference, strict=True):
            assert all(a[k] == b[k] for k in
                       ('id', 'packet_sha256', 'actual_noise_sha256', 'group'))
            assert a['metrics']['jaw_delta_definition'] == (
                'WORKING_COMMAND_WIDTH_MINUS_REAL_MECHANICAL_MEASURED_WIDTH')
    counts, failures = {}, {}
    groups = list(dict.fromkeys(x['group'] for x in reference))
    for name, rows in models.items():
        counts[name] = {}
        for group in ['ALL', *groups]:
            rr = rows if group == 'ALL' else [x for x in rows if x['group'] == group]
            counts[name][group] = dict(n=len(rr), geometry=sum(map(geometry, rr)),
                                      G7=sum(map(gripper, rr)), both=sum(map(legal, rr)))
        failures[name] = [dict(id=x['id'], group=x['group'],
                              geometry_pass=geometry(x), G7_pass=gripper(x),
                              first_geometry_exceedance=x['metrics']['original_envelope']['first_temporal_exceedance'],
                              gripper=x['metrics']['jaw'],
                              candidate_P10_jaw_change_mm=x['metrics']['p10_candidate_jaw_change_mm'],
                              teacher_P10_jaw_change_mm=x['metrics']['p10_teacher_jaw_change_mm'])
                          for x in rows if not legal(x)]
    new_illegal = {name: [x['id'] for x, r in zip(rows, reference, strict=True)
                          if legal(r) and not legal(x)]
                   for name, rows in models.items() if name != 'R4'}
    result = dict(status='SEALED_FIXED24_MATCHED_100_250_R4_COMPARISON_NO_NEW_COMPUTE',
                  source_SHA256={source.name: digest(source), corrected.name: digest(corrected)},
                  same_all24_actor_packets_and_actual_noise=True,
                  original_gates_and_thresholds_unchanged=True,
                  corrected_physical_jaw_delta_units=True, counts=counts,
                  new_illegal_where_R4_legal=new_illegal, failures=failures,
                  SLA250_native_admitted=False,
                  reason='SLA250_HAS_TWO_NEW_ILLEGAL_CLOSE_WINDOWS_WHERE_MATCHED_R4_IS_LEGAL',
                  no_blind_formal500=True, new_model_calls=0,
                  new_optimizer_updates=0, new_physics_ticks=0,
                  fixed_offline_actual_cumulative=candidate['fixed_offline_cumulative'],
                  task_success_not_measured_by_offline_legality=True,
                  source_code_SHA256=digest(Path(__file__)))
    target = root / 'F3_FIXED24_100_250_R4_COMPARISON.json'
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(dict(counts=counts, new_illegal=new_illegal,
                          actual_fixed_offline=result['fixed_offline_actual_cumulative'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
