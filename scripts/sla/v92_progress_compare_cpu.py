"""Check new paired decision logic on sealed old results, no model generation."""
import argparse,copy,json,math
from pathlib import Path
from v91_runtime_audit import sha,write


def run(root):
    from v92_progress_compare import load,panel_pair,nonjaw_legal
    from v92_progress_eval import progress_metrics
    control,source=load(root,'CONTROL','FIXED',250);r4,_=load(root,'R4','FIXED',250)
    actors=json.loads((root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json').read_bytes())['packets']
    contexts=json.loads((root/'F3_DIAG24_PACKETS/SCORING_CONTEXT.private.json').read_bytes())['rows']
    import numpy as np
    candidate=copy.deepcopy(control)
    for row,actor,context in zip(candidate,actors,contexts,strict=True):
        assert row['id']==actor['id']==context['id']
        path=Path(source['path']).parent/(row['id']+'.npz');assert sha(path)==row['output_sha256']
        with np.load(path,allow_pickle=False)as f:action=f['physical_H40']
        row['consumption_aware_progress']=progress_metrics(action,context,actor['previous_reference'])
        error=abs(row['metrics']['p10_candidate_jaw_change_mm']-row['metrics']['p10_teacher_jaw_change_mm'])
        assert abs(error-row['consumption_aware_progress']['endpoint_absolute_error_mm'])<1e-10
    result=panel_pair(candidate,control,r4)
    assert result['CLOSE_relative_error']==1. and result['no_approach_lift_regression']and result['HOLD6']
    assert result['new_nonjaw_illegal']['CONTROL']==[]
    assert all(x['expected_close']for x in result['CLOSE_directions'])and len(result['CLOSE_directions'])==6
    wrong=copy.deepcopy(control);wrong[0]['actual_noise_sha256']='INVALID'
    try:panel_pair(candidate,wrong,r4)
    except AssertionError:pass
    else:raise AssertionError('MISMATCHED_NOISE_WAS_ACCEPTED')
    changed=copy.deepcopy(candidate);x=next(x for x in changed if x['group']=='LIFT')
    x['metrics']['p10_displacement_world_mm'][2]-=.100001
    test=panel_pair(changed,control,r4);assert not test['no_approach_lift_regression']
    example=copy.deepcopy(next(x for x in control if nonjaw_legal(x)))
    for path in example['metrics']['original_envelope']['paths'].values():
        if 'finger_velocity'in path['channels']:
            v=path['channels']['finger_velocity'];v['peak_value']=2*v['threshold']
    example['metrics']['original_envelope']['original_full_H40_pass']=False
    assert nonjaw_legal(example),'Jaw-only rejection must not be counted as nonjaw failure'
    write(root/'F5_DECISION_LOGIC_CPU_R2_ACTUAL.json',dict(status='F5_CURRENT24_PAIRED_SCORE_AND_TRUE_NONJAW_CHANNEL_SEPARATION_CPU_PASS',
        Control_CLOSE_MAE_mm=result['Control']['CLOSE_MAE_mm'],identity_relative_MAE=1.,
        identity_does_not_satisfy25percent_gain=True,no_false_identity_approach_lift_regressions=True,
        command_anchor_cancels_endpoint_error_all24=True,all6_teacher_command_directions_close=True,
        mismatched_actual_noise_rejected=True,injected_0_100001mm_lift_regression_detected=True,
        injected_jaw_only_failure_does_not_change_nonjaw_pass=True,
        current_Control_nonjaw_legal=result['Control']['nonjaw_legal'],
        original_old_records_unchanged=True,candidate_source_SHA256=sha(Path(__import__('v92_progress_compare').__file__)),
        source_SHA256=sha(Path(__file__)),new_model_calls=0,optimizer_updates=0,physics_ticks=0))
    print('F5_REAL_OLD24_PAIRED_SCORE_CPU_CHECKS_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
