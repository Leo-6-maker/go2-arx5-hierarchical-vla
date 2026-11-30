"""Reconcile preregistered F5 matched100/250 mechanisms; never dispatch effects."""
import argparse,json,math,statistics
from pathlib import Path
from v91_runtime_audit import sha,write


def load(root,role,panel,step):
    current=root/f'F5_{role}_{panel}_STEP{step:04d}_01/ACTUAL.json'
    if current.exists():path=current
    elif role=='CONTROL'and panel=='FIXED'and step==250:path=root/'F4_CONTROL_DIAG_STEP0250_03/ACTUAL.json'
    elif role=='R4'and panel=='FIXED':path=root/'F3_DIAG_RESCORING_V2/ACTUAL.json'
    else:path=root/f'F5_{role}_{panel}_STEP{step:04d}_01/ACTUAL.json'
    value=json.loads(path.read_bytes());rows=value['models']['R4']['rows']if role=='R4'and panel=='FIXED'and'models'in value else value['rows']
    assert len(rows)==24
    return rows,dict(path=str(path),SHA256=sha(path))


def legal(row):
    return row['metrics']['original_envelope']['original_full_H40_pass']and not row['metrics']['jaw']['original_execution_speed_exceeded']


def endpoint_error(row):
    m=row['metrics'];return abs(m['p10_candidate_jaw_change_mm']-m['p10_teacher_jaw_change_mm'])


def nonjaw_legal(row):
    return all(v['peak_value']<=v['threshold']*(1+1e-10)
        for path in row['metrics']['original_envelope']['paths'].values()
        for channel,v in path['channels'].items()if channel!='finger_velocity')


def summarize(rows):
    close=[x for x in rows if x['group']=='CLOSE']
    return dict(joint_legal=sum(map(legal,rows)),nonjaw_legal=sum(map(nonjaw_legal,rows)),
        CLOSE_MAE_mm=statistics.mean(map(endpoint_error,close)),
        by_group={g:dict(n=len([x for x in rows if x['group']==g]),joint_legal=sum(legal(x)for x in rows if x['group']==g))for g in ('APPROACH_DESCEND','CLOSE','LIFT','HOLD')})


def panel_pair(candidate,control,r4):
    for a,b,c in zip(candidate,control,r4,strict=True):
        assert a['id']==b['id']==c['id']
        for key in ('packet_sha256','actual_noise_sha256'):assert a[key]==b[key]==c[key],(a['id'],key)
    ca,co,rr=map(summarize,(candidate,control,r4));new_nonjaw={}
    for label,rows in [('CONTROL',control),('R4',r4)]:
        new_nonjaw[label]=[a['id']for a,b in zip(candidate,rows,strict=True)
            if nonjaw_legal(b)and not nonjaw_legal(a)]
    regressions=[];directions=[];key_errors=[]
    for a,b in zip(candidate,control,strict=True):
        m,n=a['metrics'],b['metrics'];group=a['group'];row=dict(id=a['id'],group=group)
        if group=='APPROACH_DESCEND':
            e=math.dist(m['p10_displacement_world_mm'],m['p10_teacher_displacement_world_mm'])
            e0=math.dist(n['p10_displacement_world_mm'],n['p10_teacher_displacement_world_mm'])
            if e>e0+.1 or(n['p10_teacher_direction_dot_m2']>0 and m['p10_teacher_direction_dot_m2']<0):
                regressions.append(dict(row,endpoint_error_mm=e,Control_error_mm=e0,direction=m['p10_teacher_direction_dot_m2']))
        elif group=='LIFT':
            z=m['p10_displacement_world_mm'][2];z0=n['p10_displacement_world_mm'][2]
            if z<z0-.1 or m['p10_candidate_jaw_change_mm']>n['p10_candidate_jaw_change_mm']+.05:
                regressions.append(dict(row,endpoint_z_mm=z,Control_z_mm=z0,jaw_mm=m['p10_candidate_jaw_change_mm'],Control_jaw_mm=n['p10_candidate_jaw_change_mm']))
        elif group=='CLOSE':
            p=a['consumption_aware_progress'];directions.append(dict(id=a['id'],expected_close=p['teacher_requests_close'],actual_close=p['predicted_requests_close'],
                previous_mm=p['previous_actual_consumed_command_mm'],predicted_delta_mm=p['predicted_consumed_command_progress_mm'],
                teacher_delta_mm=p['teacher_consumed_command_progress_mm'],endpoint_error_mm=endpoint_error(a),Control_endpoint_error_mm=endpoint_error(b)))
            if a['id']in ('DIAG06','DIAG11'):key_errors.append(dict(id=a['id'],correct_close=p['predicted_requests_close'],improved=endpoint_error(a)<endpoint_error(b),error_mm=endpoint_error(a),Control_mm=endpoint_error(b)))
    return dict(candidate=ca,Control=co,R4=rr,CLOSE_relative_error=ca['CLOSE_MAE_mm']/co['CLOSE_MAE_mm'],
        actual_noise_and_packet_all24_match=True,new_nonjaw_illegal=new_nonjaw,approach_lift_regressions=regressions,
        CLOSE_directions=directions,key_errors=key_errors,
        all_expected_CLOSE_directions=all(x['actual_close']for x in directions if x['expected_close']),
        no_approach_lift_regression=not regressions,no_new_nonjaw_illegal=not any(new_nonjaw.values()),HOLD6=ca['by_group']['HOLD']['joint_legal']==6)


def run(root,step):
    assert step in(100,250);output=root/f'F5_MATCHED_STEP{step:04d}_DECISION_ACTUAL.json';assert not output.exists()
    panels={};sources={}
    for panel in ('FIXED','EXTRA'):
        rows=[]
        for role in ('F5','CONTROL','R4'):
            rr,source=load(root,role,panel,step if role!='R4'else 250);rows.append(rr);sources[f'{role}_{panel}']=source
        panels[panel]=panel_pair(*rows)
    locked=json.loads((root/'F5_PROGRESS_NONINFERIORITY_REGISTRY_ACTUAL.json').read_bytes());fixed=panels['FIXED'];extra=panels['EXTRA']
    gates=dict(matched_CLOSE_MAE_reduction25percent=fixed['CLOSE_relative_error']<=.75,
        native_promotion_original_Control250_absolute_MAE=fixed['candidate']['CLOSE_MAE_mm']<=locked['F5_CLOSE_MAE_max_mm'],
        all_expected_CLOSE_directions=fixed['all_expected_CLOSE_directions']and extra['all_expected_CLOSE_directions'],
        DIAG06_and11_both_improve=len(fixed['key_errors'])==2 and all(x['improved']and x['correct_close']for x in fixed['key_errors']),
        no_new_nonjaw_illegal=fixed['no_new_nonjaw_illegal']and extra['no_new_nonjaw_illegal'],
        approach_lift_noninferiority=fixed['no_approach_lift_regression']and extra['no_approach_lift_regression'],
        HOLD6_fixed_and_extra=fixed['HOLD6']and extra['HOLD6'],extra_CLOSE_MAE_improves=extra['CLOSE_relative_error']<1.)
    write(output,dict(status='F5_PRELOCKED_MECHANISM_GATES_PASS_NATIVE_QUALIFICATION_STILL_REQUIRED'if all(gates.values())else'F5_PRELOCKED_MECHANISM_GATES_NEGATIVE_NO_AUTOMATIC_CONTINUATION',
        step=step,sources=sources,panels=panels,necessary_tests=gates,all_necessary_pass=all(gates.values()),
        one_training_seed_and_TRAIN_mechanism_not_independent_test=True,
        original_G40_raw_counts_not_replaced_by_governor=True,lambda_not_retuned=True,
        native_admitted=False,automatic_training_extension=False,new_model_calls=0,optimizer_updates=0,physics_ticks=0,source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(step=step,necessary_tests=gates,CLOSE_FIXED=panels['FIXED']['candidate']['CLOSE_MAE_mm'],CLOSE_EXTRA=panels['EXTRA']['candidate']['CLOSE_MAE_mm'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('step',type=int,choices=(100,250));run(**vars(p.parse_args()))
