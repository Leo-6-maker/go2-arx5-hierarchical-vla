"""Close the preregistered F4 fixed24 pair using sealed outputs only."""
import argparse,json
from pathlib import Path
from v91_runtime_audit import sha,write


def legal(row):
    return (row['metrics']['original_envelope']['original_full_H40_pass']
            and not row['metrics']['jaw']['original_execution_speed_exceeded'])


def run(root):
    output=root/'F4_FIXED24_MATCHED_DECISION_ACTUAL.json'
    assert not output.exists()
    sources={name:root/f'F4_{name}_DIAG_STEP0250_03/ACTUAL.json'
             for name in ('CONTROL','TREATMENT')}
    sources['R4']=root/'F3_DIAG_RESCORING_V2/ACTUAL.json'
    sources['SLA250']=root/'F3_DIAG_STEP0250_01/ACTUAL.json'
    loaded={name:json.loads(path.read_bytes())for name,path in sources.items()}
    rows={name:(value['models']['R4']['rows']if name=='R4'else value['rows'])
          for name,value in loaded.items()}
    for name,rr in rows.items():
        assert len(rr)==24
        for a,b in zip(rr,rows['R4'],strict=True):
            assert all(a[key]==b[key]for key in ('id','group','packet_sha256','actual_noise_sha256'))
            assert a['metrics']['jaw_delta_definition']=='WORKING_COMMAND_WIDTH_MINUS_REAL_MECHANICAL_MEASURED_WIDTH'
    for name in ('CONTROL','TREATMENT'):
        folder=sources[name].parent
        ledger=[json.loads(x)for x in(folder/'MODEL_CALLS.jsonl').read_text().splitlines()]
        assert [x['id']for x in ledger if x['kind']=='START']==[x['id']for x in rows[name]]
        assert [x['id']for x in ledger if x['kind']=='COMPLETE']==[x['id']for x in rows[name]]
        for row in rows[name]:assert sha(folder/(row['id']+'.npz'))==row['output_sha256']
    counts={};failures={};intent={}
    for name,rr in rows.items():
        counts[name]={}
        for group in ('ALL','APPROACH_DESCEND','CLOSE','LIFT','HOLD'):
            subset=rr if group=='ALL'else[x for x in rr if x['group']==group]
            counts[name][group]=dict(n=len(subset),joint_legal=sum(map(legal,subset)),
                geometry=sum(x['metrics']['original_envelope']['original_full_H40_pass']for x in subset),
                G7=sum(not x['metrics']['jaw']['original_execution_speed_exceeded']for x in subset))
        failures[name]=[dict(id=x['id'],group=x['group'],
            first_geometry_exceedance=x['metrics']['original_envelope']['first_temporal_exceedance'],
            jaw=x['metrics']['jaw'])for x in rr if not legal(x)]
        intent[name]=[dict(id=x['id'],group=x['group'],
            candidate_p10_jaw_change_mm=x['metrics']['p10_candidate_jaw_change_mm'],
            teacher_p10_jaw_change_mm=x['metrics']['p10_teacher_jaw_change_mm'],
            candidate_p10_displacement_world_mm=x['metrics']['p10_displacement_world_mm'],
            teacher_p10_displacement_world_mm=x['metrics']['p10_teacher_displacement_world_mm'],
            teacher_direction_dot_m2=x['metrics']['p10_teacher_direction_dot_m2'])for x in rr]
    new_illegal={name:[a['id']for a,b in zip(rows['TREATMENT'],rows[name],strict=True)
                      if legal(b)and not legal(a)]for name in ('CONTROL','R4')}
    all_gain=counts['TREATMENT']['ALL']['joint_legal']-counts['CONTROL']['ALL']['joint_legal']
    close_gain=counts['TREATMENT']['CLOSE']['joint_legal']-counts['CONTROL']['CLOSE']['joint_legal']
    tests=dict(joint_legal_gain_at_least2=all_gain>=2,CLOSE_gain_at_least1=close_gain>=1,
        no_new_illegal_where_Control_legal=not new_illegal['CONTROL'],
        no_new_illegal_where_R4_legal=not new_illegal['R4'],
        both_HOLD_joint_legal6=all(counts[name]['HOLD']['joint_legal']==6 for name in ('CONTROL','TREATMENT')))
    # Known preregistered necessary failures suffice; do not invent an intent
    # threshold after viewing outputs or promote a candidate from offline data.
    necessary=all(tests.values())
    write(output,dict(status='F4_MATCHED250_ORIGINAL40_CLOSED_NO_EXTENSION'if not necessary else'F4_NECESSARY_GATES_PASS_FURTHER_ADMISSION_REQUIRED',
        source_SHA256={name:sha(path)for name,path in sources.items()},
        same24_packets_and_actual_noise=True,original_speed_m_s=.04,
        original_gates_and_raw_outputs_unchanged=True,counts=counts,
        Treatment_minus_Control_joint_legal=all_gain,Treatment_minus_Control_CLOSE_legal=close_gain,
        new_Treatment_illegal_where_comparator_legal=new_illegal,preregistered_necessary_extension_tests=tests,
        intent_diagnostics=intent,correct_local_intent_promotion_gate='NOT_USED_TO_OVERRIDE_FAILED_NECESSARY_GATES',
        failures=failures,extend250_to500=False if not necessary else None,
        native_admitted=False,all24_original40_raw_gate_pass=all(map(legal,rows['TREATMENT'])),
        cross_process_cold_qualification='NOT_ESTABLISHED_FOR_EITHER_NEW_CANDIDATE',
        candidate_task_success='NOT_MEASURED',new_model_calls=0,new_physics_ticks=0,new_optimizer_updates=0,
        completed_pair_model_calls=48,fixed_offline_attempts_after_pair=162,fixed_offline_confirmed_after_pair=161,
        new_formal_actual_total=750,F4_formal_actual=500,engineering_actual=20,
        no_GQ_threshold_used_in_F4_decision=True,source_SHA256_code=sha(Path(__file__))))
    print(json.dumps(dict(counts=counts,extension_tests=tests,new_illegal=new_illegal,
        Treatment_minus_Control_joint_legal=all_gain,extend250_to500=False if not necessary else None)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
