"""Real native-context regression of new live callsite, without a World/model."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v911_study import Inputs
from v911_native_cpu import NativeCase
from v914_intent_selector import IntentSelector


def run(root):
    old=read(root/'V914/SELECTOR_CPU_02/SELECTOR_ACTUAL.private.json')
    shadow_path=root/'V914/SCORE_GOAL_FIXED136_02/ACTUAL.json';shadow=read(shadow_path)
    assert all(x['original_CPU_admission_conditions_pass']for x in shadow['checks'].values())
    out=root/'V914/INTENT_SELECTOR_NATIVE_CPU_01';out.mkdir(mode=0o700)
    write(out/'PRESPEC.json',dict(source=ref(Path(__file__)),shadow=ref(shadow_path),
        contexts='ALL_ORIGINAL128_KNOWN; both arms, control-equivalence and physical-intent mode',
        same_actual_native_interpreter=True,new_score_only_scientific_factor=True,
        original_unknown8_not_fabricated=True,models=old['models'],model_calls=0,physics_ticks=0))
    expected={(x['id'],x['arm']):x for x in shadow['rows']}
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json')
    roster={x['id']:x for x in read(Path(b['evaluation_roster']['path']))['rows']}
    db=Inputs(root);rows=[]
    for r in old['rows']:
        if not r['base']['original_pass']:continue
        ident=r['id'];item=roster[ident]
        B,n,c=db.values(item['dataset_row']if item['dataset_row']is not None else ident)
        for mode in ['CONTROL_REFERENCE','PHYSICAL_INTENT']:
            folder=out/(r['arm']+'_'+ident+'_'+mode);case=NativeCase(c,n,folder)
            action=folder/'ARCHIVED_ACTION.npz'
            with action.open('xb')as f:np.savez(f,physical_H40=B,normalized=n)
            packet=folder/'ARCHIVED_STATE.npz'
            with packet.open('xb')as f:np.savez(f,state_eef10=np.asarray(c['state_eef10']))
            case.prepared['metadata']['input']=ref(packet)
            selector=IntentSelector(old['models'],r['arm'],case.link.compile_link,goal_space=mode)
            response=dict(action=ref(action));program,evidence,speed=selector(case.adapter,case.prepared,
                dict(tcp=np.asarray(c['actual_TCP']),native_step=c['native_step']),case.reference,response)
            result=read(folder/'V914_REFERENCE_SELECTION/SELECTION.private.json')
            wanted=r['selected_d_m']if mode=='CONTROL_REFERENCE'else expected[ident,r['arm']]['new_d_m']
            assert result['selected_d_m']==wanted,(ident,r['arm'],mode,result['selected_d_m'],wanted)
            assert result['score_goal_space']==mode
            jaw=np.array([program.preview(k)[0][9]*.044 for k in range(11)])
            assert np.max(np.abs(jaw-np.asarray(r['base']['P11_jaw_0_to_500ms_m'])))<=1e-12
            if mode=='CONTROL_REFERENCE':assert abs(result['selected']['score_mm']-r['selected']['score_mm'])<1e-6
            assert len(result['baseline_control_P11_world'])==11 and len(result['original_link_reference_history_last2'])==2
            rows.append(dict(id=ident,arm=r['arm'],mode=mode,selected_d_m=wanted,exact_expected_choice=True,
                jaw11_unchanged=True,private_runtime_inputs_and_program_archived=True))
    assert len(rows)==512
    write(out/'ACTUAL.json',dict(passed=True,source=ref(Path(__file__)),prespec=ref(out/'PRESPEC.json'),
        actual_interpreter=__import__('sys').executable,contexts=128,arm_mode_callsite_checks=512,
        counts=dict(Counter(x['mode']for x in rows)),rows=rows,
        original_unknown8_preserved=True,no_new_forecaster_fit=True,no_new_neural_calls=True,
        new_optimizer_updates=0,new_Worlds=0,physics_ticks=0,
        original_global_F2_probe_gate_still_failed=True,not_native_physics_or_task_qualification=True))
    print('INTENT_SELECTOR_ACTUAL_NATIVE_CALLSITE_512_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root);assert not effects
