"""Closed unsafe B0 predecessor audit; no new physics or post-STOP labels."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v911_native_cpu import NativeCase,g02_context
from v914_intent_selector import IntentSelector


def run(root):
    assert read(root/'V914/INTENT_SELECTOR_NATIVE_CPU_01/ACTUAL.json')['passed']
    case=root/'V914/D0_03/V914_D0_00_B0';result=read(case/'RESULT.private.json')
    assert result['unsafe']and result['actual_native_integrations']==20803
    assert read(case/'control/LEASE.json')['status']=='CLOSED'
    model_pin=read(root/'V914/RESPONSE_01/RESPONSE_MODEL_ACTUAL.json')['models']
    out=root/'V914/INTENT_SELECTOR_B0_RISK_01';out.mkdir(mode=0o700)
    write(out/'PRESPEC.json',dict(source=ref(Path(__file__)),case=ref(case/'RESULT.private.json'),models=model_pin,
        population='ALL61_EXISTING_QUERY_BOUNDARIES; query0 original missing pastACK remains UNKNOWN',
        modes=['CONTROL_REFERENCE','PHYSICAL_INTENT'],arms=['P0','P6'],
        last5_and_terminal_precursor_reported_after_all_decisions=True,
        no_future_after_STOP_state_or_new_noise_or_neural_call=True,
        not_a_safe_trajectory_or_task_qualification=True,physics_ticks=0,optimizer_updates=0))
    g=IntentSelector.__call__.__globals__;forecast=g['forecast'];counts=Counter()
    def counted(*a,**kw):counts['Ridge_numeric_forecasts']+=1;return forecast(*a,**kw)
    g['forecast']=counted;rows=[]
    try:
        folders=sorted((case/'native-01/g7-queries').iterdir());assert len(folders)==61
        for folder in folders:
            q=int(folder.name)
            if q==0:
                rows.append(dict(query=q,status='UNKNOWN_ORIGINAL_TWO_PAST_ACKS_NOT_EXPORTED'));continue
            context=g02_context(root,dict(case=str(case),query=q))
            action_pin=read(folder/'model-response/RESPONSE.json')['action'];path=Path(action_pin['path'])
            assert ref(path)==action_pin
            with np.load(path)as f:B=f['physical_H40'].copy();normal=f['normalized'].copy()
            for arm in ['P0','P6']:
                for mode in ['CONTROL_REFERENCE','PHYSICAL_INTENT']:
                    work=out/f'q{q:04d}_{arm}_{mode}';cpu=NativeCase(context,normal,work)
                    source=work/'ARCHIVED_ACTION.npz'
                    with source.open('xb')as f:np.savez(f,physical_H40=B,normalized=normal)
                    packet=work/'ARCHIVED_STATE.npz'
                    with packet.open('xb')as f:np.savez(f,state_eef10=np.asarray(context['state_eef10']))
                    cpu.prepared['metadata']['input']=ref(packet)
                    selector=IntentSelector(model_pin,arm,cpu.link.compile_link,goal_space=mode)
                    selector(cpu.adapter,cpu.prepared,dict(tcp=np.asarray(context['actual_TCP']),native_step=context['native_step']),
                        cpu.reference,dict(action=ref(source)))
                    value=read(work/'V914_REFERENCE_SELECTION/SELECTION.private.json')
                    rows.append(dict(query=q,arm=arm,mode=mode,status='CPU_PROPOSAL_ONLY',
                        original_query_start_step=context['native_step'],original_future_confirmed_atoms=read(folder/'QUERY_ACTUAL.private.json')['confirmed_atoms'],
                        selected_d_m=value['selected_d_m'],active=value['active'],
                        baseline_support=value['candidates'][0]['prediction_support'],
                        selected_original_L1_pass=value['selected']['original_pass'],
                        score_mm=value['selected']['score_mm'],raw_pass=value['selected']['raw_pass']))
    finally:g['forecast']=forecast
    summaries=[]
    for arm in ['P0','P6']:
        for mode in ['CONTROL_REFERENCE','PHYSICAL_INTENT']:
            rr=[x for x in rows if x.get('arm')==arm and x.get('mode')==mode]
            summaries.append(dict(arm=arm,mode=mode,queries=len(rr),
                nonzero_queries=[x['query']for x in rr if x['selected_d_m']!=0],
                selected_d_counts=dict(Counter(str(x['selected_d_m'])for x in rr)),
                last5=[x for x in rr if x['query']>=56],terminal_predecessor=rr[-1]))
    write(out/'ACTUAL.json',dict(source=ref(Path(__file__)),prespec=ref(out/'PRESPEC.json'),
        actual_interpreter=__import__('sys').executable,query_denominator=61,unknown_query0=True,
        original_pre_action_context_complete_on_partial_final_query=True,
        CPU_arm_mode_checks=240,counts=dict(counts),rows=rows,summaries=summaries,
        no_new_network_or_optimizer_or_native_runs=True,new_neural_calls=0,new_optimizer_updates=0,new_Worlds=0,new_physics_ticks=0,
        same_archived_states_not_replacement_closed_loop=True,no_safe_or_success_promotion=True,
        actual_selected_MRT_policy_and_dynamic_contact_prediction_NOT_PROVEN=True))
    print('OLD_B0_RISK_PREDECESSOR_SHADOW_COMPLETE',[(x['arm'],x['mode'],x['nonzero_queries'],x['terminal_predecessor']['selected_d_m'])for x in summaries],dict(counts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root);assert not effects
