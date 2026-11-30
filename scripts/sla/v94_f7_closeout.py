"""Close actual F7-B effects and inspect already-saved decoder saturation; no network replay."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):p.open('x').write(json.dumps(v,indent=2)+'\n')


def run(root):
    b=root/'V93/F7_B';directories=['HEAD_EVAL_01','END_TO_END_01','END_TO_END_REPAIR_01','END_TO_END_REPAIR_02']
    counts={}
    for name in directories:
        p=b/name/'COMPONENT_CALLS.jsonl';a=[json.loads(x)for x in p.read_text().splitlines()]
        counts[name]={k:sum(x['kind']==k for x in a)for k in ['START','COMPLETE']}
        assert counts[name]['START']==counts[name]['COMPLETE']
    assert [counts[n]['START']for n in directories]==[156,2,9,12]
    evals=json.loads((b/'HEAD_EVAL_01/ACTUAL.json').read_bytes());assert not any(x['all_necessary_pass']for x in evals['results'].values())
    for n in ['END_TO_END_REPAIR_01','END_TO_END_REPAIR_02']:assert (b/n/'ACTUAL.json').exists()
    cold=[]
    for name in ['DIAG06','DIAG12','DIAG18']:
        values=[]
        for directory in ['END_TO_END_REPAIR_01','END_TO_END_REPAIR_02']:
            with np.load(b/directory/(name+'.npz'),allow_pickle=False)as f:values.append({k:f[k]for k in ['physical_H40','base','x']})
        a,z=values
        assert all(np.array_equal(v['physical_H40'][:,:9],v['base'][:,:9])for v in values)
        cold.append(dict(id=name,base_xyz_peak_difference_mm=float(1000*np.max(abs(a['base'][:,:3]-z['base'][:,:3]))),
            candidate_jaw_peak_difference_mm=float(40*np.max(abs(a['physical_H40'][:,9]-z['physical_H40'][:,9]))),
            actual_command_slot_equal=bool(a['x'][0,-1]==z['x'][0,-1]),both_own_base_nonjaw_exact=True))
    write(b/'SCOPE_TERMINAL_ACTUAL.json',dict(status='F7_B_SCIENTIFIC_NEGATIVE_ROLE_CLOSED_179_COMPONENTS_ONE_TECHNICAL_REQUEST_RETAINED',
        job='742166.hopper-m-02',formal_updates=250,engineering_updates=4,component_START=179,component_COMPLETE=179,
        ledger_counts=counts,cold_process_comparison=cold,live_request_attempts=8,live_requests_completed=7,technical_requests=1,
        DIAG00_missing_first_cold_output_not_fabricated=True,unused_role_components=1,not_available_for_unregistered_retries=True,
        neither100_nor250_passes_all_original_intent_gates=True,native_admitted=False,new_native_starts=0,new_physics_ticks=0,
        global_new_formal=2000,global_new_engineering=48,historical_engineering=26,
        global_fixed_offline_attempts_before_D8=1766,global_fixed_offline_COMPLETE_before_D8=1765,old_missing_completion_retained=True))
    rows=json.loads((root/'F6/CACHE_02/ROWS.json').read_bytes());index={x['actor_id']:i for i,x in enumerate(rows)}
    with np.load(root/'F6/CACHE_02/CACHE.npz',allow_pickle=False)as f:cache={k:f[k]for k in ['teacher','mask','base']}
    previous=np.load(root/'V93/F7_CPU_03/PREVIOUS_ACTUAL64.npy',allow_pickle=False);mechanism={}
    for arm in ['A','B']:
        scope=root/f'V93/F7_{arm}/HEAD_EVAL_01';mechanism[arm]={}
        for step in [100,250]:
            result=json.loads((scope/f'STEP{step:04d}_ACTUAL.json').read_bytes());hold=[];close=[]
            for row in result['rows']:
                i=index[row['id']]
                if row['group']=='CLOSE':
                    close.append(dict(id=row['id'],candidate_delta_mm=row['P10_change_mm'],teacher_delta_mm=row['teacher_P10_change_mm']))
                if row['group']!='HOLD':continue
                with np.load(scope/f'{step:04d}-{row["id"]}.npz',allow_pickle=False)as f:value=f['physical_H40'];logits=f['logits'][0]
                predicted=.002+.040*value[:,9];target=cache['teacher'][i].astype(np.float64);mask=cache['mask'][i]
                prev=float(previous[i]);strict_outside=[]
                for k in range(40):
                    lo=max(.002,prev-.002);hi=min(.044-.002,prev+.002);span=hi-lo
                    raw=.002+.040*cache['base'][i,k,9];projected=min(hi,max(lo,raw))
                    t=(projected-lo)/(span if span>0 else 1.)+np.tanh(logits[k])
                    strict_outside.append(bool(t<0 or t>1));prev=float(predicted[k])
                hold.append(dict(id=row['id'],P10_output_mm=float(1000*predicted[9]),P10_target_mm=float(1000*target[9]),
                    P10_error_mm=row['P10_error_mm'],all_supported_outputs_at_exact_2mm_lower_bound=bool(np.all(predicted[mask]==.002)),
                    strict_clamp_outside_supported_knots=int(np.asarray(strict_outside)[mask].sum()),supported_knots=int(mask.sum())))
            mechanism[arm][str(step)]=dict(HOLD=hold,CLOSE_no_P10_closure=[x for x in close if x['candidate_delta_mm']==0 and x['teacher_delta_mm']<0],
                analytic_fact='Strictly outside interval clamp has zero local derivative to that knot logit; no new model gradient evaluation',
                original_nonworse_gate_unchanged=True)
    write(root/'V93/F7_SAVED_OUTPUT_MECHANISM_ACTUAL.json',dict(status='F7_A_B_SAVED_OUTPUT_SATURATION_AND_4MICROMETER_HOLD_TARGET_GAP_CPU_ONLY',
        results=mechanism,read_existing_outputs_only=True,new_model_calls=0,new_optimizer_updates=0,new_physics_ticks=0,
        D8_still_only_data_mixture_no_decoder_or_loss_change=True,does_not_waive_original_nonworse_or_native_gates=True))
    print(json.dumps(dict(B_components=179,B_live_complete=7,B_technical=1,
        HOLD250_all_lower_bound={a:sum(x['all_supported_outputs_at_exact_2mm_lower_bound']for x in mechanism[a]['250']['HOLD'])for a in ['A','B']},new_calls=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
