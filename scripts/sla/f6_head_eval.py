"""Independent Core restoration and the prelocked 78-row F6 head evaluations."""
import argparse, json, os
from pathlib import Path
import numpy as np
from f6_head_train import restore, sha, write, append
import f6_gripper_head as head


def run(root):
    import jax
    from v92_diag_eval import score
    assert jax.default_backend()=='cpu' and os.getuid()==2009
    scope=root/'F6';states=scope/'HEAD_STATES_01';cache=scope/'CACHE_02'
    transfer=json.loads((states/'TRANSFER_ACTUAL.json').read_bytes())
    for name,h in transfer['files'].items():assert sha(states/name)==h
    binding=json.loads((states/'BINDING.json').read_bytes());bind=sha(states/'BINDING.json')
    assert sha(Path(head.__file__))==binding['head_source_SHA256']
    assert sha(cache/'CACHE.npz')==binding['cache_SHA256'] and sha(cache/'ROWS.json')==binding['rows_SHA256']
    rows=json.loads((cache/'ROWS.json').read_bytes())
    with np.load(cache/'CACHE.npz',allow_pickle=False)as f:a={k:f[k]for k in f.files}
    selected=[i for i,r in enumerate(rows)if r['original_mechanism']or r['head_validation_panel']]
    assert len(selected)==78 and not any(rows[i]['head_train']for i in selected)
    prior=scope/'HEAD_EVAL_01/COMPONENT_CALLS.jsonl'
    previous=[json.loads(x)for x in prior.read_text().splitlines()]
    assert len(previous)==2 and previous[0]['kind']=='START' and previous[1]['kind']=='COMPLETE'
    out=scope/'HEAD_EVAL_02';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'INTENT.json',dict(steps=[100,250],selected_actor_ids=[rows[i]['actor_id']for i in selected],
        head_component_predictions_max=156,SLA_calls=0,physics_ticks=0,source_SHA256=sha(Path(__file__))))
    old={}
    for folder in ['F3_DIAG24_PACKETS','F5_EXTRA24_PACKETS']:
        p=root/folder;actors=json.loads((p/'ACTOR_MANIFEST.json').read_bytes())['packets']
        contexts=json.loads((p/'SCORING_CONTEXT.private.json').read_bytes())['rows']
        for actor,c in zip(actors,contexts,strict=True):
            with np.load(p/actor['file'],allow_pickle=False)as f:packet={k:f[k]for k in f.files}
            assert sha(p/actor['file'])==actor['sha256'];old[actor['id']]=(actor,c,packet)
    (p0,_),n=restore(states/'STEP0000',bind);assert n==0
    assert np.count_nonzero(np.asarray(p0['w3']))==np.count_nonzero(np.asarray(p0['b3']))==0
    assert np.array_equal(head.compose_for_deployment(p0,a['x'],a['base']),a['base'])
    results={}
    for step in [100,250]:
        (p,_),n=restore(states/f'STEP{step:04d}',bind);assert n==step
        evaluated=[]
        for i in selected:
            r=rows[i];name=r['actor_id'];base=a['base'][i];mask=a['mask'][i];teacher=a['teacher'][i].astype(np.float64)
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='HEAD',step=step,id=name))
            value=head.compose_for_deployment(p,a['x'][i:i+1],base[None])[0]
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='HEAD',step=step,id=name))
            assert np.array_equal(value[:,:9],base[:,:9]) and np.isfinite(value).all()
            widths=.002+.040*value[:,9];base_widths=.002+.040*base[:,9]
            prev=float(a['previous'][i]);d=dict(id=name,group=r['group'],family=r['family'],episode=r['episode'],
                panel=('FIXED'if name.startswith('DIAG')else'EXTRA')if r['original_mechanism']else'HEAD_VALIDATION',
                P10_error_mm=float(1000*abs(widths[9]-teacher[9])),zero_P10_error_mm=float(1000*abs(base_widths[9]-teacher[9])),
                H40_supported_MAE_mm=float(1000*np.abs(widths[mask]-teacher[mask]).mean()),
                zero_H40_supported_MAE_mm=float(1000*np.abs(base_widths[mask]-teacher[mask]).mean()),
                P10_change_mm=float(1000*(widths[9]-prev)),teacher_P10_change_mm=float(1000*(teacher[9]-prev)),
                width_min_mm=float(1000*widths.min()),width_max_mm=float(1000*widths.max()),
                working_stroke_pass=bool(np.all((widths>=.002)&(widths<=.042))),
                full_reference_peak_speed_mm_s=float(1000*np.max(abs(np.diff(np.r_[prev,widths])))/.05),
                overclose_mm=float(1000*max(0,teacher[9]-widths[9])),underclose_mm=float(1000*max(0,widths[9]-teacher[9])),
                nonjaw_bitwise_equal=True,supported_points=int(mask.sum()))
            with(out/f'{step:04d}-{name}.npz').open('xb')as f:np.savez(f,physical_H40=value)
            if name in old:
                actor,c,packet=old[name]
                try:d['original_metrics']=score(value,packet,c,actor['previous_reference'])
                except ValueError as exc:
                    assert 'TASK_LEARNING_GRASP_FINITE_FULL40_WITHOUT_CLIPPING' in str(exc) and not d['working_stroke_pass']
                    d['original_gate_rejection']=str(exc)
                d['zero_original_metrics']=score(base,packet,c,actor['previous_reference'])
            write(out/f'{step:04d}-{name}.json',d)
            evaluated.append(d)
        summaries={}
        for panel in ['FIXED','EXTRA','HEAD_VALIDATION']:
            summaries[panel]={}
            for group in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']:
                q=[r for r in evaluated if r['panel']==panel and r['group']==group]
                summaries[panel][group]=dict(n=len(q),**{k:float(np.mean([r[k]for r in q]))for k in
                    ['P10_error_mm','zero_P10_error_mm','H40_supported_MAE_mm','zero_H40_supported_MAE_mm']},
                    original_G40_jaw_speed_pass=sum(r['full_reference_peak_speed_mm_s']<=40+1e-8 for r in q),
                    working_stroke_pass=sum(r['working_stroke_pass']for r in q))
        s=summaries
        gates={panel+'_CLOSE_atleast25pct_improvement':s[panel]['CLOSE']['P10_error_mm']<=.75*s[panel]['CLOSE']['zero_P10_error_mm']for panel in ['FIXED','EXTRA']}
        key=[r for r in evaluated if r['id']in ['DIAG06','DIAG11']]
        gates['DIAG06_11_improve_and_correct_direction']=len(key)==2 and all(r['P10_error_mm']<r['zero_P10_error_mm']and r['P10_change_mm']*r['teacher_P10_change_mm']>0 for r in key)
        gates['head_validation_CLOSE_improves']=s['HEAD_VALIDATION']['CLOSE']['P10_error_mm']<s['HEAD_VALIDATION']['CLOSE']['zero_P10_error_mm']
        gates['LIFT_HOLD_error_nonworse']=all(s[panel][group][m]<=s[panel][group]['zero_'+m]+1e-9 for panel in s for group in ['LIFT','HOLD']for m in ['P10_error_mm','H40_supported_MAE_mm'])
        gates['nonjaw_bitwise_and_finite']=all(r['nonjaw_bitwise_equal']for r in evaluated)
        result=dict(step=step,rows=evaluated,summary=s,necessary_tests=gates,all_necessary_pass=all(gates.values()),
            native_admitted=False,head_only_holdout_not_end_to_end_independent=True)
        write(out/f'STEP{step:04d}_ACTUAL.json',result);results[str(step)]=dict(summary=s,necessary_tests=gates,all_necessary_pass=all(gates.values()))
    calls=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
    assert sum(x['kind']=='START'for x in calls)==sum(x['kind']=='COMPLETE'for x in calls)==156
    write(out/'ACTUAL.json',dict(status='F6_HEAD100_250_LOCKED156_COMPLETE_NO_NATIVE_ADMISSION',results=results,
        full_head_Adam_state_restored_on_Core=True,zero_head_complete_float64_output_exact=True,
        head_component_START=156,head_component_COMPLETE=156,SLA_calls=0,physics_ticks=0,optimizer_updates=0,
        F6_components_so_far=829,technical_prior_head_call_START_COMPLETE=1,
        prior_head_output_not_saved_after_expected_out_of_stroke_rejection=True,
        one_recomputed_head_call_counted_again_within900_total=True,prior_missing_completion_retained=True))
    print(json.dumps(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
