"""Read closed B0 forecasts against original L1 time and subsequent real consumption.

No new prediction, action factor, label admission, World or physics. Suffix
previews are CPU plans only; they are never described as installed commands.
"""
import argparse
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_entry_repair import historical_ref
from v914_f1_native import entry
from v911_native_cpu import NativeCase,g02_context


def run(root):
    out=root/'V914/JAW_REPLANNING_01';out.mkdir()
    prior=root/'V914/JAW_TIMING_01/WITH_TEACHER_PHASE_ACTUAL.json'
    existing=read(prior);case=root/'V914/D0_03/V914_D0_00_B0';native=case/'native-01'
    result=read(case/'RESULT.private.json');stop=result['actual_native_integrations']
    assert stop==20803 and existing['actual_queries']==61
    selected=[r for r in existing['rows']if r['first_raw_knot_below38mm']is not None]
    assert [r['query']for r in selected]==[49,50,58,59,60]
    m=entry();_,_,template=historical_ref();m.bind_native(template)
    actual=[]
    for folder in sorted((native/'g7-queries').iterdir()):
        for a in read(folder/'QUERY_ACTUAL.private.json')['confirmed_intervals']:
            actual.append(dict(query=int(folder.name),**a))
    assert len(actual)==existing['total_confirmed_atoms']==603
    rows=[]
    for declared in selected:
        q=declared['query'];folder=native/'g7-queries'/f'{q:04d}'
        action=read(folder/'QUERY_ACTUAL.private.json')['action'];assert sha(Path(action['path']))==action['sha256']
        with np.load(action['path'],allow_pickle=False)as f:B=f['physical_H40'].copy();n=f['normalized'].copy()
        raw_width=.002+.040*B[:,9]
        first=int(np.flatnonzero(raw_width<.038)[0]);assert first==declared['first_raw_knot_below38mm']
        c=g02_context(root,dict(case=str(case),query=q));context=NativeCase(c,n,out/f'QUERY_{q:04d}')
        compiler=context.link.compile_link;box={}
        def capture(*a,**kw):
            program,evidence,speed=compiler(*a,**kw);box.update(program=program,evidence=evidence)
            return program,evidence,speed
        context.link.compile_link=capture
        try:compiled=context.compile(B)
        finally:context.link.compile_link=compiler
        row=dict(query=q,native_start_tick=c['native_step'],raw_action=action,raw_first_close_knot=first,
            raw_first_close_nominal_s=first*.05,raw_minimum_jaw_mm=float(raw_width.min()*1000),
            original_L1_passed=compiled['original_pass'],compiled_summary={k:v for k,v in compiled.items()if k not in
                ['P10_command','P10_policy_intent','P10_jaw_m','P11_jaw_0_to_500ms_m']})
        if compiled['original_pass']:
            program=box['program'];evidence=box['evidence'];indices=evidence.get('original_knot_atoms',list(range(40)))
            last=int(np.ceil(max(indices)));assert 39<=last<=1000
            widths=np.array([program.preview(k)[0][9]*.044 for k in range(last+1)])
            closings=np.flatnonzero(widths<.038);k=int(closings[0])if len(closings)else None
            tick=None if k is None else c['native_step']+25*k
            own=[a for a in actual if a['query']==q]
            deviations=[abs(widths[a['atom']]-a['emitted_gripper_width_m'])for a in own]
            assert max(deviations)<=1e-12
            observed=next((a for a in actual if tick is not None and a['native_start_step']<=tick<a['native_end_step']),None)
            row.update(compiled_last_original_knot_atom=last,
                compiled_first_close_atom=k,compiled_first_close_plan_s=None if k is None else k*.05,
                compiled_first_close_plan_tick=tick,compiled_P11_minimum_width_mm=float(widths[:11].min()*1000),
                confirmed_own_atoms=len(own),compiled_to_consumed_jaw_max_error_m=max(deviations),
                CPU_plan_time_not_actual_installation=True,
                actual_interval_at_first_close_plan=observed,
                first_close_plan_before_physical_STOP=bool(tick is not None and tick<stop),
                first_close_plan_command_was_consumed=bool(observed and observed['query']==q),
                source_knot_atoms=indices)
        rows.append(row)
    write(out/'ACTUAL.json',dict(schema='V914_RAW_COMPILED_AND_REPLANNED_JAW_TIMING',source=ref(Path(__file__)),
        source_case=ref(case/'RESULT.private.json'),prior_readout=ref(prior),rows=rows,
        reporting_classifier_width_m=.038,classifier_not_execution_or_new_safety_gate=True,
        raw_width_codec='2mm+40mm*working_fraction',compiled_width_codec='44mm*mechanical_fraction',
        actual_confirmed_atoms=len(actual),physical_STOP_tick=stop,
        original_compiler_real_past_two_ACK_contexts=True,suffix_previews_never_executed=True,
        no_prediction_or_fit_or_TRAIN_admission=True,new_model_calls=0,new_physics_ticks=0,new_Worlds=0,new_updates=0))
    print('V914_REPLANNING_AUDIT_COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
