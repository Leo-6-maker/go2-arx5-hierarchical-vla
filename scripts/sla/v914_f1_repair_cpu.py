"""Targeted real-packet CPU replay of the actual episode call site and ACK predicate.

Episode initialization/capture/requests/consumption are CPU replay stubs. The
actual generated episode, local compiler import, selector and L1 compiler run.
This proves routing and arithmetic only, never physical or scientific success.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v914_f1_native import entry,qualified_episode_source,install_pause_reader
from v94_r4_experience_entry_repair import historical_ref
from v911_native_cpu import NativeCase


def context(root,q):
    case=root/'V914/F1_ONLY_01/V914_F1_ONLY_C6';native=case/'native-01';folder=native/'g7-queries'/f'{q:04d}'
    meta=read(folder/'INPUT_META.private.json')
    with np.load(meta['input']['path'])as f:a={k:f[k].copy()for k in f.files}
    tick=meta['native_step'];samples={s['native_end_step']:s for s in map(json.loads,(native/'MOBILE_SAMPLES.private.jsonl').open())}
    prior=read(native/'g7-queries'/f'{q-1:04d}'/'QUERY_ACTUAL.private.json')['confirmed_intervals'][-2:]
    bounds=[dict(x['accepted_boundary'],native_step=x['native_end_step'])for x in prior]
    commands=map(json.loads,(native/'COMMANDS.private.jsonl').open())
    hold=next(e['poses'][0][7:]for c in commands if c.get('phase')=='installed'for e in c['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
    c=dict(spec_path=str(case/'EXECUTION_SPEC.json'),native_step=tick,state_eef10=a['state_eef10'].tolist(),
        policy_from_world=a['policy_from_world'].tolist(),actual_TCP=samples[tick]['actual_TCP'],accepted_reference_TCP=a['accepted_reference_TCP'].tolist(),
        previous_reference=meta['previous_reference'],base_hold=hold,two_samples=[samples[t]for t in [tick-25,tick]],
        two_boundaries=bounds,context_status='COMPLETE',context_missing=[])
    with np.load(folder/'model-response/ACTION.npz')as f:B=f['physical_H40'].copy();n=f['normalized'].copy()
    return c,B,n,meta


def hook_replay(root,out):
    m=entry();_,_,template=historical_ref();m.bind_native(template)
    old=root/'V914/F1_ONLY_01';reg=read(old/'COMPARISON.json')
    reg['episode_sha256']=hashlib.sha256(qualified_episode_source((Path(template['source_root'])/m.V6).read_bytes()).encode()).hexdigest()
    write(out/'CPU_ONLY_COMPARISON.json',reg);results=[]
    for condition in ['C6','C0']:
        source=old/('V914_F1_ONLY_'+condition)/'PREPARED_SPEC.json';spec=read(source)
        spec['comparison_registration']=ref(out/'CPU_ONLY_COMPARISON.json')
        p=out/(condition+'_CPU_ONLY_SPEC.json');write(p,spec);assert m.case_main(p,None,preflight=True)==0
        from go2arx5_vla.world_model import multitask_student_episode_v6 as episode
        assert 'live_compile_link'in episode.episode.__code__.co_names
        for query in [1,2,3,4]:
            c,B,n,meta=context(root,query);folder=out/(condition+f'_QUERY{query:02d}')
            case=NativeCase(c,n,folder);adapter=case.adapter
            adapter.spec.update(spec);adapter.spec['policy_queries']=1  # Replay-only single archived query, no World.
            adapter.task=SimpleNamespace(instruction='HOLD-blue',color='blue');adapter.actual_state=SimpleNamespace(model=None)
            adapter.observe=lambda:dict(step=c['native_step']);adapter.cancel_reference=lambda:dict(CPU_replay_no_write=True)
            replay_events=[];adapter.command_event=replay_events.append
            (folder/'state.bin.journal').touch()
            packet=folder/'ARCHIVED_ACTION.npz'
            with packet.open('xb')as f:np.savez(f,physical_H40=B,normalized=n)
            inp=folder/'ARCHIVED_INPUT.npz'
            with inp.open('xb')as f:np.savez(f,state_eef10=np.asarray(c['state_eef10']))
            prepared=case.prepared;prepared['metadata'].update(input=ref(inp),available_prefix_atoms=10)
            actual=dict(native_step=c['native_step'],tcp=np.asarray(c['actual_TCP']))
            adapter.measured_task_state=lambda:actual
            score=dict(task_success=False,ever_target_grasp=False,maximum_lift_m=0.,longest_grasp_lift_hold_s=0.)
            consumed=[]
            def consume(*args):
                consumed.append(args[2]);return case.reference,0
            patches=dict(initialize=lambda a:(actual,np.eye(4),case.reference,{},np.eye(4)),Score=lambda *a:None,
                TwoObjectState=lambda *a:None,TwoObjectCameraSession=lambda *a:SimpleNamespace(close=lambda:None),
                score_through=lambda *a:score,capture=lambda *a:prepared,request_policy=lambda *a:dict(action=ref(packet)),
                verify_query_return=lambda *a:None,consume_prefix=consume)
            saved={k:episode.__dict__[k]for k in patches}
            try:
                episode.__dict__.update(patches);result=episode.episode(adapter)
                import v914_f1_native as live_module
                from scripts.sla.m38_native_link_v1 import compile_link as original_compile
                actual_callback=live_module.live_compile_link
                try:
                    live_module.live_compile_link=original_compile
                    try:episode.episode(adapter)
                    except RuntimeError as error:assert str(error)=='ACTUAL_SELECTOR_NOT_REACHED_BEFORE_INSTALL'
                    else:raise AssertionError('MISSING_SELECTOR_REACHED_CONSUMPTION')
                finally:live_module.live_compile_link=actual_callback
            finally:episode.__dict__.update(saved)
            selection=read(folder/'V914_REFERENCE_SELECTION/SELECTION.private.json')
            assert len(consumed)==1 and selection['arm']==('P6'if condition=='C6'else'P0')
            assert result['consumed_task_atoms']==0 and not result['task_success']
            results.append(dict(condition=condition,archived_query=query,native_step=c['native_step'],
                actual_episode_local_import_reached_selector=True,selected_d_m=selection['selected_d_m'],
                missing_selector_failed_closed_before_consume=True,
                real_two_past_ACK_ticks=[b['native_step']for b in c['two_boundaries']],
                no_model_or_physical_consumption=True,not_native_task_qualification=True))
    return results


def ack_replay(root):
    from go2arx5_vla.world_model import fusion_paused_observation as f
    patch=install_pause_reader();saved={k:f.__dict__[k]for k in ['_read_live_snapshot','_pause']};rows=[]
    meta=read(root/'V914/F1_ONLY_01/V914_F1_ONLY_C6/native-01/g7-queries/0003/INPUT_META.private.json')
    first=dict(packet=dict(step=meta['native_step']),raw=meta['native_state_sha256'].encode(),
        quota=(str(meta['native_step'])+'\n').encode(),pause=meta['pause_before'])
    real=dict(first,pause=meta['pause_after']);assert real['pause']['ack_sequence']>first['pause']['ack_sequence']
    def spin(seconds,predicate):
        until=time.monotonic()+seconds
        while time.monotonic()<until:
            if predicate():return True
            time.sleep(.002)
        return False
    adapter=SimpleNamespace(spin=spin)
    tests=['TRANSIENT_ENOENT','TRANSIENT_JSON','STALE_ACK','MOTIONTIME_CHANGED','STEP_CHANGED','PACKET_CHANGED','QUOTA_CHANGED','NOT_PAUSED','PERSISTENT_ENOENT','PERMISSION_ERROR']
    try:
        for name in tests:
            last=copy.deepcopy(real);began=time.monotonic()
            if name=='STALE_ACK':last['pause']=copy.deepcopy(first['pause'])
            if name=='MOTIONTIME_CHANGED':last['pause']['motiontime']+=1
            if name=='STEP_CHANGED':last['pause']['step']+=1
            if name=='PACKET_CHANGED':last['raw']+=b'changed'
            if name=='QUOTA_CHANGED':last['quota']=b'0\n'
            if name=='NOT_PAUSED':last['pause']['clock_paused']=False
            def read_snapshot(*a,**kw):
                if name=='PERSISTENT_ENOENT'or(name=='TRANSIENT_ENOENT'and time.monotonic()-began<.35):raise FileNotFoundError('CPU archived-packet IO replay')
                if name=='TRANSIENT_JSON'and time.monotonic()-began<.35:raise json.JSONDecodeError('CPU replay','',0)
                if name=='PERMISSION_ERROR':raise PermissionError('CPU guard replay')
                return last['pause']
            f._read_live_snapshot=read_snapshot;f._pause=lambda a:last
            error=None
            try:f._after_pause(adapter,first)
            except (ValueError,RuntimeError,PermissionError,AssertionError)as e:error=str(e)
            should_pass=name.startswith('TRANSIENT_');assert (error is None)==should_pass,(name,error)
            rows.append(dict(test=name,passed_as_expected=True,accepted=error is None,error=error,
                wall_s=time.monotonic()-began,engineering_replay_not_new_native_evidence=True))
    finally:
        for k,v in saved.items():setattr(f,k,v)
    return dict(patch=patch,recorded_pause_pair=ref(root/'V914/F1_ONLY_01/V914_F1_ONLY_C6/native-01/g7-queries/0003/INPUT_META.private.json'),
        original_same_pause_checks_called=True,opaque_packet_hash_marker_not_a_new_sensor_packet=True,tests=rows)


def run(root):
    out=root/'V914/F1_REPAIR_CPU_03';out.mkdir(mode=0o700)
    rows=hook_replay(root,out);ack=ack_replay(root)
    write(out/'ACTUAL.json',dict(passed=True,actual_native_interpreter=__import__('sys').executable,
        hook_replays=rows,ACK_replay=ack,model_calls=0,optimizer_updates=0,physics_ticks=0,
        no_old_World_restored=True,CPU_stubs_never_counted_as_native_or_scientific_pass=True,
        original_failed_card_kept=True,fresh_physical_scope_required=True,source=ref(Path(__file__))))
    print('ACTUAL_EPISODE_CALLSITE8_AND_BOUNDED_ACK_REPLAY10_PASS_ZERO_PHYSICS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    from v97_d9_native_entry import entry as original_entry
    original_entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root);assert not effects
