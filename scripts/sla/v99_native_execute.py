"""One approved T1 card through the existing D9 owner/Journal/WorldLock entry."""
import argparse
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import time
from v94_r4_experience_prepare import read,ref,sha,write
from v97_d9_native_entry import entry,role
import v97_d9_prepare as preparation
import v97_d9_run as dispatch

STAGE='V99/NATIVE_ENTRY_03'
ROSTER='V99/T1_QUAL_ROSTER_03.json'
NOISE='V99/T1_CUDA_NOISE_REUSE_03.json'
CARD='V99_D9_F1_T1_QUAL_01'


def rebound(function,changes):
    source=inspect.getsource(function)
    for change in changes:
        before,after=change[:2];count=change[2]if len(change)==3 else 1
        assert source.count(before)==count,(function.__name__,before)
        source=source.replace(before,after)
    namespace=dict(function.__globals__)
    exec(compile(source,'<V99-existing-dispatcher-one-actually-granted-T1-role>','exec'),namespace)
    return namespace[function.__name__],hashlib.sha256(source.encode()).hexdigest()


def history(root):
    for name in ['wm02-V97-D9-02.service','wm02-V98-D9-01.service']:
        text=subprocess.run(['systemctl','--user','show',name,'-p','MainPID','-p','ActiveState','-p','ControlGroup'],capture_output=True,text=True,check=True).stdout
        assert 'MainPID=0'in text and 'ActiveState=inactive'in text and 'ControlGroup=\n'in text
    for folder in ['V97/D9_ENTRY_01','V97/D9_ENTRY_02','V98/D9_ENTRY_01']:
        assert all(read(p)['status']=='CLOSED'for p in(root/folder).rglob('LEASE.json'))
    old=read(root/'V98/D9_SUCCESSOR_SETTLEMENT_01/PUBLIC_ACTUAL.json')
    assert abs(old['D9_cumulative_GPU_seconds']-202.70231154374778)<1e-9
    assert old['D9_cumulative_GPU_seconds']+1800<=6000
    assert old['V97_experience_GPU_seconds_including_natural']+1800<=16000
    failed=root/'V99/NATIVE_ENTRY_02';closed=read(failed/'STAGE_CLOSE_ACTUAL.json')
    assert closed['started_cards']==[]and closed['known_native_ticks']==closed['unknown_native_results']==0
    assert closed['component_counts']==dict(START=0,COMPLETE=0)and closed['model_process_seconds']==0
    assert not(failed/CARD/'NATIVE_REQUEST.json').exists()
    assert all(read(p)['status']=='CLOSED'for p in failed.rglob('LEASE.json'))
    unit=subprocess.run(['systemctl','--user','show','wm02-V99-T1-QUAL-01.service','-p','MainPID','-p','ControlGroup'],capture_output=True,text=True,check=True).stdout
    assert 'MainPID=0'in unit and 'ControlGroup=\n'in unit
    return old


def prepare(root):
    old=history(root);grant=root/'V99/USER_START_ALLOCATION_ACTUAL.json';g=read(grant)
    assert g['actual_grant']and g['V99_actual_scientific_grant']and g['card']['id']==CARD
    proposal=Path(g['approved_proposal']['path']);assert sha(proposal)==g['approved_proposal']['sha256']
    p=read(proposal);assert p['status']=='NOT_GRANTED_NOT_STARTED' # Proposal remains historical; actual grant is separate.
    previous=read(root/'V97/D9_ROSTER.json');bindings=read(Path(previous['source_bindings']['path']))
    assert sha(Path(previous['source_bindings']['path']))==previous['source_bindings']['sha256']
    write(root/'V99/T1_SOURCE_BINDINGS_03.private.json',{CARD:bindings['V97_D9_F1_FIT_01']})
    card=dict(previous['cards'][0],id=CARD,policy_seed=531985000,
        source_unused_V96_slot='V99_ADDITIONAL_NATIVE_01',source_slot_scene='NEW_SCIENTIFIC_SLOT_NOT_CRITIC')
    assert card['reset']==p['card']['reset']and card['new_scene']==p['card']['scene']
    roster=dict(previous,cards=[card],actual_grant=ref(grant),approved_proposal=g['approved_proposal'],
        original_roster=ref(root/'V97/D9_ROSTER.json'),v99_T1_qualification=True,
        source_bindings=ref(root/'V99/T1_SOURCE_BINDINGS_03.private.json'),caps=dict(requests=40,components=120,GPU_seconds=1800),
        original_heldout6_unstarted=False,reserved_critic5_unchanged=True,actual_scientific_role='V99_T1_F1_QUAL_ONLY')
    write(root/ROSTER,roster)
    function,digest=rebound(preparation.prepare,[
        ("o=root/'V97/D9_ENTRY_02'",f"o=root/'{STAGE}'"),
        ("rp=root/'V97/D9_ROSTER.json'",f"rp=root/'{ROSTER}'"),
        ("remaining=int(6000-old['model_process_seconds']-old['noise_GPU_seconds'])","remaining=1799"),
        ("assert remaining>5400","assert remaining+read(root/'V99/T1_CUDA_NOISE.json')['measured_GPU_seconds']<=1800"),
        ("max_gpu_hours=remaining/3600","max_gpu_hours=.5"),
        ("native_request_cap=3,native_tick_cap=107109,generation_cap=120","native_request_cap=1,native_tick_cap=35703,generation_cap=40"),
        ("comparison_model=model,v97_roster=ref(rp),v97_root=str(root)","comparison_model=model,v97_roster=ref(rp),v97_root=str(root),actual_scientific_role='V99_T1_F1_QUAL_ONLY'"),
        ("unified_requests_budget=120","unified_requests_budget=40"),
        ("new_complete_generations_budget=120,comparison_noise_cardinality=360","new_complete_generations_budget=40,comparison_noise_cardinality=120"),
        ("root/'V97/D9_CUDA_NOISE.json'",f"root/'{NOISE}'"),
        ("new_physical_requests_budget=3,new_native_tick_budget=107109,new_model_generations_budget=120", "new_physical_requests_budget=1,new_native_tick_budget=35703,new_model_generations_budget=40"),
        ("terminal_fence_path='/dev/shm/V97-PREFLIGHT-NOT-ACTIVE/terminal'", "terminal_fence_path='/dev/shm/V99-PREFLIGHT-NOT-ACTIVE/terminal',new_model_generations_budget=40")])
    function(root)
    write(root/STAGE/'REBIND_PREPARATION_ACTUAL.json',dict(source=ref(Path(__file__)),rebound_function_SHA256=digest,
        prior_D9_GPU_seconds=old['D9_cumulative_GPU_seconds'],new_role_GPU_seconds=1800,
        legacy_V97_ABI_plan_is_not_new_scientific_authorization=True,actual_grant=ref(grant),new_model_calls=0,physics_ticks=0))


def proof_native(root):
    """Same native interpreter/entry as the future child; exercise actual T1 on a sealed boundary."""
    import copy
    import inspect
    import sys
    import numpy as np
    import mujoco
    out=root/STAGE;prepared=read(out/'STATIC_PREPARED.json');spec_path=Path(prepared['cases'][0]['spec']['path'])
    spec=read(spec_path);assert Path(sys.executable).resolve()==Path(spec['python']).resolve()
    m=entry();assert m.case_main(spec_path,None,preflight=True)==0
    import v99_handoff_estimator as estimator
    import v97_d9_provider as current
    import v96_f7b_provider as previous
    assert current.Provider.predict is previous.Provider.predict
    grant=read(Path(role(read(out/'COMPARISON.json'))['actual_grant']['path']))
    assert sha(Path(estimator.__file__))==grant['estimator_SHA256']
    from go2arx5_vla.world_model import multitask_student_episode_v6 as live
    assert 't1_sync'in inspect.getclosurevars(live.episode).nonlocals['episode'].__code__.co_varnames
    from v97_d9_cpu import load_teacher,packets_for
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from go2arx5_vla.world_model.multitask_state_v6 import TwoObjectState
    from go2arx5_vla.world_model import mobile_wbc_reference_v1 as transport
    from types import SimpleNamespace
    case=root/'V98/D9_ENTRY_01/V97_D9_F1_CLOCK_SUCCESSOR_01';native=case/'native-01';s=read(case/'EXECUTION_SPEC.json')
    q={i:native/'g7-queries'/f'{i:04d}'for i in [0,1,3]};meta={i:read(p/'INPUT_META.private.json')for i,p in q.items()}
    packets=packets_for(native/'state.bin.journal',{v['native_state_sha256']for v in meta.values()})
    with forbid_integration(mujoco)as effects:
        model=mujoco.MjModel.from_binary_path(s['model_path']);reader=TwoObjectState(model,'blue')
        samples={i:reader.update(packets[v['native_state_sha256']])for i,v in meta.items()}
        hold=next(np.asarray(e['poses'][0][7:])for c in map(__import__('json').loads,(native/'COMMANDS.private.jsonl').read_text().splitlines())
            if c.get('phase')=='installed'for e in c['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
        t=load_teacher();teacher=t.EarlyTeacher(samples[0],samples[1],s['mobile_condition'],s['multitask_geometry'],'HOLD-blue',meta[1]['previous_reference']['width_m'])
        with np.load(q[1]/'INPUT.npz')as z:reference=z['accepted_reference_TCP'].copy()
        teacher,program,_,_=t.checked_plan(teacher,samples[1],reference,meta[1]['previous_reference'],hold)
        with np.load(q[1]/'V97_TEACHER_CANDIDATE.npz')as z:assert np.max(abs(program.decoded_H40-z['world_reference_H40']))<=1e-10
        teacher.commit(program,6203)
        sync=estimator.apply(teacher,meta[3],read(native/'g7-queries/0002/QUERY_ACTUAL.private.json'),'T1')
        with np.load(q[3]/'INPUT.npz')as z:reference=z['accepted_reference_TCP'].copy()
        teacher,program,_,margin=t.checked_plan(teacher,samples[3],reference,meta[3]['previous_reference'],hold)
        wires=[]
        for cursor in [0,7]:
            view=SimpleNamespace(spec={'mobile_stage':'L1'},mobile_program=program,mobile_program_start_step=6453,observe=lambda:dict(step=6453+25*cursor))
            action=program.preview(cursor);transport.validate_preview(view,action,samples[3]['tcp'])
            doc=transport.document(action,mode='M_FREE',base_poses=None)
            wires.append(hashlib.sha256(__import__('json').dumps(doc,separators=(',',':')).encode()).hexdigest())
    assert not effects and 'scipy'not in sys.modules
    prior=read(root/'V99/CPU_REPLAY_01/ATTEMPT_03/TEACHER_HANDOFF_FEASIBILITY_ACTUAL.json')
    matched,=[r for r in prior['rows']if r['id']=='V97_D9_F1_CLOCK_SUCCESSOR_01'and r['method']=='T1']
    assert wires==[r['wire_sha256']for r in matched['checks']['native_41point_documents']]
    write(out/'WORKER_BUNDLE_CPU_03_ACTUAL.json',dict(actual_worker_imports_and_scope_CPU_pass=True,
        frozen_prediction_same_function_object=True,runtime_files={p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        actual_native_python=sys.executable,T1_import_and_full_real_boundary_H40_G7_L1_pass=True,
        actual_site_finite_window_resource_and_path_checks=ref(out/'SITE_WINDOW_CPU_ACTUAL.json'),
        previous_46_boundary_result_reused=ref(root/'V99/CPU_REPLAY_01/ATTEMPT_03/TEACHER_HANDOFF_FEASIBILITY_ACTUAL.json'),
        actual_cold_entry_T1_sync=sync,matched_previous_wire_SHA256=wires,model_calls=0,physics_ticks=0,optimizer_updates=0))
    print('V99_ACTUAL_COLD_NATIVE_T1_BINDING_PASS_ZERO_EFFECTS')


def proof(root):
    spec=read(root/STAGE/'PREPARED_SPEC.json')if(root/STAGE/'PREPARED_SPEC.json').exists()else read(root/STAGE/CARD/'PREPARED_SPEC.json')
    env=dict(os.environ,**spec['native_environment']);env['PYTHONPATH']=os.environ['V97_DEPLOY_PYTHONPATH']+':'+env['PYTHONPATH']
    out=root/STAGE
    # Site checks run in the same model/supervisor interpreter as live dispatch.
    m=entry();_,_,template=__import__('v94_r4_experience_entry_repair').historical_ref();m.bind_native(template)
    # Exercise the actual site contract before dispatch. The only deliberate
    # negative condition is a real CLOSED campaign, never a fabricated ACTIVE lease.
    from go2arx5_vla.sla_adapter.site_v2 import validate as site_validate
    worker=read(out/'WORKER_CANDIDATE.json');binding=read(Path(worker['site_binding']['path']))
    binding['allocation']=dict(binding['allocation'],campaign_root=str(root/'V99/NATIVE_ENTRY_02'))
    closed_site=out/'CPU_REAL_CLOSED_OWNER_SITE.json';write(closed_site,binding)
    check=dict(worker,site_binding=ref(closed_site));prior_visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ['CUDA_VISIBLE_DEVICES']=worker['GPU_uuid']
    try:
        try:site_validate(check)
        except PermissionError as error:site_denial=str(error)
        else:raise AssertionError('CLOSED_OWNER_WRONGLY_ADMITTED')
        assert site_denial=='ORIGINAL_ACTIVE_USER_SERVICE_OWNER_REQUIRED',site_denial
    finally:
        if prior_visible is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        else:os.environ['CUDA_VISIBLE_DEVICES']=prior_visible
    write(out/'SITE_WINDOW_CPU_ACTUAL.json',dict(actual_site_contract_last_denial=site_denial,
        finite_window_headroom_paths_checked_on_actual_resources=True,real_CLOSED_owner_ref=ref(root/'V99/NATIVE_ENTRY_02/control/LEASE.json'),
        actual_supervisor_python=__import__('sys').executable,new_model_calls=0,physics_ticks=0))
    subprocess.run([spec['python'],'-B',str(Path(__file__)),'proof_native',str(root)],env=env,check=True)


def noise(root):
    import jax
    import numpy as np
    from contextlib import closing
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    worker=read(root/STAGE/'WORKER_CANDIDATE.json');assert jax.default_backend()=='gpu'and not jax.config.jax_enable_x64
    with closing(OwnerLock(Path(worker['neural_owner_lock']))):
        site=read(Path(worker['site_binding']['path']))
        resource=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
        start=time.monotonic();used=[]
        for name in ['V96/CUDA_NOISE.json','V97/D9_CUDA_NOISE.json','V98/D9_CUDA_NOISE.json']:used+=read(root/name)['tensors']
        keys={r['noise_id']for r in used};hashes={r['gpu_sha256']for r in used};rows=[]
        for q in range(120):
            key=531985000+q;digest=hashlib.sha256(np.asarray(jax.random.normal(jax.random.PRNGKey(key),(1,40,32),dtype=np.float32)).tobytes()).hexdigest()
            assert key not in keys and digest not in hashes
            rows.append(dict(case=CARD,query=q,noise_id=key,gpu_sha256=digest))
        write(root/NOISE,dict(plan=preparation.PLAN,roster=ref(root/ROSTER),tensors=rows,measured_GPU_seconds=time.monotonic()-start,
            resource_actual=resource,model_calls=0,physics_ticks=0,optimizer_updates=0,new_role_only_no_old_noise_recharge=True))


def reuse_noise(root):
    old=root/'V99/T1_CUDA_NOISE.json';value=read(old)
    assert len(value['tensors'])==120 and all(r['case']==CARD for r in value['tensors'])
    value=dict(value,roster=ref(root/ROSTER),reused_from=ref(old),new_GPU_seconds=0,
        original_noise_charge_once=True,zero_native_and_neural_preworker_entry_repair=True)
    write(root/NOISE,value)


def seal(root):
    f,_=rebound(preparation.seal,[("o=root/'V97/D9_ENTRY_02'",f"o=root/'{STAGE}'"),
        ("root/'V97/D9_CUDA_NOISE.json'",f"root/'{NOISE}'",2)]);f(root)


def run(root):
    old=history(root)
    changes=[("out=root/'V97/D9_ENTRY_02'",f"out=root/'{STAGE}'"),
        ("assert time.time()+2500<parent['deadline_epoch']<=1796445712","assert time.time()+300<parent['deadline_epoch']<=1796445712"),
        ("assert 8+7+6+3==24 and 190265+249921<=856872 and 580+600<=2880 and 1350+1800<=8700",
         "assert 8+8+5+3+1==25 and 203171+35703<=892575 and 584+40<=2920 and 1362+120<=8820"),
        ("cap_GPU_seconds=6000,cap_starts=3,cap_ticks=107109,cap_requests=120,cap_components=360",
         "cap_GPU_seconds=1800,cap_starts=1,cap_ticks=35703,cap_requests=40,cap_components=120,prior_D9_GPU_seconds=202.70231154374778,actual_scientific_role='V99_T1_F1_QUAL_ONLY'"),
        ("noise=read(root/'V97/D9_CUDA_NOISE.json')",f"noise=read(root/'{NOISE}')"),
        ("prior_model_seconds=old_entry['model_process_seconds']","prior_model_seconds=0. # Fresh V99 role; historical D9 charge retained separately."),
        ("gpu_clock+6000-noise['measured_GPU_seconds']-prior_model_seconds","gpu_clock+1800-noise['measured_GPU_seconds']"),
        ("else:reason='D9_THREE_TERMINAL_REQUIRES_DATA_ADMISSION_BEFORE_F9'","else:reason='V99_ONE_T1_QUAL_TERMINAL_DATA_GATE_PASS'"),
        ("status='V97_D9_FINITE_STAGE_TERMINAL'","status='V99_T1_QUAL_FINITE_STAGE_TERMINAL'"),
        ("reason.startswith('D9_THREE')","reason.startswith('V99_ONE')")]
    f,digest=rebound(dispatch.run,changes)
    write(root/STAGE/'DISPATCH_BINDING_ACTUAL.json',dict(source=ref(Path(__file__)),rebound_function_SHA256=digest,
        actual_grant=ref(root/'V99/USER_START_ALLOCATION_ACTUAL.json'),new_role_GPU_cap=1800,
        prior_D9_GPU_seconds=old['D9_cumulative_GPU_seconds'],same_dispatcher_Journal_WorldLock=True))
    f(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','proof','proof_native','noise','reuse_noise','seal','run']);p.add_argument('root',type=Path);a=p.parse_args();globals()[a.mode](a.root)
