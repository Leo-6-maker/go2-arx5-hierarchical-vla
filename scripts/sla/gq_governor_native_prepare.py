"""Prepare unregistered Governor single-card overlay; CPU route cannot authorize physics."""
import argparse,copy,hashlib,json,os,shutil,subprocess,time
from pathlib import Path

SCOPE='SLA_F6_GQ_GOVERNOR_FIRST_NATIVE'
PLAN='061e178d1afb85e1dd9c88743feab9dee20ef3a0'

VALIDATE='''def validate(spec,cpu_only=False):
    request=read_pin(spec['gq_governor_request'])
    assert request['status']=='SCIENTIFIC_SAMPLE_REQUEST_NOT_ALLOCATED' and request['native_starts_max']==1
    assert request['hard_actual_tick_cap']==6204 and request['governor_queries']==20
    assert spec['scope']==spec['role']==spec['registry_scope']==SCOPE and spec['plan_commit']==PLAN
    assert spec['gq_card_id']=='GQ-G40-GOVERNOR-API-01' and spec['max_ticks']==6204
    assert spec['new_model_generations_budget']==spec['new_optimizer_updates_budget']==spec['new_training_visits_budget']==0
    assert spec['new_physical_requests_budget']==1 and not spec['expert_training_eligible']
    if not cpu_only:
        if not isinstance(spec.get('gq_actual_authority'),dict):
            raise PermissionError('EXPLICIT_GOVERNOR_SINGLE_CARD_ALLOCATION_REQUIRED')
        authority=read_pin(spec['gq_actual_authority'])
        assert authority['actual_grant'] and authority['scope']==SCOPE
        assert authority['native_starts_max']==1 and authority['total_physics_cap']==6204
        assert authority['request_SHA256']==spec['gq_governor_request']['sha256']
    assert sha(spec['outer_library'])==request['driver_SHA256']
    assert sha(spec['gq_step_observer'])==request['observer_SHA256']
    for path,digest in spec['frozen_files'].items():assert sha(path)==digest
    for path,digest in spec['source_files'].items():assert sha(Path(spec['source_root'])/path)==digest
    assert os.getuid()==2009 and os.uname().nodename=='corelab-4080s'


'''

LOOP='''    from scripts.sla.gq_live_reference_snapshot import latest
    from scripts.sla.gq_reference_governor import generate
    from scripts.pi0294.task_gripper_contract import WORKING_CLOSED,require_working_target
    governor_rows=[];maximum_finger_excursion=np.zeros(2)
    for i in range(20):
        paused=adapter.observe();start=5703+25*i;assert paused['step']==start
        previous_sample=json.loads((adapter.output/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()[-1])
        previous=MECHANICAL_TRAVEL*previous_sample['installed_EEF10'][9]
        snapshot=latest(adapter.output/'GQ_REFERENCE.private.bin',actual_step=start,
            actual_time_s=paused['time_s'],previous_consumed_sequence=127+i)
        goal=WORKING_CLOSED if i<10 else WORKING_OPEN
        raw=hold.copy();raw[:,9]=(goal-.002)/.040
        compiled=generate(raw,previous,snapshot['internal_left_right_m'],speed_m_s=.04)
        action=compiled['emitted_H40'].copy();action[:,9]=compiled['emitted_width_m']/MECHANICAL_TRAVEL
        require_working_target(action[:,9]);assert np.array_equal(action[:,:9],hold[:,:9])
        intent=dict(query=i,start=start,sequence=128+i,previous_consumed_width_m=previous,
            actual_API=snapshot,raw_goal_H40=raw.tolist(),compiled_policy_H40=compiled['emitted_H40'].tolist(),
            native_contract_H40=action.tolist(),consumed_target_width_m=float(compiled['emitted_width_m'][0]))
        write(adapter.output/('GOVERNOR_QUERY_%02d_INTENT.json'%i),intent)
        install(adapter,action,base)
        sample,_=consume(adapter,action,sequence=128+i)
        maximum_finger_excursion=np.maximum(maximum_finger_excursion,abs(np.asarray(sample['finger_q'])-initial))
        assert adapter.observe()['step']==start+25
        actual_row=json.loads((adapter.output/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()[-1])
        assert actual_row['native_end_step']==start+25 and actual_row['gripper_command']['sequence']==128+i
        governor_rows.append(dict(query=i,consumed_sequence=128+i,start=start,end=start+25,
            intent_SHA256=sha(adapter.output/('GOVERNOR_QUERY_%02d_INTENT.json'%i))))
    write(adapter.output/'GOVERNOR20_CONSUMED.json',dict(rows=governor_rows,all20_actual_atoms_consumed=True,
        actual_measured_peak_finger_excursion_m=maximum_finger_excursion.tolist()))
'''

AUDIT='''def audit(spec,out):
    result=audit_qualified_N1(spec,out)
    fmt=struct.Struct('<8sIIQdQ4d2QII');records=list(fmt.iter_unpack((out/'GQ_REFERENCE.private.bin').read_bytes()))
    post={r[3]:r for r in records if r[1]==1};maximum=0.
    consumed=read(out/'GOVERNOR20_CONSUMED.json');assert len(consumed['rows'])==20
    for i in range(20):
        row=read(out/('GOVERNOR_QUERY_%02d_INTENT.json'%i));start=5703+25*i
        assert row['start']==start and row['sequence']==128+i
        actual=post[start];assert row['actual_API']['sequence']==actual[10]==127+i
        assert row['actual_API']['internal_left_right_m']==list(actual[6:8])
        state=np.asarray(actual[6:8]);target=row['consumed_target_width_m']
        for tick in range(start+1,start+26):
            state=state+np.clip(target-state,-.04*.002,.04*.002)
            measured_api=post[tick];assert measured_api[10]==128+i
            error=float(np.max(abs(state-np.asarray(measured_api[6:8]))));maximum=max(maximum,error)
            assert error<1e-12
    result.update(status='G40_GOVERNOR20_REAL_API_AND_BAD_PACKET_STOP_QUALIFIED_ONLY',
        actual_Governor_queries=20,actual_control_atoms=20,maximum_internal_slew_reference_error_m=maximum,
        no_TTL_contact_or_Teacher_Student_task_qualification=True)
    return result


'''


def run(root,commit,helpers):
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    request=root/'GQ/GQ_G40_GOVERNOR_FIRST_NATIVE_REQUEST.json'
    req=json.loads(request.read_bytes());assert not req['actual_grant']
    old=json.loads((root/'F6_GQ_N1_NATIVE_03/EXECUTION_SPEC.json').read_bytes())
    out=root/'GQ/GOVERNOR_NATIVE_OVERLAY_03';assert not out.exists();out.mkdir(mode=0o700)
    source=out/'source';shutil.copytree(old['source_root'],source,copy_function=os.link,
        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    body=source/'scripts/sla/gq_stop_native.py';text=body.read_text()
    text=text.replace("SCOPE='SLA_F6_GQ_N1_READ_API_SINGLE'",'SCOPE='+repr(SCOPE))
    text=text.replace("PLAN='39b1b03d612d3d1411c63e0c833afd97f5785a74'",'PLAN='+repr(PLAN))
    begin,end=text.index('def validate(spec):'),text.index('def allow_fault_boundary(')
    text=text[:begin]+VALIDATE+text[end:]
    begin=text.index('    for i in range(20):',text.index('def execute_episode('))
    end=text.index('    before=adapter.observe();assert before[\'step\']==6203',begin)
    text=text[:begin]+LOOP+text[end:]
    old_motion="assert np.all(abs(finger-initial)>=.0005)and np.all(abs(velocity)>=.001)"
    assert text.count(old_motion)==1
    text=text.replace(old_motion,"assert np.all(maximum_finger_excursion>=.0005)and np.all(abs(velocity)>=.001)")
    text=text.replace('def audit(spec,out):','def audit_qualified_N1(spec,out):')
    text=text.replace('def run_case(path,lock_fd):',AUDIT+'def run_case(path,lock_fd):')
    at=text.index('def cpu_check(path):')
    text=text[:at]+text[at:].replace('spec=read(path);validate(spec)','spec=read(path);validate(spec,cpu_only=True)')
    # Only the nonphysical CPU route permits an unallocated request.
    assert text.count('cpu_only=True')==1
    compile(text,str(body),'exec');body.unlink();body.write_text(text)
    closure=dict(old['source_files']);closure['scripts/sla/gq_stop_native.py']=sha(body)
    for name in ['gq_reference_governor.py','gq_live_reference_snapshot.py']:
        p=source/'scripts/sla'/name
        if p.exists():p.unlink()
        shutil.copyfile(helpers/name,p);closure[str(p.relative_to(source))]=sha(p)
    boot=source/'scripts/wm02/v6_bootstrap.py';text=boot.read_text()
    anchor='    if not (d4 or e0 or followup or scale or adaptation or core_hopper_expert or f6_n1)'
    assert text.count(anchor)==1
    flag="    f6_gov = (spec['plan_commit'] == "+repr(PLAN)+" and spec['scope'] == "+repr(SCOPE)+" and operation in ('--core-hopper-collection', '--gq-gov-entry-cpu'))\n"
    text=text.replace(anchor,flag+anchor.replace('or f6_n1)','or f6_n1 or f6_gov)'))
    marker='    registered(spec,path)'
    assert text.count(marker)==1
    route="    if f6_gov and operation == '--gq-gov-entry-cpu':\n        from scripts.sla.gq_stop_native import cpu_check\n        raise SystemExit(cpu_check(spec['gq_templates'][0]))\n"
    text=text.replace(marker,route+marker+"\n    if f6_gov:\n        from scripts.sla.gq_stop_native import run_parent\n        raise SystemExit(run_parent(path))")
    compile(text,str(boot),'exec');boot.unlink();boot.write_text(text);closure[str(boot.relative_to(source))]=sha(boot)
    runtime=root/'GQ_GOVERNOR_PREPARED_03';assert not runtime.exists()
    runtime.mkdir(mode=0o700);(runtime/'cases').mkdir();(runtime/'templates').mkdir()
    oldruntime=old['registered_root'];oldsource=old['source_root']
    def rebind(v):
        if isinstance(v,str):return v.replace(oldsource,str(source)).replace(oldruntime,str(runtime))
        if isinstance(v,dict):return {rebind(k):rebind(x)for k,x in v.items()}
        if isinstance(v,list):return [rebind(x)for x in v]
        return v
    template=rebind(json.loads(Path(old['gq_templates'][0]).read_bytes()))
    case=runtime/'cases'/'GQ-G40-GOVERNOR-API-01';oldcard='GQ-F6-G40-READAPI-STOP-01'
    def rename(v):
        if isinstance(v,str):return v.replace(oldcard,case.name)
        if isinstance(v,dict):return {k:rename(x)for k,x in v.items()}
        if isinstance(v,list):return [rename(x)for x in v]
        return v
    template=rename(template);deadline=min(1796445712,time.time()+4200)
    seal=hashlib.sha256(json.dumps(closure,sort_keys=True).encode()).hexdigest()
    for spec in [template]:
        spec.update(source_sha=commit,source_root=str(source),source_files=closure,source_seal=seal,
            scope=SCOPE,role=SCOPE,registry_scope=SCOPE,plan_commit=PLAN,goal_plan_sha=PLAN,
            gq_governor_request=dict(path=str(request),sha256=sha(request)),gq_actual_authority=None,
            deadline_epoch=deadline,campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline)
    path=runtime/'templates'/('GQ-G40-GOVERNOR-API-01.json');path.write_text(json.dumps(template,indent=2)+'\n')
    parent=rebind(old);parent.update(source_sha=commit,source_root=str(source),source_files=closure,source_seal=seal,
        scope=SCOPE,role=SCOPE,registry_scope=SCOPE,plan_commit=PLAN,goal_plan_sha=PLAN,
        gq_governor_request=dict(path=str(request),sha256=sha(request)),gq_actual_authority=None,
        gq_templates=[str(path)],deadline_epoch=deadline,campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline)
    parentpath=out/'PARENT_UNREGISTERED.json';parentpath.write_text(json.dumps(parent,indent=2)+'\n')
    env=dict(os.environ,**parent['native_environment'])
    result=subprocess.run([parent['python'],'-B',str(boot),'--gq-gov-entry-cpu',str(parentpath)],cwd=source,
        env=env,capture_output=True,text=True,timeout=180)
    (out/'FULL_BOOTSTRAP_CPU.log').write_text(result.stdout+result.stderr);assert result.returncode==0,result.stderr
    # Independently verify the actual native validator still refuses absent authority.
    code="from scripts.sla.gq_stop_native import validate,read;validate(read("+repr(str(path))+"))"
    rejected=subprocess.run([parent['python'],'-B','-c',code],cwd=source,env=env,capture_output=True,text=True,timeout=30)
    assert rejected.returncode!=0 and 'EXPLICIT_GOVERNOR_SINGLE_CARD_ALLOCATION_REQUIRED'in rejected.stderr
    assert not(runtime/'EXECUTION_SPEC.json').exists()
    actual=dict(status='G40_GOVERNOR_FULL_UNREGISTERED_BOOTSTRAP_CPU_PASS_NATIVE_AUTHORITY_ABSENCE_REFUSED',
        request_SHA256=sha(request),source_seal=seal,source_preparation_commit=commit,
        bootstrap_SHA256=sha(boot),native_body_SHA256=sha(body),original_driver_observer_unchanged=True,
        exact20_real_query_loop_prepared=True,strict_native_authority_gate_rejects_missing_allocation=True,
        registration_or_new_lease_not_issued=True,new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0)
    (out/'ACTUAL.json').write_text(json.dumps(actual,indent=2)+'\n');print(json.dumps(actual))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');p.add_argument('helpers',type=Path);a=p.parse_args();run(a.root,a.commit,a.helpers)
