"""Seal a cold two-card GQ overlay; reuse the existing registry and launcher."""
import argparse,copy,errno,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
from gq_stop_native import SCOPE,PLAN,read,sha,pin,read_pin


def copied(source,target):
    try:os.link(source,target)
    except OSError as exc:
        if exc.errno!=errno.EXDEV:raise
        shutil.copyfile(source,target)


def write(path,value):
    from scripts.pi0292.durable import write as existing
    existing(path,value)


def edit(path,replacements):
    assert not path.is_symlink();text=path.read_text()
    for before,after in replacements:
        assert text.count(before)==1,(path,before,text.count(before));text=text.replace(before,after)
    compile(text,str(path),'exec');path.unlink();path.write_text(text)


def stage(root,code_sha,payload):
    assert os.getuid()==2009 and len(code_sha)==40
    auth=root/'GQ/GQ_STOP_FULL_ENTRY_USER_ALLOCATION_ACTUAL.json';authority=read(auth)
    assert authority['actual_grant']and authority['cards']==['GQ-STOP-G40_STOP_LATCH-03','GQ-STOP-G60_STOP_LATCH-03']
    proposal=root/'GQ/GQ_STOP_FULL_ENTRY_SUCCESSOR_REGISTRY.json';successor=read(proposal)
    assert sha(proposal)==authority['proposal_registry_SHA256']
    assert successor['starts_requested']==2 and successor['total_actual_tick_cap_requested']==12408
    original_registry=read(root/'GQ/STOP_CARD_PREPARATION_01/REGISTRY.json')
    assert original_registry['static_geometry_pass']
    registry=dict(original_registry,cards=[dict(a,id=b['id'])for a,b in zip(original_registry['cards'],successor['cards'],strict=True)])
    base=root/'F3_TEACHER_OVERLAY_R5';config=read(base/'CONFIG.json');oldsource=Path(config['source_root'])
    closure=read_pin(config['source_members'])
    for name,digest in closure.items():assert sha(oldsource/name)==digest,('TRUSTED_PARENT_SOURCE_CHANGED',name)
    predecessor=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases/V92-DEV-F1-0-TEACHER/EXECUTION_SPEC.json')
    oldspec=read(predecessor)
    for name,digest in oldspec['frozen_files'].items():assert sha(name)==digest
    previous=read(root/'GQ/GQ_STOP_NATIVE03_TERMINAL_ACTUAL.json')
    assert previous['actual_native_starts']==1 and previous['actual_integrations']==6203 and previous['G60_unstarted']
    assert previous['cumulative_GQ_actual_ticks']==8706
    assert read(root/'GQ_STOP_NATIVE_03/control/LEASE.json')['status']=='CLOSED'
    waveform=read(root/'GQ/STOP_WAVEFORM_CPU_R2/ACTUAL.json')
    assert waveform['normal_hold_and_all20_H40_grids_admitted']and waveform['all_first_seams_checked']
    clock_proof=read(root/'GQ/FAULT_GRANT_FULL_ENTRY_CPU_01/ACTUAL.json')
    assert clock_proof['new_registered_single_fault_grant_accepted_once']and clock_proof['unchanged_original_reference_check_proves_full25_ticks_not_one']
    output=root/'GQ/STOP_NATIVE_OVERLAY_04';assert not output.exists();output.mkdir(mode=0o700)
    source=output/'source';shutil.copytree(oldsource,source,copy_function=copied,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('gq_stop_native.py','gq_step_trace.py'):
        target=source/'scripts/sla'/name
        if target.exists():target.unlink()
        shutil.copyfile(payload/name,target);closure[str(target.relative_to(source))]=sha(target)
    target=source/'src/go2arx5_vla/world_model/target_sequential.py'
    edit(target,[('    trace_output=Path(live_output or output)',
        '    if spec.get("gq_step_observer"):\n'
        '        from scripts.sla.gq_stop_native import SCOPE,sha\n'
        '        if spec.get("scope")!=SCOPE or sha(spec["gq_step_observer"])!=spec["frozen_files"].get(spec["gq_step_observer"]):\n'
        '            raise PermissionError("EXACT_GQ_READ_ONLY_OBSERVER_BINDING")\n'
        '        order=("gq_step_observer",*order)\n'
        '    trace_output=Path(live_output or output)'),
        ('        if ticks not in allowed or ticks>self.spec[\'max_ticks\']:raise PermissionError(\'EXACT_REGISTERED_NATIVE_PAUSE_REQUIRED\')',
        '        gq_fault_grant=False\n'
        '        if self.spec.get("gq_card_id"):\n'
        '            from scripts.sla.gq_stop_native import allow_fault_boundary\n'
        '            gq_fault_grant=allow_fault_boundary(self,ticks)\n'
        '            if gq_fault_grant:allowed.add(ticks)\n'
        '        if ticks not in allowed or ticks>self.spec[\'max_ticks\']:raise PermissionError(\'EXACT_REGISTERED_NATIVE_PAUSE_REQUIRED\')'),
        ("packet=self.observe();require_live_window(self.active_reference['source_mpc_s'],packet['time_s'],ticks-packet['step'])",
         "packet=self.observe();require_live_window(self.active_reference['source_mpc_s'],packet['time_s'],25 if gq_fault_grant else ticks-packet['step'])")])
    closure[str(target.relative_to(source))]=sha(target)
    assert sha(target)==clock_proof['prepared_new_source_SHA256'],'RUNTIME_ADVANCE_CODE_MUST_MATCH_COMPLETE_CPU_REHEARSAL'
    source_members=output/'SOURCE_MEMBERS.json';write(source_members,closure)
    runtime=root/'GQ_STOP_NATIVE_04';assert not runtime.exists()
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(runtime);(runtime/'templates').mkdir();(runtime/'cases').mkdir()
    driver_proof=root/'GQ/STOP_LATCH_PREPARATION_02/ACTUAL.json'
    observer_proof=root/'GQ/STEP_OBSERVER_CPU_03/ACTUAL.json';observer=read(observer_proof)
    assert observer['pre_step_driver_fault_ctrl_and_state_unchanged']
    observation_library=observer_proof.parent/'gq_step_observer.so'
    runtime_contract=output/'RUNTIME_CONTRACT.json'
    write(runtime_contract,dict(actual_authority=pin(auth),approved_proposal=pin(proposal),
        driver_revision_CPU=pin(driver_proof),observer_CPU=pin(observer_proof),
        engineering_revision='BOTH_FINGERS_PREVALIDATED_BEFORE_PACKET_OR_MOTOR_WRITE; READ_ONLY_STEP_OBSERVER',
        waveform_revision='ORIGINAL_CANONICAL_WORKING_OPEN_CONSTANT; OLD2503_NEGATIVE_RETAINED',
        fault_clock_revision='ACTUAL_ONE_TICK_GRANT_WITH_UNCHANGED_FULL25_REFERENCE_FRESHNESS_CPU_PROOF',
        full_actual_advance_CPU=pin(root/'GQ/FAULT_GRANT_FULL_ENTRY_CPU_01/ACTUAL.json'),
        unchanged_physical_starts2_ticks12408_and_fault_waveform=True,no_native_outcomes_seen=True))
    templates=[];epoch=time.time();deadline=min(1796445712,epoch+4260)
    for card in registry['cards']:
        variant=card['variant'];name=card['id'];case_root=runtime/'cases'/name
        driver=driver_proof.parent/variant/'task_actuation.so'
        spec=copy.deepcopy(oldspec)
        env=dict(spec['native_environment']);env.update(PYTHONPATH=f'{source}:{source}/src:'+env['PYTHONPATH'],
            TMPDIR=str(case_root/'tmp'),XDG_CACHE_HOME=str(case_root/'cache'),ROS_LOG_DIR=str(case_root/'logs/ros'),
            GQ_STEP_TRACE=str(case_root/'native-01/GQ_STEPS.private.bin'),GQ_SIGNAL_IDENTITY=str(case_root/'native-01/GQ_SIGNAL.private.tsv'))
        spec.update(source_sha=code_sha,source_root=str(source),source_files=closure,
            source_seal=hashlib.sha256(json.dumps(closure,sort_keys=True).encode()).hexdigest(),
            registry_scope=SCOPE,scope=SCOPE,role=SCOPE,sim_only_role='GQ_STOP',plan_commit=PLAN,goal_plan_sha=PLAN,
            plan_name='GQ_STOP_TWO_EXPLICITLY_ALLOCATED_TECHNICAL_CARDS',
            registered_root=str(case_root),campaign_root=str(runtime),mobile_group=str(runtime),
            unattended_control=str(runtime/'control'),collection_root=str(runtime/'technical-records'),
            gq_card_id=name,gq_variant=variant,gq_actual_authority=pin(auth),gq_runtime_contract=pin(runtime_contract),
            gq_driver_CPU=pin(driver_proof),gq_observer_CPU=pin(observer_proof),gq_step_observer=str(observation_library),
            outer_library=str(driver),max_ticks=6204,new_physical_requests_budget=1,new_model_generations_budget=0,
            new_optimizer_updates_budget=0,new_training_visits_budget=0,policy_queries=0,expert_training_eligible=False,
            collection_split='GQ_STOP_TECHNICAL_NOT_TRAIN',mobile_experiment_version='GQ_STOP_NATIVE_V1',
            panel_entry_id=name,task_instruction_id='HOLD-blue',automatic_retry=False,
            sim_only_project_authorization=pin(auth),native_environment=env,
            deadline_epoch=deadline,campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline,
            wall_limit_s=1920,logs=str(case_root/'logs'),tmp=str(case_root/'tmp'),cache=str(case_root/'cache'),data=str(case_root/'data'))
        spec['frozen_files'][str(driver)]=sha(driver);spec['frozen_files'][str(observation_library)]=sha(observation_library)
        spec['stage_identity_sha256']=hashlib.sha256(json.dumps(dict(card=card,revision=pin(runtime_contract),source=code_sha),sort_keys=True).encode()).hexdigest()
        path=runtime/'templates'/(name+'.json');write(path,spec);templates.append(str(path))
        p=subprocess.run([spec['python'],'-B',str(source/'scripts/sla/gq_stop_native.py'),'--cpu',str(path)],
            cwd=source,env=dict(os.environ,**env),capture_output=True,text=True,timeout=180)
        (runtime/'templates'/(name+'.CPU.log')).write_text(p.stdout+p.stderr);assert p.returncode==0,p.stderr
    parent=dict(oldspec,source_sha=code_sha,source_root=str(source),source_files=closure,
        source_seal=hashlib.sha256(json.dumps(closure,sort_keys=True).encode()).hexdigest(),
        registry_scope=SCOPE,scope=SCOPE,role=SCOPE,plan_commit=PLAN,goal_plan_sha=PLAN,
        registered_root=str(runtime),campaign_root=str(runtime),mobile_group=str(runtime),
        gq_templates=templates,gq_actual_authority=pin(auth),gq_runtime_contract=pin(runtime_contract),
        deadline_epoch=deadline,campaign_deadline_epoch=deadline,wall_limit_s=4260,
        new_physical_requests_budget=2,new_model_generations_budget=0,new_optimizer_updates_budget=0,new_training_visits_budget=0,
        logs=str(runtime/'logs'),tmp=str(runtime/'tmp'),cache=str(runtime/'cache'),data=str(runtime/'data'))
    parent['native_environment']=dict(oldspec['native_environment'],PYTHONPATH=f'{source}:{source}/src:'+oldspec['native_environment']['PYTHONPATH'])
    prepared=output/'PARENT_UNREGISTERED.json';write(prepared,parent)
    write(output/'CPU_ACTUAL.json',dict(status='GQ_TWO_CARD_COLD_ENTRY_CPU_PREFLIGHT_PASS_NOT_DISPATCHED',
        source_sha=code_sha,source_members=pin(source_members),runtime_contract=pin(runtime_contract),
        parent_template=pin(prepared),new_role=SCOPE,native_requests=0,physics_ticks=0,optimizer_updates=0,model_calls=0,
        allocated_starts=2,allocated_tick_cap=12408,original_F4_and_G40_unchanged=True))
    print(output/'CPU_ACTUAL.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('code_sha');p.add_argument('payload',type=Path)
    stage(**vars(p.parse_args()))
