"""Bind the six locked V92 M_FREE DEV scenes to the qualified Teacher service.

Only scene/reset/QUAL-role/allocation metadata are changed in a private source
overlay. The existing case planner, original executor, safety, score, Journal
and world lock remain owners. No training-data admission or model calls.
"""
import argparse,copy,errno,json,os,shutil,subprocess,time
from pathlib import Path
from v91_runtime_audit import WORK,sha,write

PLAN='3af4c69f74f1e907bc520fc32655918d72cfdd48'
DEADLINE=1796445712
TICKS=35703 # The actual original HOLD contract;50703 was only an outer allowance.

HOOK=r'''"""Exact V92 six DEV Teacher-evaluation membership; no TRAIN admission."""
import hashlib,json,shutil
from pathlib import Path
PLAN='3af4c69f74f1e907bc520fc32655918d72cfdd48'
def read(path):return json.loads(Path(path).read_bytes())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(population,binding):
    p=Path(binding['path']);assert digest(p)==binding['sha256'];r=read(p)
    root=Path(__file__).resolve().parents[2]
    assert p.resolve()==(root.parent/'ROSTER.json').resolve()
    assert r['plan']==PLAN and r['purpose']=='TEACHER_EVAL_ONLY_NO_NEW_TRAIN'
    assert r['native_request_cap']==6 and r['native_tick_cap']==214218
    assert population==read(root.parent/'POPULATION.json')and digest(root.parent/'POPULATION.json')==r['population_sha256']
    selected=population['conditions']['QUAL'];assert len(selected)==6
    assert[(x['id'],x['family'],x['scene_seed'])for x in selected]==[tuple(x)for x in r['fixed_id_family_reset']]
    assert all(x['split']=='QUAL'and x['instruction']=='HOLD-blue'and x['native_max_ticks']==35703 and x['max_queries_or_generations']==120 for x in selected)
    assert {x['id']:x['scene']['sha256']for x in population['clusters']}==r['scene_SHA']
    return selected
def capacity(root):
    c=read(Path(__file__).resolve().parents[2]/'V92_TEACHER_CAPACITY.json')
    memory=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024
    return memory>=13*1024**3 and shutil.disk_usage(root).free>c['upcoming_writes_bytes']
'''

def ref(path):return dict(path=str(path),sha256=sha(path))

def copied(source,target):
    try:os.link(source,target)
    except OSError as exc:
        if exc.errno!=errno.EXDEV:raise
        shutil.copyfile(source,target)

def edit(path,edits):
    assert not path.is_symlink();text=path.read_text()
    for before,after in edits:
        assert text.count(before)==1,(path.name,before,text.count(before))
        text=text.replace(before,after)
    compile(text,str(path),'exec');path.unlink();path.write_text(text)

def stage(root,code_commit,attempt='01'):
    assert attempt in('01','R3','R4','R5')
    assert os.getuid()==2009 and len(code_commit)==40 and time.time()+2160<DEADLINE
    prior=WORK/'MOBILE-TRAIN-OVERLAY-01';config=json.loads((prior/'CONFIG.json').read_bytes())
    assert config['source_sha']=='fd3bff356da39ab2e617527869031c8057d04119'
    oldsource=Path(config['source_root']);members_path=Path(config['source_members']['path'])
    assert sha(members_path)==config['source_members']['sha256']
    members=json.loads(members_path.read_bytes())
    for name,value in members.items():assert sha(oldsource/name)==value,(name,'PRIOR_SOURCE_CHANGED')
    roster=root/'F0/PACKAGE/EVALUATION_ROSTER.json';locked=json.loads(roster.read_bytes())
    assert locked['plan']==PLAN and len(locked['DEV'])==6 and locked['teacher_max']==6
    nativeprep=json.loads((root/'F3_NATIVE_PREPARATION.json').read_bytes())
    for item in nativeprep['current_frozen_files']:
        assert sha(Path(item['path']))==item['current_sha256']
    oldpop=json.loads(Path(config['population']['path']).read_bytes())
    assert sha(Path(config['population']['path']))==config['population']['sha256']
    protected=json.loads((WORK/'v63-place-core-code-01/PROTECTED_POPULATION.json').read_bytes())
    clusters={c['id']:c for c in protected['clusters']};newclusters=[];conditions=[]
    for row in locked['DEV']:
        c=copy.deepcopy(clusters[row['original_population_id']])
        assert c['scene']==row['scene']and c['family']==row['family']and sha(Path(c['scene']['path']))==c['scene']['sha256']
        name=row['id']+'-TEACHER';c.update(id=name,split='QUAL',stage='QUAL',reset=row['reset'],scene_seed=row['reset'])
        # This qualified production capsule contains two F1 blue rows only.
        # Row fields are the generic HOLD contract; family-specific dynamics,
        # direction and runtime template come from the exact protected cluster
        # and the original two-family interface, rather than a fabricated row.
        template=next(r for r in oldpop['conditions']['TRAIN']if r['instruction']=='HOLD-blue')
        condition=dict(template,id=name,condition_id=name,split='QUAL',role='teacher_evaluation',family=row['family'],
            scene_family=name,cluster=name,reset=row['reset'],reset_seed=row['reset'],scene_seed=row['reset'],
            native_max_ticks=TICKS,max_queries_or_generations=120)
        newclusters.append(c);conditions.append(condition)
    destination=root/('F3_TEACHER_OVERLAY'if attempt=='01'else'F3_TEACHER_OVERLAY_'+attempt);destination.mkdir(mode=0o700)
    source=destination/'source';shutil.copytree(oldsource,source,copy_function=copied,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    scripts=source/'scripts/sla'
    edit(scripts/'core_hopper_expert.py',[("PLAN = '171b5bedb290258954aac140157743e92e3b152e'",f'PLAN = {PLAN!r}'),
        ("AUTHORITY = 'CURRENT_USER_SLA_CORE_HOPPER_PARALLEL_V1'","AUTHORITY = 'EXPLICIT_V92_PRIOR_TEACHER20_ALLOCATION_DEV6_ONLY'"),
        ('(2, 71406) if binding else','(6, 214218) if binding else')])
    edit(scripts/'core_hopper_register.py',[("limit=min(end,time.time()+4500)","limit=min(end,time.time()+6*2160+600)")])
    bootstrap=source/'scripts/wm02/v6_bootstrap.py'
    edit(bootstrap,[("    core_hopper_expert = (spec['plan_commit'] == '171b5bedb290258954aac140157743e92e3b152e'",
        f"    core_hopper_expert = (spec['plan_commit'] in ('171b5bedb290258954aac140157743e92e3b152e',{PLAN!r})")])
    # Preserve every STOP/failed condition in the record, close this finite
    # qualification panel before launching another scene after a hard STOP.
    edit(scripts/'core_hopper_collection.py',[("or (outcome['hard_STOP'] and rec['post_STOP_ticks'] != 0) or outcome['technical_failure']):",
        "or outcome['hard_STOP'] or outcome['technical_failure']):")])
    module=scripts/'v62_mobile_qualification.py';assert not module.is_symlink();module.unlink();module.write_text(HOOK)
    pop=destination/'POPULATION.json';write(pop,dict(plan=PLAN,purpose='LOCKED_DEV_TEACHER_QUAL_ONLY',clusters=newclusters,conditions=dict(QUAL=conditions)))
    prior_case=WORK/'MOBILE-TRAIN-01/cases/EF5_T_MOBILE_01'
    previous_bytes=sum(p.stat().st_size for p in prior_case.rglob('*')if p.is_file())
    upcoming=2*len(conditions)*previous_bytes+8*1024**3
    assert shutil.disk_usage(WORK).free>upcoming and WORK.stat().st_uid==2009
    write(source/'V92_TEACHER_CAPACITY.json',dict(previous_measured_case_bytes=previous_bytes,upcoming_writes_bytes=upcoming,
        trace_and_RGB_factor=12,extra_buffer_bytes=8*1024**3,minimum_host_available_bytes=13*1024**3))
    registry=destination/'ROSTER.json';write(registry,dict(plan=PLAN,purpose='TEACHER_EVAL_ONLY_NO_NEW_TRAIN',native_request_cap=6,
        native_tick_cap=6*TICKS,population_sha256=sha(pop),source_DEV_roster=ref(roster),
        fixed_id_family_reset=[(r['id'],r['family'],r['reset'])for r in conditions],scene_SHA={c['id']:c['scene']['sha256']for c in newclusters}))
    mount=json.loads(Path(config['mount']['path']).read_bytes());assert mount['deadline_epoch']==DEADLINE and mount['T0_epoch']+14*86400==DEADLINE
    mount['plan']=PLAN;write(destination/'MOUNT.json',mount)
    for p in (scripts/'core_hopper_expert.py',scripts/'core_hopper_register.py',scripts/'core_hopper_collection.py',bootstrap,module,source/'V92_TEACHER_CAPACITY.json'):
        members[str(p.relative_to(source))]=sha(p)
    write(destination/'SOURCE_MEMBERS.json',members)
    live=WORK/('V92-DEV-TEACHER-NATIVE-02'if attempt=='R5'else'V92-DEV-TEACHER-NATIVE-01')
    if attempt=='R5':
        previous=WORK/'V92-DEV-TEACHER-NATIVE-01'
        assert json.loads((previous/'control/LEASE.json').read_bytes())['status']=='CLOSED'
        assert json.loads((previous/'RECONCILIATION_ACTUAL.json').read_bytes())['physical_requests']==0
    new=dict(config,root=str(live),source_root=str(source),source_sha=code_commit,mount=ref(destination/'MOUNT.json'),
        source_members=ref(destination/'SOURCE_MEMBERS.json'),population=ref(pop),v62_mobile_qualification=ref(registry))
    write(destination/'CONFIG.json',new)
    import sys
    sys.path[:0]=[str(source),str(source/'src')]
    from scripts.sla.core_hopper_register import prepare
    prepare(dict(new,root=str(WORK/('V92-DEV-TEACHER-CPU-'+attempt))),execute=False)
    write(destination/'CPU_ACTUAL.json',dict(status='FIXED6_ORIGINAL_TEACHER_SERVICE_CPU_PREFLIGHT_PASS_NOT_NATIVE',
        plan=PLAN,source_commit=code_commit,original_source_members_sha256=config['source_members']['sha256'],
        config=ref(destination/'CONFIG.json'),fixed_roster=ref(roster),six_QUAL_evaluations=True,TRAIN_admission=False,
        original_HOLD_tick_cap=35703,original_HOLD_queries=120,original_all_card_limits_unchanged=True,
        previous_outer_budget50703_not_actual_HOLD_contract=True,
        prior_CPU_failures_no_native=[dict(attempt='R1',reason='QUALIFIED_PRODUCTION_CAPSULE_HAS_F1_BLUE_ROWS_ONLY'),
            dict(attempt='R2',reason='PREPARATION_OUTER50703_MISMATCHED_ORIGINAL_HOLD35703'),
            dict(attempt='R3',reason='ORIGINAL_NATIVE_SCOPE_CORRECTLY_REJECTED_HOLD_EXTENSION; ORIGINAL_SCOPE_UNCHANGED')],
        new_model_calls=0,new_optimizer_updates=0,new_native_attempts=0,new_physics_ticks=0,
        pending=['FRESH_SITE_WORLD_LEASE_AND_LIVE_RESOURCES','EXPLICIT_ACTUAL_SERVICE_DISPATCH_READBACK']))
    print(destination/'CPU_ACTUAL.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('code_commit');p.add_argument('--attempt',default='01',choices=('01','R3','R4','R5'));stage(**vars(p.parse_args()))
