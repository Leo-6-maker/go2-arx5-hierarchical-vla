"""Prospectively seal real TRAIN replay groups before evaluating T1."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,v):
    with Path(p).open('x')as f:json.dump(v,f,indent=2);f.write('\n')


def run(root):
    out=root/'V99/CPU_REPLAY_01'
    assert not out.exists()or not any(out.iterdir())
    out.mkdir(parents=True,mode=0o700,exist_ok=True)
    meta=read(root/'V98/EXECUTION_REPLAY_01/PUBLIC_ACTUAL.json')['episodes']
    details=read(root/'V98/EXECUTION_REPLAY_01/FORECAST_ROWS.private.json')
    cases={e['id']:Path(e['case'])for e in details}
    protected=set(read(root/'V98/WM_E_TASK_01/PRESPEC_BEFORE_RESULTS.json')['protected_scenes'])
    eligible=[e for e in meta if e['scene_SHA256']not in protected]
    dev_scene='ccd1854c196f';rows=[]
    for e in eligible:
        if e['kind']!='NATURAL':continue
        case=cases[e['id']];native=case/'native-01';candidates=[]
        for p in sorted((native/'g7-queries').glob('*/INPUT_META.private.json')):
            i=int(p.parent.name)
            if i==0:continue
            previous=p.parent.parent/f'{i-1:04d}'/'QUERY_ACTUAL.private.json'
            if not previous.exists():continue
            a=read(previous);m=read(p)
            if a.get('full_P10')and a.get('confirmed_atoms')==10 and a['terminal_native_step']==m['native_step']:
                candidates.append(i)
        assert len(candidates)>=4
        chosen=[candidates[int(f*(len(candidates)-1))]for f in [0,1/3,2/3,1]]
        assert len(set(chosen))==4
        rows.append(dict(id=e['id'],kind='STUDENT',family=e['family'],scene=e['scene_SHA256'],
            split='DEVELOPMENT'if e['scene_SHA256'].startswith(dev_scene)else'AUDIT',
            case=str(case),spec=ref(case/'EXECUTION_SPEC.json'),result=ref(case/'RESULT.private.json'),queries=chosen))
    selected_teacher=[('MEV1-TRAIN-F1-NEAR_NEG-01-HOLD-blue','DEVELOPMENT'),
        ('CHV1-TRAIN-F2-HOLD-blue-00','DEVELOPMENT'),
        ('CHV1-TRAIN-F1-HOLD-blue-02','AUDIT'),('CHV1-TRAIN-F2-HOLD-blue-02','AUDIT')]
    byid={e['id']:e for e in eligible}
    for name,split in selected_teacher:
        e=byid[name];case=cases[name];q=read(case/'native-01/LIVE_DATA/QUERIES.private.json')
        phases=[];chosen=[]
        for row in q:
            if row['query']>0 and row['actual_elapsed_prefix_ticks']==250 and row['partial_interval_ticks']==0 and row['phase']not in phases:
                phases.append(row['phase']);chosen.append(row['query'])
        rows.append(dict(id=name,kind='TEACHER_CONTINUOUS',family=e['family'],scene=e['scene_SHA256'],split=split,
            case=str(case),spec=ref(case/'EXECUTION_SPEC.json'),result=ref(case/'RESULT.private.json'),queries=chosen))
    for folder,cid in [('V97/D9_ENTRY_02','V97_D9_F1_FIT_01'),('V98/D9_ENTRY_01','V97_D9_F1_CLOCK_SUCCESSOR_01')]:
        case=root/folder/cid;spec=read(case/'EXECUTION_SPEC.json')
        rows.append(dict(id=cid,kind='ACTUAL_FAILED_HANDOFF',family='F1',scene=sha(spec['model_path']),split='KNOWN_REGRESSION',
            case=str(case),spec=ref(case/'EXECUTION_SPEC.json'),result=ref(case/'RESULT.private.json'),queries=[3]))
    scenes={k:{r['scene']for r in rows if r['split']==k}for k in ['DEVELOPMENT','AUDIT','KNOWN_REGRESSION']}
    assert not(scenes['DEVELOPMENT']&scenes['AUDIT']or scenes['AUDIT']&scenes['KNOWN_REGRESSION']or scenes['DEVELOPMENT']&scenes['KNOWN_REGRESSION'])
    assert len(rows)==12 and sum(r['kind']=='STUDENT'for r in rows)==6
    assert not protected&(scenes['DEVELOPMENT']|scenes['AUDIT'])
    write(out/'REPLAY_REGISTRY.private.json',rows)
    v=dict(schema='V99_FIXED_PRE_RESULT_RECOVERABILITY_PROTOCOL',epoch=time.time(),base_commit='431671697f90e2c71cb9fa0d22afaca750d854e4',
        actual_user_scope='V9.9 CPU-only recoverability and feasible handoff',registry=ref(out/'REPLAY_REGISTRY.private.json'),
        public_rows=[{k:v for k,v in r.items()if k not in ['case','spec','result']}for r in rows],
        fixed_student_selection='four structurally complete real boundaries at floor([0,1/3,2/3,1]*(N-1))',
        fixed_teacher_selection='first complete noninitial query in each recorded phase',
        split='whole scene; known failures regression only; developer/audit both within prior TRAIN, not formal DEV/TEST',
        protected_scenes_excluded_from_development_and_audit=True,
        known_D9_regressions_explicitly_requested_not_protected_episode_records=True,
        T0='exact last two interval finite differences, z=v+tau*a; native NumPy rotation backend',
        T1=dict(window_velocities=5,preserve_actual_last_interval_velocity=True,preserve_actual_last_interval_angular_velocity=True,
            acceleration_estimate='least squares past five interval velocities constrained to current last-interval velocity',
            objective='closest inner state to v+tau*a_LS within original command-radius ball and acceleration-radius ball about preserved velocity',
            inner_translation_radius_m_s=.0075,inner_angular_radius_rad_s=.02,
            original_acceleration_m_s2=.25,original_angular_acceleration_rad_s2=1.,
            translation_tau_s=.15,angular_tau_s=.3,solver='Dykstra intersection of two balls, 512 iterations, 1e-12 feasibility tolerance',
            no_fit_to_H40_span_or_known_failure=True,no_window_or_radius_search=True,
            constraints_are_explicit_estimator_design_not_true_hidden_Teacher_state=True),
        normal_Teacher_true_state_preserved_no_resynchronization=True,
        admission='unchanged Teacher H40 + G7 + exact L1 preview/wire; original static IK/contact remains shadow-only as in native route',
        INFEASIBLE_definition='analytic empty intersection only; other candidate gate failures are REJECTED without global infeasibility claim',
        native_proposal_requires=dict(both_regression_cases_full_compile=True,all_audit_Student_boundaries_full_compile=True,
            unchanged_original_Teacher_replay=True,no_new_G7_or_contract_regression=True,new_scientific_allocation=True),
        physics_ticks=0,model_calls=0,optimizer_updates=0,World_restore=False,
        max_CPU_cores=2,max_memory_bytes=16*1024**3,max_compute_wall_s=7200,source=ref(Path(__file__)))
    write(out/'PRESPEC.json',v);print('V99_PRE_RESULT_SEALED',len(rows),sum(len(r['queries'])for r in rows))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);run(a.parse_args().root)
