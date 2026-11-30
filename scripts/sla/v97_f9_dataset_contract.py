"""F9 real-data admission and matching, with no JAX/model imports or dispatch."""
import hashlib
import json
from pathlib import Path
import numpy as np

FIELDS=('x','base_position','base_rotation','base_width','target_position','target_rotation','target_width','common_fit_mask')
ALLOWED_ARRAYS=set(FIELDS)|{'original_mask','previous','original_head_train'}
GROUPS=[(g,f)for g in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']for f in ['F1','F2']]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())


def pinned(reference):
    path=Path(reference['path'])
    if sha(path)!=reference['sha256']:raise ValueError('PINNED_DATA_OR_SCOPE_IDENTITY_CHANGED')
    return path


def audit_native(case_paths):
    """Independent actual receipt checks; absent/failed cards never pass by plan."""
    from v97_d9_boundary import complete_boundary
    rows=[]
    for path in case_paths:
        case=Path(path);errors=[];spec_path=case/'EXECUTION_SPEC.json';result_path=case/'RESULT.private.json'
        if not spec_path.exists()or not result_path.exists():
            rows.append(dict(card=case.name,passed=False,reasons=['ACTUAL_SPEC_OR_RESULT_MISSING']));continue
        spec=read(spec_path);result=read(result_path);native=case/'native-01'
        if result.get('unsafe')or result.get('technical_failure')or not result.get('shutdown_clean')or result.get('physics_stops')or result.get('mobile_safety_stop'):
            errors.append('ACTUAL_SAFE_CLEAN_NATIVE_TERMINAL_REQUIRED')
        if(read(case/'control/LEASE.json')['status']!='CLOSED'):errors.append('NATIVE_LEASE_NOT_CLOSED')
        trace=result.get('trace_audit')or{};metrics=result.get('metrics')or{}
        if not(trace.get('status')=='RECORDED_TRACE_CHECKS_PASS'and not trace.get('errors')and not trace.get('missing')
            and(trace.get('writer')or{}).get('dropped')==0 and trace.get('applied_mixed_versions')==trace.get('unmatched_apply_versions')==0
            and metrics.get('task_atoms',-1)==metrics.get('exact_solver_target_confirmed_atoms')==metrics.get('arm_request_atoms')==metrics.get('base_command_atoms')
            and metrics.get('all_sampled_contacts_valid')):errors.append('ORIGINAL_TRACE_ACK_AND_CONTACT_REQUIRED')
        data_path=native/'V97_D9_DATA_ACTUAL.private.json';selected=[];genuine=0
        role_path=native/'V97_ROLE_PROGRESS.private.json';progress=read(role_path)if role_path.exists()else[]
        roles=[r['role']for r in progress]
        if not any(roles[i:i+4]==['STUDENT','TEACHER','STUDENT','TEACHER']for i in range(max(0,len(roles)-3))):errors.append('REAL_S_T_S_T_QUALIFICATION_MISSING')
        if not data_path.exists():errors.append('REAL_D9_SELECTED_DATA_MISSING')
        else:
            data=read(data_path);selected=data['selected'];used=set()
            if not 10<=len(selected)<=24:errors.append('SELECTED_REAL_PREFIX_COUNT_NOT_10_TO24')
            for row in selected:
                query=int(row['query']);folder=native/'g7-queries'/f'{query:04d}';following=native/'g7-queries'/f'{query+1:04d}'/'INPUT_META.private.json'
                try:
                    actual_path=pinned(row['actual']);actual=read(actual_path)
                    if actual_path.resolve()!=(folder/'QUERY_ACTUAL.private.json').resolve():raise ValueError('OTHER_EPISODE_ACTUAL')
                    if not following.exists():raise ValueError('NEXT_REAL_RGB_BOUNDARY_MISSING')
                    meta=read(folder/'INPUT_META.private.json');pinned(meta['input'])
                    if not row['candidate_consumed']or row['role']!='TEACHER':raise ValueError('NOT_ACTUALLY_CONSUMED_TEACHER')
                    complete_boundary(read(following),actual)
                    key=(actual['native_start_step'],actual['terminal_native_step'])
                    if key in used:raise ValueError('DUPLICATE_REAL_PREFIX')
                    used.add(key)
                    if row['genuine_student_visited_correction']:
                        prior=read(native/'g7-queries'/f'{query-1:04d}'/'V97_CONSUMED_ORIGIN.private.json')
                        prior_actual=read(pinned(prior['actual']))
                        if prior['role']!='STUDENT' or prior['prestate_origin']=='UNKNOWN':raise ValueError('REAL_STUDENT_ORIGIN_MISSING')
                        complete_boundary(meta,prior_actual);genuine+=1
                except (ValueError,KeyError,FileNotFoundError,AssertionError)as error:
                    errors.append('SELECTED_PREFIX_INVALID:'+str(error))
            if genuine<8:errors.append('GENUINE_STUDENT_PRESTATE_PREFIXES_BELOW8')
        rows.append(dict(card=case.name,passed=not errors,reasons=errors,
            family=spec['mobile_condition']['family'],head_split=spec['v97_head_split'],scene_SHA256=spec['frozen_files'][spec['model_path']],
            selected=len(selected),selected_genuine_accepted=genuine,
            actual_genuine_seen_in_progress=sum(bool(r['genuine_student_visited_correction'])for r in progress),
            actual_roles=roles,real_result_SHA256=sha(result_path),spec_SHA256=sha(spec_path)))
    errors=[]
    if len(rows)!=3 or len({x['card']for x in rows})!=3:errors.append('THREE_DISTINCT_D9_EPISODES_REQUIRED')
    if sum(x.get('head_split')=='TRAIN'for x in rows)!=2 or sum(x.get('head_split')=='CORRECTION_HELDOUT'for x in rows)!=1:errors.append('TWO_TRAIN_ONE_CORRECTION_HELDOUT_REQUIRED')
    if{r.get('family')for r in rows if r.get('head_split')=='TRAIN'}!={'F1','F2'}:errors.append('TRAIN_F1_AND_F2_REQUIRED')
    if sum(r.get('selected',0)for r in rows)not in range(30,73):errors.append('TOTAL30_TO72_REAL_PREFIXES_REQUIRED')
    return dict(schema='SLA_V97_F9_NATIVE_DATA_ADMISSION_CPU_V1',passed=not errors and all(x['passed']for x in rows),
        reasons=errors,episodes=rows,new_model_calls=0,optimizer_updates=0,physics_ticks=0,
        real_result_and_consumption_not_planned_flags=True)


def validate_arrays(arrays,rows):
    n=len(rows)
    shapes=dict(x=(n,2336),base_position=(n,40,3),base_rotation=(n,40,3,3),base_width=(n,40),
        target_position=(n,40,3),target_rotation=(n,40,3,3),target_width=(n,40),common_fit_mask=(n,40),original_mask=(n,40),previous=(n,))
    if set(arrays)-ALLOWED_ARRAYS:raise ValueError('ONLY_CANONICAL_FEATURES_AND_PHYSICAL_LABEL_ARRAYS_ALLOWED')
    for key,shape in shapes.items():
        if key not in arrays or arrays[key].shape!=shape:raise ValueError('F9_DATA_SHAPE:'+key)
    if arrays['x'].dtype!=np.float32:raise ValueError('CANONICAL_FROZEN_FEATURE_FLOAT32_REQUIRED')
    previous=arrays['previous']
    if previous.dtype!=np.float64 or not np.isfinite(previous).all():raise ValueError('REAL_PREVIOUS_COMMAND_FLOAT64_REQUIRED')
    if not np.array_equal(arrays['x'][:,-1],((previous-.022)/.020).astype(np.float32)):
        raise ValueError('ACTOR_RESERVED_SLOT_MUST_MATCH_ACTUAL_PREVIOUS_COMMAND')
    for name in ['x','base_position','base_rotation','base_width']:
        if not np.isfinite(arrays[name]).all():raise ValueError('NONFINITE_BASE_OR_FEATURE:'+name)
    support=arrays['original_mask'];mask=arrays['common_fit_mask']
    if mask.dtype!=bool or support.dtype!=bool or np.any(mask&~support):raise ValueError('COMMON_MASK_NOT_SUBSET_OF_REAL_CONSUMPTION')
    if np.any(support[:,1:]&~support[:,:-1]):raise ValueError('ORIGINAL_CONSUMPTION_MASK_MUST_BE_CAUSAL_PREFIX')
    for name in ['target_position','target_rotation','target_width']:
        if not np.isfinite(arrays[name][support]).all():raise ValueError('NONFINITE_ACTUAL_SUPPORTED_LABEL:'+name)
    if n<360 or sum(r['origin']=='OLD'for r in rows)!=360 or sum(r['origin']=='OLD'and r['head_train']for r in rows)!=282:
        raise ValueError('PROTECTED_ORIGINAL360_AND282_ROLES_REQUIRED')
    old={group:np.asarray([i for i,r in enumerate(rows)if r['origin']=='OLD'and r['head_train']and(r['group'],r['family'])==group and mask[i].any()],int)for group in GROUPS}
    episodes=sorted({r['episode']for r in rows if r['origin']=='D9'and r['head_train']})
    new={ep:np.asarray([i for i,r in enumerate(rows)if r['origin']=='D9'and r['head_train']and r['episode']==ep
        and r['genuine_student_visited_correction']and mask[i].any()],int)for ep in episodes}
    if any(len(v)<6 for v in old.values()):raise ValueError('OLD_PHASE_FAMILY_ELIGIBLE_GROUP_BELOW6')
    if len(new)!=2 or any(len(v)<8 for v in new.values()):raise ValueError('TWO_GENUINE_TRAIN_EPISODES_WITH8_ELIGIBLE_ROWS_REQUIRED')
    return old,new


def matched_visits(old,new,seed=539701):
    episodes=sorted(new);visits=[]
    for step in range(250):
        rng=np.random.default_rng(seed+step)
        indices=np.concatenate([rng.choice(old[g],6,replace=False)for g in GROUPS]+[rng.choice(new[ep],8,replace=False)for ep in episodes])
        assert indices.shape==(64,)and len(set(indices.tolist()))==64
        visits.append(indices)
    return np.stack(visits).astype(np.int64)


def load_binding(path):
    binding=read(path)
    grant=read(pinned(binding['actual_allocation']))
    if not(grant['actual_grant']and grant['approved_plan_SHA']=='f4d3d07643cc294998020aa0e42701ccb366f671'
        and grant['formal_J']==grant['formal_M']==250):raise PermissionError('ACTUAL_F9_J250_M250_ALLOCATION_REQUIRED')
    admission=read(pinned(binding['real_D9_admission']))
    if not admission['passed']or len(admission['episodes'])!=3:raise PermissionError('REAL_THREE_D9_ADMISSION_REQUIRED_BEFORE_GPU')
    if binding['formal_each']!=250 or binding['qualification_updates_total']!=4:raise ValueError('MATCHED250_AND_QUALIFICATION4_REQUIRED')
    data=pinned(binding['dataset']);rows_path=pinned(binding['rows']);visits_path=pinned(binding['visits'])
    with np.load(data,allow_pickle=False)as f:
        if set(f.files)-ALLOWED_ARRAYS:raise ValueError('UNDECLARED_ARRAY_MEMBERS_DENIED_BEFORE_LOADING')
        arrays={key:f[key].copy()for key in f.files}
    rows=read(rows_path);old,new=validate_arrays(arrays,rows)
    visits=np.load(visits_path,allow_pickle=False)
    if not np.array_equal(visits,matched_visits(old,new)):raise ValueError('SEALED250_MATCHED_VISITS_CHANGED')
    return binding,arrays,rows,visits
