"""Select only real Student-visited Teacher P10s; never fill with continuation."""
import json
from pathlib import Path
from v97_d9_boundary import complete_boundary


def select(case):
    case=Path(case);native=case/'native-01'
    roles=json.loads((native/'V97_ROLE_PROGRESS.private.json').read_bytes())
    def pinned(r):
        import hashlib
        p=Path(r['path'])
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('REAL_RECEIPT_IDENTITY_CHANGED')
        return json.loads(p.read_bytes())
    accepted=[];rejected=[];used=set();continuation=0
    for row in roles:
        if row['role']!='TEACHER':continue
        if not row['genuine_student_visited_correction']:
            continuation+=1;continue
        q=int(row['query']);folder=native/'g7-queries'/f'{q:04d}'
        try:
            if row['prestate_origin']!='STUDENT' or row['teacher_continuation']:raise ValueError('GENUINE_ORIGIN_REQUIRED')
            previous=json.loads((folder.parent/f'{q-1:04d}'/'V97_CONSUMED_ORIGIN.private.json').read_bytes())
            if previous['role']!='STUDENT':raise ValueError('PREVIOUS_ACTUAL_STUDENT_REQUIRED')
            meta=json.loads((folder/'INPUT_META.private.json').read_bytes())
            complete_boundary(meta,pinned(previous['actual']))
            actual=pinned(row['actual'])
            following=json.loads((folder.parent/f'{q+1:04d}'/'INPUT_META.private.json').read_bytes())
            complete_boundary(following,actual)
            for m in [meta,following]:
                import hashlib
                if hashlib.sha256(Path(m['input']['path']).read_bytes()).hexdigest()!=m['input']['sha256']:
                    raise ValueError('REAL_RGB_INPUT_HASH_CHANGED')
            key=(actual['native_start_step'],actual['terminal_native_step'])
            if key in used:raise ValueError('DUPLICATE_REAL_CONSUMPTION')
            used.add(key);accepted.append(row)
        except (ValueError,KeyError,FileNotFoundError)as error:
            rejected.append(dict(query=q,reason=str(error)))
    selected=accepted[:24]
    return dict(schema='V99_GENUINE_ONLY_REAL_PREFIX_SELECTION',selected=selected,
        all_eligible_genuine=len(accepted),selected_genuine=len(selected),selected_continuation=0,
        excluded_Teacher_continuation=continuation,rejected_genuine=rejected,
        original_min8_genuine_pass=len(accepted)>=8,
        original_selected10to24_pass=10<=len(selected)<=24,
        genuine_only_selection_pass=10<=len(selected)<=24,
        not_full_three_episode_or_F9_admission=True,
        near_contact_40mm_genuine=sum(r['wrist_Oracle_gap_m']<=.04 for r in accepted),
        far_field_genuine=sum(r['wrist_Oracle_gap_m']>.04 for r in accepted),
        no_trajectory_or_RGB_generated=True,no_runtime_data_rewritten=True)
