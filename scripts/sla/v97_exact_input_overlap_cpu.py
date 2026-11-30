"""Audit exact old360/78 and first real correction input collisions; no model calls."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write


def digest_arrays(arrays,names,*,prompt):
    h=hashlib.sha256(prompt.encode())
    for name in names:
        a=np.asarray(arrays[name]);assert a.dtype!=object
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def run(root):
    out=root/'V97/INPUT_OVERLAP_CPU_01';assert not out.exists()
    packets=root/'F6/PACKETS_02';actors=read(packets/'ACTORS.json')['rows'];rows=read(root/'F6/CACHE_02/ROWS.json')
    assert len(rows)==len(actors)==360 and sum(r['head_train']for r in rows)==282
    hashes=[];groups=defaultdict(list)
    for i,(a,r)in enumerate(zip(actors,rows,strict=True)):
        p=packets/a['file'];assert sha(p)==a['SHA256']and r['actor_id']==a['id']
        with np.load(p,allow_pickle=False)as f:values={k:f[k]for k in f.files}
        h=dict(state=digest_arrays(values,['state_eef10'],prompt=a['prompt']),
            RGB_pair=digest_arrays(values,['body_rgb','wrist_rgb'],prompt=a['prompt']),
            complete_actor=digest_arrays(values,['state_eef10','body_rgb','wrist_rgb','T_policy_from_mount'],prompt=a['prompt']))
        h['complete_actor_with_previous']=hashlib.sha256((h['complete_actor']+'|'+float(a['previous_reference']['width_m']).hex()).encode()).hexdigest()
        hashes.append(h)
        if r['head_train']:groups[(r['group'],r['family'])].append(i)
    protected={name:{h[name]for h,r in zip(hashes,rows)if not r['head_train']}for name in hashes[0]}
    overlap={name:[i for i,(h,r)in enumerate(zip(hashes,rows))if r['head_train']and h[name]in protected[name]]for name in hashes[0]}
    conservative=set(overlap['state'])|set(overlap['RGB_pair'])
    group_counts=[dict(group=g,family=f,TRAIN_rows=len(indices),remaining_if_exact_state_OR_RGB_pair_excluded=sum(i not in conservative for i in indices))for(g,f),indices in sorted(groups.items())]
    # The actual auxiliary prefix has one true student-prestate observation.
    case=root/'V97/D9_ENTRY_02/V97_D9_F1_FIT_01';spec=read(case/'EXECUTION_SPEC.json')
    query=case/'native-01/g7-queries/0001';meta=read(query/'INPUT_META.private.json')
    assert sha(query/'INPUT.npz')==meta['input']['sha256']
    with np.load(query/'INPUT.npz',allow_pickle=False)as f:values={k:f[k]for k in f.files}
    dh={name:digest_arrays(values,names,prompt=spec['language'])for name,names in [
        ('state',['state_eef10']),('RGB_pair',['body_rgb','wrist_rgb']),
        ('complete_actor',['state_eef10','body_rgb','wrist_rgb','T_policy_from_mount'])]}
    dh['complete_actor_with_previous']=hashlib.sha256((dh['complete_actor']+'|'+float(meta['previous_reference']['width_m']).hex()).encode()).hexdigest()
    matches={name:sorted(i for i,(h,r)in enumerate(zip(hashes,rows))if not r['head_train']and h[name]==dh[name])for name in dh}
    out.mkdir(mode=0o700)
    write(out/'PRIVATE_MEMBER_HASHES.json',dict(rows=hashes,protected=overlap,D9_matches=matches))
    public=dict(schema='SLA_V97_EXACT_OBSERVATION_OVERLAP_CPU_ACTUAL',client_date_sgt='2026-12-01',
        old_rows=360,old_TRAIN=282,old_protected_OTHER=78,all_packet_SHA256_and_actor_ID_verified=True,
        old_TRAIN_cross_protected_exact_overlap_counts={k:len(v)for k,v in overlap.items()},
        conservative_state_OR_RGB_pair_TRAIN_exclusions=len(conservative),
        prospective_post_exclusion_group_counts=group_counts,
        original_six_old_samples_per_group_still_possible=all(x['remaining_if_exact_state_OR_RGB_pair_excluded']>=6 for x in group_counts),
        one_real_D9_correction_matches_protected_counts={k:len(v)for k,v in matches.items()},
        digest_definition='PROMPT_PLUS_ARRAY_NAME_DTYPE_SHAPE_EXACT_BYTES; RGB_PAIR=BODY_AND_WRIST_TOGETHER',
        RGB_pair_not_individual_camera_alone=True,whole_actor_previous_includes_real_width_not_wall_or_noise_ID=True,
        original_roles_not_relabelled=True,no_data_fitting_or_training_admission=True,
        hash_match_is_exact_input_identity_not_whole_scene_independence=True,
        first_D9_failure_not_retried=True,remaining_D9_and_F9_paused=True,
        new_model_calls=0,physics_ticks=0,optimizer_updates=0,source_SHA256=sha(Path(__file__)))
    write(out/'PUBLIC_ACTUAL.json',public)
    print(json.dumps({k:public[k]for k in ['old_TRAIN_cross_protected_exact_overlap_counts','conservative_state_OR_RGB_pair_TRAIN_exclusions','original_six_old_samples_per_group_still_possible','one_real_D9_correction_matches_protected_counts']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
