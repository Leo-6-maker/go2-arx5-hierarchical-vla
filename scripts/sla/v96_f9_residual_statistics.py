"""Describe already-sealed F9 residual targets by original split/phase, without tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.pi0292.eval_contract import matrix10
from v94_r4_experience_prepare import read, ref, write


def describe(values):
    a = np.asarray(values)
    return dict(points=len(a), median=np.median(a,axis=0).tolist(),
                p95=np.quantile(a,.95,axis=0).tolist(), maximum=a.max(axis=0).tolist()) if len(a) else dict(points=0)


def run(root):
    source = root/'V96/F9_CPU_03'; proof = read(source/'ACTUAL.json')
    assert proof['original_teacher_mapping_verified_rows'] == 360 and not proof['F9_formal_authority']
    from v94_r4_experience_prepare import sha
    assert sha(source/'CANDIDATE_LABELS.npz') == proof['candidate_labels']['sha256']
    with np.load(source/'CANDIDATE_LABELS.npz', allow_pickle=False) as f:
        teacher=f['teacher_policy_H40'].copy(); valid=f['original_support'].copy(); represented=f['candidate_representable'].copy()
    with np.load(root/'F6/CACHE_02/CACHE.npz', allow_pickle=False) as f: base=f['base'].copy()
    rows=read(root/'F6/CACHE_02/ROWS.json'); grouped={}
    for i, row in enumerate(rows):
        split='ORIGINAL_TRAIN282' if row['head_train'] else 'ORIGINAL_OTHER78'
        for k in np.flatnonzero(valid[i]):
            a,b=matrix10(base[i,k]),matrix10(teacher[i,k])
            residual=[1000*np.linalg.norm(b[:3,3]-a[:3,3]),
                      float(np.rad2deg(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude())),
                      abs(40*(teacher[i,k,9]-base[i,k,9]))]
            prefix='P10' if k<10 else 'SUFFIX'
            for phase in ['ALL_PHASES',row['phase']]:
                grouped.setdefault((split,prefix,phase),[]).append((residual,bool(represented[i,k])))
    statistics=[dict(original_split=k[0],source_points=k[1],original_Teacher_phase_reporting_only=k[2],
                     residual_units=['POSITION_MM','SO3_DEG','JAW_MM'],
                     residual=describe([r[0]for r in v]),candidate_representable_points=sum(r[1]for r in v))
                for k,v in sorted(grouped.items())]
    output=root/'V96/F9_RESIDUAL_STATISTICS_01.json';assert not output.exists()
    actual=dict(schema='V96_F9_TEACHER_RESIDUAL_DESCRIPTIVE_ONLY',source=ref(Path(__file__)),
                original_F9_support=ref(source/'ACTUAL.json'),statistics=statistics,
                no_fitting_or_bound_selection_from_original_evaluation=True,
                Teacher_phase_not_actor_input=True, same_state_teacher_not_student_visited_correction=True,
                no_causal_closed_loop_improvement_claim=True,model_calls=0,optimizer_updates=0,physics_ticks=0)
    write(output,actual)
    print(json.dumps([x for x in statistics if x['original_Teacher_phase_reporting_only']=='ALL_PHASES']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
