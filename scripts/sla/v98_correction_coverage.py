"""Describe real correction coverage against existing risk states; never invent labels."""
import argparse
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write


def run(root):
    out=root/'V98/CORRECTION_COVERAGE_01';assert not out.exists()
    case=root/'V97/D9_ENTRY_02/V97_D9_F1_FIT_01';n=case/'native-01'
    progress=read(n/'V97_ROLE_PROGRESS.private.json');assert [x['role']for x in progress]==['STUDENT','TEACHER','STUDENT']
    bins=[('AT_OR_INSIDE40MM_TAKEOVER',lambda d:d<=.04),('40_TO80MM',lambda d:.04<d<=.08),('OUTSIDE80MM',lambda d:d>.08)]
    genuine=[x for x in progress if x['role']=='TEACHER'and x['genuine_student_visited_correction']and x['candidate_consumed']]
    assert len(genuine)==1
    rows=[]
    for r in genuine:
        q=n/'g7-queries'/f"{r['query']:04d}";meta=read(q/'INPUT_META.private.json');actual=read(q/'QUERY_ACTUAL.private.json')
        assert actual['full_P10']and actual['confirmed_atoms']==10
        with np.load(q/'INPUT.npz',allow_pickle=False)as f:
            from scripts.pi0292.eval_contract import matrix10
            current=np.linalg.inv(f['policy_from_world'])@matrix10(f['state_eef10']);reference=f['accepted_reference_TCP']
        gap=r['wrist_Oracle_gap_m']
        rows.append(dict(card=case.name,query=r['query'],native_tick=r['native_step'],family='F1',head_split='TRAIN',
            exact_actual_prestate=True,confirmed_atoms=10,wrist_Oracle_gap_m=gap,
            descriptive_bin=next(name for name,pred in bins if pred(gap)),
            actual_TCP_minus_accepted_reference_mm=(1000*(current[:3,3]-reference[:3,3])).tolist(),
            actual_previous_jaw_reference_m=meta['previous_reference']['width_m'],
            teacher_continuation=False,autonomous_episode=False,original_failed_card_not_F9_fit_data=True))
    risk=root/'V97/R0_CPU_01/RISK_QUERY_DIAGNOSTICS.private.jsonl'
    diagnostics=[json.loads(line)for line in risk.read_text().splitlines()]
    failed={x['episode']for x in diagnostics if x['actual_STOP_tick']is not None}
    precursor=[x for x in diagnostics if x['actual_STOP_tick']is not None and 0<x['actual_STOP_tick']-x['native_tick']<=500]
    # Reuse previously computed Oracle geometry; no new FK or calibration.
    precursor_summary=[]
    for ep in sorted(failed):
        selected=[x for x in precursor if x['episode']==ep]
        gaps=[x['true_current_distance_m']for x in selected]
        precursor_summary.append(dict(id=ep,queries_in_actual_last1s=len(selected),
            current_Oracle_clearance_min_max_m=[min(gaps),max(gaps)]if gaps else None,
            counts_by_same_descriptive_bins={name:sum(pred(d)for d in gaps)for name,pred in bins},
            real_Teacher_correction_labels_in_these_failed_episodes=0))
    assert len(diagnostics)==580 and len(failed)==3
    value=dict(schema='SLA_V98_REAL_CORRECTION_STATE_COVERAGE_ACTUAL',client_date_sgt='2026-12-01',
        source_SHA256=sha(Path(__file__)),actual_D9_World_starts=1,actual_genuine_P10=1,
        actual_genuine_rows=rows,genuine_counts_by_Oracle_distance={name:sum(pred(r['wrist_Oracle_gap_m'])for r in rows)for name,pred in bins},
        actual_F2_correction_labels=0,actual_correction_heldout_labels=0,failed_episode_last1s=precursor_summary,
        existing_risk_queries_SHA256=sha(risk),no_new_risk_parameter_selection=True,
        original40mm_is_assisted_role_selection_not_native_physical_guard=True,
        no_claim_of_coverage_of_F2_dangerous_approach_predecessors=True,
        exact_state_correction_must_be_executed_not_time_aligned_Teacher=True,
        source_episode_technical_failure_and_F9_data_gate_FAIL_preserved=True,
        new_model_calls=0,optimizer_updates=0,physics_ticks=0,static_FK_calls=0)
    out.mkdir(mode=0o700);write(out/'PUBLIC_ACTUAL.json',value)
    print(json.dumps(dict(genuine_rows=rows,failed_precursors=precursor_summary)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
