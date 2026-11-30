"""Read the already-admitted 98 metadata entries; do not rescan RGB or relabel Teacher."""
import argparse
from collections import Counter
from pathlib import Path
from v94_r4_experience_prepare import read, ref, sha, write


def run(root):
    inventory_path=root/'V93/D0_INVENTORY_02/ACTUAL.json';inventory=read(inventory_path)
    assert inventory['episodes']==98 and inventory['windows']==8245
    assert len(inventory['rows'])==98 and len({x['episode']for x in inventory['rows']})==98
    records=[]
    for row in inventory['rows']:
        case=Path(row['original_case']);sp=case/'EXECUTION_SPEC.json';rp=case/'RESULT.private.json'
        assert sha(sp)==row['case_spec_SHA256'] and sha(rp)==row['case_result_SHA256']
        spec=read(sp);result=read(rp);detail=result.get('detail')or{}
        assert spec.get('collection_split')=='TRAIN'
        expert=int(detail.get('expert_queries',0));student=int(detail.get('actual_SLA_queries',0))
        takeover=bool(detail.get('teacher_takeover',False))
        if takeover:
            reason='TEACHER_TAKEOVER_WHOLE_EPISODE_NOT_NATURAL_AUTONOMOUS_RETURN'
        elif expert>0 or 'EXPERT' in spec['role'] or 'TEACHER' in detail.get('schema',''):
            reason='TEACHER_EXPERT_NOT_AUTONOMOUS_EPISODE'
        elif student==0:
            reason='NO_ACTUAL_AUTONOMOUS_MODEL_QUERY'
        else:
            reason='POTENTIAL_NATURAL_REQUIRES_DISTINCT_ROLE_CLOCK_CONTRACT_AND_TERMINAL_REVIEW'
        records.append(dict(episode=row['episode'],original_split=row['split'],
                            original_collection_split=spec['collection_split'],
                            original_role=spec['role'],original_contract=spec['collection_contract'],
                            detail_schema=detail.get('schema'),actual_student_queries=student,
                            expert_queries=expert,teacher_takeover=takeover,task=row['task'],
                            eligibility_reason=reason,natural_autonomous_value_episode_admitted=False,
                            existing_training_data_preserved=True,case_spec=ref(sp),case_result=ref(rp)))
    reasons=dict(Counter(x['eligibility_reason']for x in records))
    potential=sum(x['eligibility_reason'].startswith('POTENTIAL')for x in records)
    out=root/'V95/EXISTING_NATURAL_EXPERIENCE_AUDIT_01';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'ROWS.json',records)
    actual=dict(status='EXISTING98_PROVENANCE_REVIEW_NO_TEACHER_OR_RECOVERY_RETURN_RECLASSIFICATION',
                inventory=ref(inventory_path),rows=ref(out/'ROWS.json'),episodes=98,previous8245_window_admission_not_repeated=True,
                reasons=reasons,potential_natural_episodes_requiring_review=potential,
                additional_natural_autonomous_episodes_admitted=0,
                query_only_student_prefix_not_a_natural_successful_whole_episode=True,
                no_claim_about_unindexed_historical_assets=True,
                original_critic_scene_roles_or_DEV_TEST_not_changed=True,
                new_model_calls=0,optimizer_updates=0,new_physics_ticks=0,RGB_decodes=0,
                source=ref(Path(__file__)))
    write(out/'ACTUAL.json',actual)
    print(dict(episodes=98,reasons=reasons,potential=potential,admitted=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
