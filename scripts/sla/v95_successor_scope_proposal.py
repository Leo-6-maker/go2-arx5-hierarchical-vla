"""Preseal an explicit scope-change proposal; cannot dispatch, allocate or authorize."""
import argparse
from collections import Counter
from pathlib import Path
from v94_r4_experience_prepare import read, ref, sha, write


def run(root):
    r4_path=root/'V93/REC_R4_PREP_01/ROSTER.json';old=read(r4_path)
    se_path=root/'V95/SE0_01/ROSTER.json';se=read(se_path)
    settlement=read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')
    stage_path=root/'V95/SE_QUALIFICATION_01/STAGE_CLOSE_ACTUAL.json';stage=read(stage_path)
    readiness_path=root/'V95/SE_RECAP_READINESS_ACTUAL.json';actual=read(readiness_path)
    assert stage['remaining10_not_started'] and stage['unknown_native_results']==0
    assert stage['reason']=='PHYSICAL_STOP_OR_TECHNICAL_FAILURE_REMAINDER_BLOCKED'
    assert actual['experience_starts']==5 and actual['experience_ticks']==110600
    assert actual['experience_components']==597 and actual['experience_base_requests']==329
    used=[];completed_ids=set()
    for card in settlement['cards']+stage['results']:
        case=Path(card['result']['path']).parent
        assert read(case/'control/LEASE.json')['status']=='CLOSED'
        completed_ids.add(card['id'])
        for p in (case/'native-01/g7-queries').glob('*/MODEL_REQUEST.private.json'):
            used.append(read(p)['noise_id'])
    assert len(used)==329 and len(set(used))==329
    r1=[c for c in old['cards']if c['round']==1 and c['id']not in completed_ids]
    r2=[c for c in se['cards']if c['id']not in completed_ids]
    assert len(r1)==9 and len(r2)==10
    cards=[];future_keys=[]
    for k,(source,scenes,origin) in enumerate([(c,se['scenes'],'UNSTARTED_SE_R2')for c in r2]
        +[(c,old['scenes'],'CLOSED_UNSTARTED_R4_R1_REQUIRES_NEW_REBIND')for c in r1]):
        scene=scenes[source['scene_index']]
        assert sha(Path(scene['scene']['path']))==scene['scene']['sha256']
        seed=source['policy_seed']if k<10 else 531970000+(k-10)*1000
        keys=list(range(seed,seed+120));future_keys+=keys
        cards.append(dict(id='V95X_F7B_DATA_%02d'%(k+1),order=k+1,
                          stage='S1_SE_REMAINDER10'if k<10 else'S2_R1_REBIND9',
                          unused_original_slot=source['id'],source_slot_status=origin,
                          source_scene=scene['scene'],source_teacher_spec=scene['teacher_spec'],
                          reset=source['reset'],family=source['family'],critic_role=source['critic_role'],
                          task='HOLD-blue',mode='M_FREE',natural=True,Teacher_takeover=False,
                          behavior='FROZEN_CONTROL250_PLUS_F7_B250',policy_seed=seed,maximum_queries=120,max_ticks=35703,
                          original_unconsumed_R4_seed_changed_explicitly_to_avoid_consumed_key_overlap=k>=10,
                          previous_V95_negative_or_failed_qualification_not_promoted=True,
                          execution_authorized=False))
    assert len(set(future_keys))==2280 and not(set(future_keys)&set(used))
    train={c['source_scene']['sha256']for c in cards if c['critic_role']=='TRAIN'}
    held={c['source_scene']['sha256']for c in cards if c['critic_role']=='HELDOUT'}
    assert not train&held and len(train)==4 and len(held)==2
    assert Counter(c['critic_role']for c in cards)==dict(TRAIN=13,HELDOUT=6)
    out=root/'V95/PROPOSED_NATURAL_DATA19_02';assert not out.exists();out.mkdir(mode=0o700)
    value=dict(status='PROPOSED_SCIENTIFIC_SCOPE_AMENDMENT_NOT_AUTHORIZED_NOT_READY',
        parent_plan_SHA='648da95d57e44935e4237184b5e0ba9884037b6d',execution_PR=531,
        actual_existing_grant=se['actual_grant'],actual_existing_readiness=ref(readiness_path),
        source_R4_roster=ref(r4_path),source_SE_roster=ref(se_path),actual_closed_first_two=ref(stage_path),
        existing98_natural_eligibility=ref(root/'V95/EXISTING_NATURAL_EXPERIENCE_AUDIT_01/ACTUAL.json'),
        required_user_decision=[
            'Replace old two-clean-safe-qualification continuation requirement with a new TRAIN data scope; original F2 remains FAIL.',
            'Only a known original x5_link6-to-blue ILLEGAL_CONTACT may terminate one new card and permit the next distinct fixed card after independent closed-world/zero-post-STOP/identity evidence; never continue the stopped World.',
            'Explicitly rebind unused original R4 R1 nine slots to the frozen F7-B data role; original closed wave remains closed, new IDs/noise, no extra global physical allocation.'
        ],
        authorization_status='NOT_GRANTED',execution_authorized=False,new_active_lease_or_dispatch=False,
        lower_control_and_all_physical_safety_thresholds_unchanged=True,
        original_A_FAST_A_GATE_and_old_F7_D8_F8_negative_unchanged=True,
        behavior=se['behavior'],cards=cards,
        stages=[dict(id='S1_SE_REMAINDER10',max_starts=10,max_ticks=357030,max_requests=1200,max_components=3600,max_GPU_seconds=10800),
                dict(id='S2_R1_REBIND9',max_starts=9,max_ticks=321327,max_requests=1080,max_components=3240,max_GPU_seconds=7200,
                     only_if_registered_value_or_action_support_still_inadequate_after_stage1=True,
                     only_if_stage1_HELDOUT_actual_success_at_least2_and_failure_at_least2=True,
                     no_stage2_if_remaining_fixed_cohort_mathematically_cannot_satisfy_original_data_gate=True)],
        proposed_caps=dict(starts=19,ticks=678357,requests=2280,components=6840,GPU_seconds=18000),
        existing_global_caps=dict(starts=24,ticks=856872,requests=2880,components=8700,GPU_seconds=43200),
        upper_totals_with_existing_actual=dict(starts=24,ticks=788957,requests=2609,components=7437,
                                               GPU_seconds=actual['experience_GPU_seconds']+18000),
        original_SE_GPU_cap_21600_not_exceeded_by_existing_SE_plus_proposal=True,
        scene_counts=dict(TRAIN=4,HELDOUT=2),future_episode_counts=dict(TRAIN=13,HELDOUT=6),
        known_natural_TRAIN_counts=dict(SUCCESS=3,FAILURE=2),minimum_gate_TRAIN=dict(SUCCESS=6,FAILURE=6),
        minimum_gate_HELDOUT=dict(SUCCESS=2,FAILURE=2),outcome_mix_not_guaranteed=True,
        no_failure_manufacture_or_outcome_selected_scene_or_noise=True,
        old_8245_admission_and_all_failures_preserved=True,
        GPU_sharing_existing_authorization_preserved=True,
        engineering_unlimited_does_not_grant_new_scientific_scope=True,
        formal_cap=7000,fixed_offline_cap=5700,no_new_formal_or_fixed_eval_allocation=True,
        experience_optimizer_updates=0,value_head_gates_and_existing_caps_unchanged=True,
        native_stop_rule='Original guard always terminates its World; no further integration/write/install. Unknown state, another forbidden pair, clock/TTL/limit/numerical/owner fault or incomplete shutdown suspends all remaining cards. No retry of a started card.',
        before_any_start=['Explicit actual user amendment bound to this sealed proposal.',
                          'Fresh actual owner, resources, storage, total GPU time and original deadline admission.',
                          'Existing finite runner/locks only; exact changed Provider cap/archive bundle CPU and native-entry checks, no second scheduler.',
                          'Original code/library/scene hashes and real CUDA noise; no engineering weight or Teacher actor.',
                          'Capture already-computed prefix/logits/normalized/base with no extra model calls; no live hotpatch.'],
        deadline_epoch=1796445712,private_hardware_connections=False,Vanda='PAUSED',
        new_model_calls=0,optimizer_updates=0,new_physics_ticks=0,source=ref(Path(__file__)))
    assert value['upper_totals_with_existing_actual']['GPU_seconds']<=43200
    assert stage['model_process_seconds']+stage['prior_noise_GPU_seconds']+18000<=21600
    for key,cap in value['existing_global_caps'].items():assert value['upper_totals_with_existing_actual'][key]<=cap
    write(out/'REGISTRY_PROPOSED.json',value)
    print(dict(status=value['status'],future=19,TRAIN=13,HELDOUT=6,no_actual_noise_overlap=True,no_execution=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
