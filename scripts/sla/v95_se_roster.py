"""Lock F7-B diagnostic round2 replacement only after real R4 settlement, no native launch."""
import argparse
from pathlib import Path
from v94_r4_experience_prepare import read,write,ref,sha


def run(root):
    grant=read(root/'V95/USER_ALLOCATION_ACTUAL.json')
    assert grant['actual_grant']and grant['plan_SHA']=='648da95d57e44935e4237184b5e0ba9884037b6d'
    settlement=read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')
    assert settlement['all_leases_closed']and settlement['original_R2_not_started']
    assert settlement['started']==3 and settlement['unstarted']==9
    assert not list((root/'V93').glob('REC_R4_ROUND02*'))
    old=read(root/'V93/REC_R4_PREP_01/ROSTER.json')
    inventory=read(root/'V93/D0_INVENTORY_02/ACTUAL.json')
    # First3 original critic TRAIN scenes by presealed identity; not reselected by F7 outcomes.
    selected=old['scenes'][:3]+[old['scenes'][4]]
    old_hashes={s['scene']['sha256']for s in old['scenes']}
    extra=sorted([e for e in inventory['rows']if e['task']=='HOLD-blue'and e['split']=='TRAIN'
                  and e['original_training_eligible']and e['source_scene_hash']not in old_hashes],key=lambda e:e['episode'])[0]
    sp=Path(extra['original_case'])/'EXECUTION_SPEC.json';rp=sp.parent/'RESULT.private.json'
    assert sha(sp)==extra['case_spec_SHA256']and sha(rp)==extra['case_result_SHA256']
    ts=read(sp);result=read(rp)
    assert ts['collection_split']=='TRAIN'and result['shutdown_clean']and result['detail']['score']['task_success']
    assert read(sp.parent/'control/LEASE.json')['status']=='CLOSED'
    scene=Path(ts['model_path']);assert sha(scene)==extra['source_scene_hash']
    selected.append(dict(episode_source=extra['episode'],family=extra['family'],teacher_spec=ref(sp),teacher_result=ref(rp),
                         scene=ref(scene),geometry=ts['multitask_geometry'],reset=ts['mobile_condition']['reset'],
                         source_reference_episode=extra['source_reference_episode']))
    scenes=[]
    for i,sc in enumerate(selected):
        value=dict(sc,scene_index=i,critic_role='TRAIN'if i<3 else'HELDOUT')
        pinned=read(Path(sc['teacher_spec']['path']))
        assert sha(Path(sc['teacher_spec']['path']))==sc['teacher_spec']['sha256']
        assert sha(Path(pinned['model_path']))==sc['scene']['sha256']
        assert pinned['mobile_condition']['mode']=='M_FREE'
        scenes.append(value)
    assert len({s['scene']['sha256']for s in scenes})==5
    assert {s['family']for s in scenes[:3]}=={'F1','F2'}
    # Two included qualification cards F1 then F2; no successful-task requirement.
    order=[0,2,1,0,2,1,3,4,3,4,3,4]
    cards=[]
    for i,index in enumerate(order):
        sc=scenes[index]
        cards.append(dict(id=f'V95_F7B_SE_R2_{i+1:02d}',within_round_order=i+1,scene_index=index,
                          critic_role=sc['critic_role'],family=sc['family'],task='HOLD-blue',reset=sc['reset'],
                          policy_seed=531950000+i*1000,max_ticks=35703,maximum_queries=120,
                          qualification_card=i<2,natural=True,Teacher_takeover=False,behavior='F7_B250_DIAGNOSTIC',
                          original_A_FAST_or_A_GATE_eligible=False))
    assert cards[0]['family']=='F1'and cards[1]['family']=='F2'
    caps=dict(starts=min(12,settlement['original_experience_remaining']['starts_global']),
              ticks=min(428436,settlement['original_experience_remaining']['ticks']),
              requests=min(1440,settlement['original_experience_remaining']['base_requests']),
              components=min(4350,settlement['original_experience_remaining']['components']),
              GPU_seconds=min(6*3600,settlement['original_experience_remaining']['GPU_seconds']))
    assert caps==dict(starts=12,ticks=428436,requests=1440,components=4350,GPU_seconds=21600)
    b=root/'V93/F7_B/HEAD_STATES_01';ctrl=root/'F4_CONTROL_STEP0250_STAGING';b_terminal=read(b/'TERMINAL.json')
    assert b_terminal['actual_formal_updates']==250
    out=root/'V95/SE0_01';assert not out.exists();out.mkdir(mode=0o700)
    value=dict(status='V95_USER_GRANTED_UNUSED_R2_ROLE_REBOUND_TO_F7B_PRELOCKED_CPU_NOT_PHYSICAL_ADMISSION',
          plan_SHA=grant['plan_SHA'],actual_grant=ref(root/'V95/USER_ALLOCATION_ACTUAL.json'),R4_first_round=ref(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json'),
          exact_unused_original_round2_rebound=True,original_R4_R2_must_not_be_started=True,R1_nine_unstarted_not_added=True,
          reason='Real R4 two-success/one-safety-failure/no heldout cannot meet value data gate; own frozen-Control behavior needed for jaw-only action credit.',
          behavior=dict(name='F7_B250_DIAGNOSTIC',head_binding=ref(b/'BINDING.json'),head_complete=ref(b/'STEP0250/COMPLETE.json'),
                        Control_complete=ref(ctrl/'SOURCE_COMPLETE.json'),Control_inference=ref(ctrl/'INFERENCE.json'),
                        decoder_SHA256='c4e342e4406902c4956a34e48f91043bb88c1729dff495c81e55ac37de6c8002',
                        old_scientific_gates='NEGATIVE_NOT_RELABELED',optimizer_during_collection=0),
          scenes=scenes,cards=cards,caps=caps,qualification_starts_included=2,
          first_two_rule='first clean safe full-chain qualification then second; both actual safe nonzero valid consumption before remaining10; task success not required',
          physical_STOP_rule='Any forbidden contact/hardSTOP/unknown state terminates original chain and suspends remainder; never lower threshold.',
          new_qualified_native_role_or_actual_interface_not_yet_claimed=True,
          original_R4_contact_scene_included_explicitly=True,
          prior_R4_contact_disclosure='Third R4 card (scene original index2) arm x5_link6 contacted blue object; F7 prospective firstF2 is this prelocked Teacher-feasible TRAIN scene, not outcome-selected safe scene. Must satisfy original physical entry and front qualification, STOP blocks remainder.',
          all_frozen_controls_original_G40_H40_P10_clock_and_STOP=True,
          new_model_calls=0,new_physics_ticks=0,new_optimizer_updates=0,source_SHA256=sha(Path(__file__)))
    write(out/'ROSTER.json',value)
    print('SE12_ROSTER_LOCKED_6TRAIN_6HELDOUT_FIRST_TWO_INCLUDED_NOT_NATIVE_ADMITTED')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
