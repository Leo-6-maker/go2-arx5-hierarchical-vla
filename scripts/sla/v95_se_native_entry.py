"""Explicit TRAIN-only F7-B membership over the unchanged original native executor.

This module qualifies entry fields only. It does not dispatch physics or turn
the failed F7 release gates into a pass. The first two native cards remain due.
"""
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys
from v94_r4_experience_prepare import read,ref,sha
from v94_r4_experience_native import UNTOUCHED,TEMPLATE_CASE,LAUNCHER
from v94_r4_experience_entry_repair import historical_ref

PLAN='648da95d57e44935e4237184b5e0ba9884037b6d'


def pinned(r):
    p=Path(r['path']);assert sha(p)==r['sha256'];return read(p)


def role(reg):
    assert reg['plan']==PLAN and reg['v95_role']=='F7_B_TRAIN_ONLY_SAFE_EXPLORATION'
    r=pinned(reg['v95_roster']);grant=pinned(r['actual_grant'])
    assert grant['actual_grant']and grant['plan_SHA']==PLAN
    assert r['exact_unused_original_round2_rebound']and r['R1_nine_unstarted_not_added']
    settlement=pinned(r['R4_first_round']);assert settlement['all_leases_closed']and settlement['original_R2_not_started']
    assert len(r['cards'])==12 and r['qualification_starts_included']==2
    assert [x['id']for x in r['cards']]==[x['id']for x in reg['schedule']]
    assert r['caps']['starts']==12 and r['caps']['ticks']==428436 and r['caps']['components']==4350
    return r


def component_manifest(reg,original=None):
    r=role(reg);b=r['behavior']
    for key in ['head_binding','head_complete','Control_complete','Control_inference']:
        pinned(b[key])
    identity=hashlib.sha256(__import__('json').dumps(b,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert reg['comparison_model']==dict(path=str(Path(b['Control_inference']['path']).parent),sha256=b['Control_inference']['sha256'])
    return dict(checkpoint_sha256=identity,actual_component_references=b,
                role='F7_B250_TRAIN_ONLY_DIAGNOSTIC',old_release_science='NEGATIVE',
                no_old_R4_model_or_optimizer_substitution=True)


def case_fields(original,reg,row):
    roster=role(reg);card,=[x for x in roster['cards']if x['id']==row['id']]
    scene=roster['scenes'][card['scene_index']];teacher=pinned(scene['teacher_spec'])
    assert teacher['collection_split']=='TRAIN'and sha(Path(teacher['model_path']))==scene['scene']['sha256']
    assert row['policy_seed']==card['policy_seed']and row['link']=='L1'and row.get('jaw_bridge')is None
    assert original['policy_from_world']==teacher['policy_from_world']and card['max_ticks']==35703 and card['maximum_queries']==120
    assert card['natural']and not card['Teacher_takeover']and not card['original_A_FAST_or_A_GATE_eligible']
    condition=dict(teacher['mobile_condition'],method=original['mobile_condition']['method'],reset=card['reset'],seed=card['reset'],collection_episode=card['id'])
    frozen=dict(original['frozen_files']);del frozen[original['model_path']];frozen[teacher['model_path']]=scene['scene']['sha256']
    fields=dict(collection_split='TRAIN',evaluation_split='TRAIN_SAFE_EXPLORATION',collection_contract='V95_F7B_TRAIN_ONLY_SAFE_EXPLORATION',
        panel_entry_id=card['id'],mobile_condition=condition,model_path=teacher['model_path'],frozen_files=frozen,
        task_instruction_id='HOLD-blue',language=teacher['language'],multitask_geometry=teacher['multitask_geometry'],
        comparison_policy_seed=card['policy_seed'],comparison_place_layout='V95_TRAIN_MEMBERSHIP_ONLY',
        v95_critic_role=card['critic_role'],v95_qualification_card=card['qualification_card'],v95_behavior='F7_B250_DIAGNOSTIC')
    item=dict(id=card['id'],instruction='HOLD-blue',role='STUDENT',arm=original['arm'],condition=condition,
              geometry=teacher['multitask_geometry'],scene=scene['scene'])
    return fields,item


def validate_case(spec,reg,row,historical):
    original_ref,base,template=historical_ref()
    assert historical==base and spec['comparison_original_case']==original_ref
    fields,item=case_fields(template,reg,row)
    assert all(spec[k]==v for k,v in fields.items())and all(spec[k]==template[k]for k in UNTOUCHED)
    assert pinned(spec['registered_panel'])==[item]
    assert spec['comparison_model']==reg['comparison_model']and spec['interface_comparison_link']=='L1'
    authority=pinned(spec['sim_only_project_authorization']);roster=role(reg)
    assert authority['actual_V95_user_allocation']==roster['actual_grant']and authority['V95_roster']==reg['v95_roster']
    assert authority['new_scientific_role']=='TRAIN_ONLY_SAFE_EXPLORATION_NO_RELEASE_PROMOTION'
    assert spec['max_ticks']==35703 and spec['policy_queries']==120 and spec['new_optimizer_updates_budget']==0


def entry():
    assert sha(LAUNCHER)=='904f54907cf46b19cd025c24294ab98b3fcd259ded248df2edf8a2ffd04a0bae'
    sys.path.insert(0,str(LAUNCHER.parent))
    spec=importlib.util.spec_from_file_location('v95_original_physical_executor',LAUNCHER)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.V4_PLAN=PLAN;m.comparison_manifest=component_manifest
    m.v4_panel_rows=lambda reg:(role(reg)and reg['schedule'])
    m.validate_place_case=validate_case
    # Only replace the model factory inside the old NONPHYSICAL IPC pool.
    # case_main, runner, compiler, consume, STOP and all physical sources stay byte-pinned.
    source=inspect.getsource(m.worker_main)
    before='self.model = provider_from_manifest(path,manifest,receiver["model"],\n                                                data,receiver["tokenizer"]["path"])'
    after='self.model = v95_provider_factory(spec)'
    assert source.count(before)==1
    patched=source.replace(before,after)
    def factory(worker):
        from v95_f7b_experience_provider import Provider
        r=pinned(worker['v95_roster'])
        assert worker['v95_root']==str(Path(r['R4_first_round']['path']).parents[1])
        return Provider(Path(worker['v95_root']),r,Path(worker['campaign_root'])/'COMPONENT_CALLS.jsonl')
    m.v95_provider_factory=factory
    exec(compile(patched,'<V95-native-IPC-model-factory-only>','exec'),m.__dict__)
    m.v95_worker_source_SHA256=hashlib.sha256(patched.encode()).hexdigest()
    return m
