"""V9.14 task membership on the same qualified physical executor and STOP."""
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys
from v94_r4_experience_prepare import read,ref,sha
from v94_r4_experience_native import UNTOUCHED,LAUNCHER
from v94_r4_experience_entry_repair import historical_ref

PLAN='0d3bc20e6db191fcd80bad64043fe3ad87a4275c'


def pinned(r):
    p=Path(r['path']);assert sha(p)==r['sha256'];return read(p)


def role(reg):
    assert reg['plan']==PLAN and reg['v914_role']=='D0_TEACHER_B0_COMPLETE_TASK'
    r=pinned(reg['v914_roster']);g=pinned(r['actual_grant'])
    assert g['actual_grant']and g['plan_SHA']==PLAN
    assert r['caps']==dict(starts=8,ticks=285624,requests=480,components=1440)
    assert len(r['cards'])==8 and [c['id']for c in r['cards']]==[x['id']for x in reg['schedule']]
    assert g['new_native_max_all_roles']==60 and g['V913_prior_native_starts']==0
    return r


def component_manifest(reg,original=None):
    r=role(reg)
    for k in ['Control_complete','Control_inference','head_binding','head_complete']:pinned(r['behavior'][k])
    for p in r['Teacher_sources'].values():assert sha(Path(p['path']))==p['sha256']
    identity=hashlib.sha256(__import__('json').dumps(dict(behavior=r['behavior'],Teacher=r['Teacher_sources']),sort_keys=True).encode()).hexdigest()
    return dict(checkpoint_sha256=identity,actual_component_references=r['behavior'],
        Teacher_sources=r['Teacher_sources'],role='V914_REGISTERED_TASK_CONDITION_BUNDLE',
        Teacher_is_not_autonomous_student=True,no_old_negative_gate_reclassified=True)


def case_fields(original,reg,row):
    r=role(reg);card=next(c for c in r['cards']if c['id']==row['id']);teacher=pinned(card['source_teacher_spec'])
    assert teacher['collection_split']=='TRAIN'and sha(Path(teacher['model_path']))==card['source_scene']['sha256']
    assert teacher['policy_from_world']==original['policy_from_world']
    assert card['scene_name']!='CHV1-TRAIN-F2-G00'and not card['Teacher_takeover']
    condition=dict(teacher['mobile_condition'],method=original['mobile_condition']['method'],reset=card['reset'],
        seed=card['reset'],collection_episode=card['id'])
    frozen=dict(original['frozen_files']);del frozen[original['model_path']];frozen[teacher['model_path']]=card['source_scene']['sha256']
    fields=dict(collection_split='TASK_DIAGNOSTIC_NOT_TRAIN',evaluation_split='V914_EXPOSED_TRAIN_TASK_DIAGNOSTIC',
        collection_contract='V914_COMPLETE_TEACHER_OR_AUTONOMOUS_B0_NO_INTERVENTION',panel_entry_id=card['id'],
        mobile_condition=condition,model_path=teacher['model_path'],frozen_files=frozen,
        task_instruction_id='HOLD-blue',language=teacher['language'],multitask_geometry=teacher['multitask_geometry'],
        comparison_place_layout='V914_D0_TASK_MEMBERSHIP_ONLY',v914_condition_role=card['condition_role'],
        new_model_generations_budget=120 if card['condition_role']=='B0' else 0)
    if card['condition_role']=='B0':fields['comparison_policy_seed']=card['policy_seed']
    # The original ABI panel role routes the unchanged M_FREE physical adapter.
    # Actual algorithmic Teacher versus autonomous policy is explicit separately.
    item=dict(id=card['id'],instruction='HOLD-blue',role='STUDENT',arm=original['arm'],condition=condition,
        geometry=teacher['multitask_geometry'],scene=card['source_scene'])
    return fields,item


def validate_case(spec,reg,row,historical):
    original_ref,base,template=historical_ref();assert historical==base and spec['comparison_original_case']==original_ref
    fields,item=case_fields(template,reg,row)
    assert all(spec[k]==v for k,v in fields.items())and all(spec[k]==template[k]for k in UNTOUCHED)
    assert pinned(spec['registered_panel'])==[item]and spec['interface_comparison_link']=='L1'
    a=pinned(spec['sim_only_project_authorization']);r=role(reg)
    assert a['actual_V914_user_allocation']==r['actual_grant']and a['V914_roster']==reg['v914_roster']
    assert spec['max_ticks']==35703 and spec['policy_queries']==120 and spec['new_optimizer_updates_budget']==0
    if spec['v914_condition_role']=='TEACHER':assert 'comparison_policy_seed'not in spec


def entry():
    assert sha(LAUNCHER)=='904f54907cf46b19cd025c24294ab98b3fcd259ded248df2edf8a2ffd04a0bae'
    sys.path.insert(0,str(LAUNCHER.parent));s=importlib.util.spec_from_file_location('v914_original_physical_executor',LAUNCHER)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    m.V4_PLAN=PLAN;m.comparison_manifest=component_manifest;m.v4_panel_rows=lambda reg:(role(reg)and reg['schedule']);m.validate_place_case=validate_case
    old_scope=m.place_scope_source
    def scope(original):
        body=old_scope(original);old="or spec['new_model_generations_budget']!=(spec['policy_queries'] if student else 0)"
        assert body.count(old)==1
        return body.replace(old,"or spec['new_model_generations_budget']!=(0 if spec.get('v914_condition_role')=='TEACHER' else spec['policy_queries'] if student else 0)")
    m.place_scope_source=scope
    original_load=m.load_code
    def load(spec,relative,transform,module):
        digest=original_load(spec,relative,transform,module)
        if relative==m.V6 and spec['v914_condition_role']=='TEACHER':
            from go2arx5_vla.world_model import multitask_teacher_episode_v6 as teacher
            r=role(read(Path(spec['comparison_registration']['path'])))
            assert sha(Path(teacher.__file__))==r['Teacher_sources']['episode']['sha256']
            module.episode=teacher.episode
        return digest
    m.load_code=load
    source=inspect.getsource(m.worker_main)
    before='self.model = provider_from_manifest(path,manifest,receiver["model"],\n                                                data,receiver["tokenizer"]["path"])'
    assert source.count(before)==1;patched=source.replace(before,'self.model = v914_provider_factory(spec)')
    def factory(worker):
        from v914_provider import Provider
        r=pinned(worker['v914_roster']);return Provider(Path(worker['v914_root']),r,Path(worker['campaign_root'])/'COMPONENT_CALLS.jsonl')
    m.v914_provider_factory=factory;exec(compile(patched,'<V914-existing-IPC-factory-only>','exec'),m.__dict__)
    m.v914_worker_source_SHA256=hashlib.sha256(patched.encode()).hexdigest()
    return m
