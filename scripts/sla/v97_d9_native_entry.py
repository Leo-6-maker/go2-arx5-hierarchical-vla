"""D9 approved auxiliary membership and upper episode over the original physical entry."""
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys
from v94_r4_experience_prepare import read,ref,sha
from v94_r4_experience_native import UNTOUCHED,LAUNCHER
from v94_r4_experience_entry_repair import historical_ref

PLAN='f4d3d07643cc294998020aa0e42701ccb366f671'


def pinned(r):
    p=Path(r['path']);assert sha(p)==r['sha256'];return read(p)


def role(reg):
    assert reg['plan']==PLAN and reg['v97_role']=='D9_ASSISTED_NOT_NATURAL'
    r=pinned(reg['v97_roster']);g=pinned(r['actual_grant']);p=pinned(r['approved_proposal'])
    if r.get('v910_collection_only'):
        assert g['actual_grant']and g['V910_actual_task_grant']
        assert g['approved_proposal_SHA']=='c74b489d9057ae519a71d0b4231a2fd3b0894cbc'
        assert g['engineering_role']=='V910_ENGINEERING'and g['engineering_aggregate_caps_unbounded']
        assert p['collection']['current_user_task_is_authorization_source_to_bind']
        i=r['collection_card_index'];assert i==g['collection_card_index']and i in(0,1,2)
        old=pinned(r['original_roster'])
        first=dict(old['cards'][0],id='V99_D9_F1_COLLECT_ONLY_QUAL_01',policy_seed=531987000,
            source_unused_V96_slot='V910_ADDITIONAL_COLLECTION_QUAL_01',source_slot_scene='NEW_SCIENTIFIC_SLOT_NOT_CRITIC')
        expected=[first]+old['cards'][1:]
        assert r['cards']==expected[i:i+1]
        assert r['caps']==g['finite_callable_caps']==dict(requests=40,components=120,GPU_seconds=p['collection']['card_order'][i]['initial_GPU_window_seconds'])
        assert [c['id']for c in r['cards']]==[c['id']for c in reg['schedule']]
        return r
    if r.get('v99_A2_qualification'):
        assert g['actual_grant']and g['V99_A2_actual_scientific_grant']
        assert g['approved_proposal_SHA']=='b1705aa452662f331a28ccfd8487cca32cc77c3c'
        assert not p['actual_grant']and p['chosen_candidate']=='A2_LOCAL_TIMING'
        old=pinned(r['original_roster'])
        first=dict(old['cards'][0],id='V99_D9_F1_A2_QUAL_01',policy_seed=531986000,
            source_unused_V96_slot='V99_ADDITIONAL_A2_NATIVE_01',source_slot_scene='NEW_SCIENTIFIC_SLOT_NOT_CRITIC')
        assert r['cards']==[first]+old['cards'][1:]
        assert r['caps']==dict(requests=120,components=360,GPU_seconds=5400)
        assert [c['id']for c in r['cards']]==[c['id']for c in reg['schedule']]
        assert all(c['new_World_only']and c['new_scene']!='CHV1-TRAIN-F2-G00'for c in r['cards'])
        return r
    if r.get('v99_T1_qualification'):
        assert g['actual_grant']and g['V99_actual_scientific_grant']
        assert g['approved_proposal_SHA']=='0c9dcca668320a3dfdbc4655c1cbb61d5e934ca5'
        assert p['card']['id']=='V99_D9_F1_T1_QUAL_01'and not p['actual_grant']
        old=pinned(r['original_roster'])
        expected=dict(old['cards'][0],id=p['card']['id'],policy_seed=531985000,
            source_unused_V96_slot='V99_ADDITIONAL_NATIVE_01',source_slot_scene='NEW_SCIENTIFIC_SLOT_NOT_CRITIC')
        assert r['cards']==[expected]and r['caps']==dict(requests=40,components=120,GPU_seconds=1800)
        assert g['card']==p['card']and g['approved_proposal']==r['approved_proposal']
        assert [c['id']for c in r['cards']]==[c['id']for c in reg['schedule']]
        return r
    assert g['actual_grant']and g['V97_actual_scientific_grant']and g['approved_plan_SHA']==PLAN
    assert r['caps']==dict(requests=120,components=360,GPU_seconds=6000)
    if r.get('clock_successor'):
        successor=pinned(r['clock_successor'])
        assert g['clock_successor_explicitly_approved'] and g['D9_native_starts']==4
        assert successor['new_card']['id']=='V97_D9_F1_CLOCK_SUCCESSOR_01'
        expected=[dict(c,execution_authorized=True)for c in p['all_new_native_ids'][:3]]
        expected[0]=dict(expected[0],id='V97_D9_F1_CLOCK_SUCCESSOR_01',
            source_unused_V96_slot='V95X_F7B_DATA_05',source_slot_scene='CHV1-TRAIN-F2-G07',policy_seed=531984000)
        assert r['cards']==expected and len(r['cards'])==3
        assert g['native_starts']==8 and g['native_ticks']==285624
        assert g['D9_combo_queries']==160 and g['D9_components']==480
    else:
        assert g['D9_native_starts']==len(r['cards'])==3
        assert [c['id']for c in r['cards']]==[c['id']for c in p['all_new_native_ids'][:3]]
    assert [c['id']for c in r['cards']]==[c['id']for c in reg['schedule']]
    assert all(c['new_World_only']and c['new_scene']!='CHV1-TRAIN-F2-G00'for c in r['cards'])
    return r


def component_manifest(reg,original=None):
    r=role(reg);b=r['behavior']
    for k in ['Control_complete','Control_inference','head_binding','head_complete']:pinned(b[k])
    identity=hashlib.sha256(__import__('json').dumps(b,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert reg['comparison_model']==dict(path=str(Path(b['Control_inference']['path']).parent),sha256=b['Control_inference']['sha256'])
    return dict(checkpoint_sha256=identity,actual_component_references=b,role='V97_D9_ASSISTED_NOT_NATURAL',
        no_old_release_promotion=True,all_lower_control_frozen=True)


def case_fields(original,reg,row):
    roster=role(reg);card,=[x for x in roster['cards']if x['id']==row['id']]
    bindings=pinned(roster['source_bindings'])[card['id']];teacher=pinned(bindings['Teacher_spec'])
    assert teacher['collection_split']=='TRAIN'and teacher['mobile_condition']['mode']=='M_FREE'
    assert sha(Path(teacher['model_path']))==card['scene_SHA256']
    assert row['policy_seed']==card['policy_seed']and row['link']=='L1'and row.get('jaw_bridge')is None
    assert original['policy_from_world']==teacher['policy_from_world']
    condition=dict(teacher['mobile_condition'],method=original['mobile_condition']['method'],reset=card['reset'],
        seed=card['reset'],collection_episode=card['id'])
    frozen=dict(original['frozen_files']);del frozen[original['model_path']];frozen[teacher['model_path']]=card['scene_SHA256']
    fields=dict(collection_split='TRAIN'if card['head_split']=='TRAIN'else'CORRECTION_HELDOUT',
        evaluation_split='V97_AUXILIARY_CORRECTION',collection_contract='V97_D9_REAL_STUDENT_PRESTATE_CORRECTION',
        panel_entry_id=card['id'],mobile_condition=condition,model_path=teacher['model_path'],frozen_files=frozen,
        task_instruction_id='HOLD-blue',language=teacher['language'],multitask_geometry=teacher['multitask_geometry'],
        comparison_policy_seed=card['policy_seed'],comparison_place_layout='V97_D9_AUXILIARY_NOT_AUTONOMOUS',
        v97_role='D9_ASSISTED_NOT_NATURAL',v97_head_split=card['head_split'],v97_allocation=roster['actual_grant'])
    item=dict(id=card['id'],instruction='HOLD-blue',role='STUDENT',arm=original['arm'],condition=condition,
        geometry=teacher['multitask_geometry'],scene=dict(path=teacher['model_path'],sha256=card['scene_SHA256']))
    return fields,item


def validate_case(spec,reg,row,historical):
    oldref,base,template=historical_ref();assert historical==base and spec['comparison_original_case']==oldref
    fields,item=case_fields(template,reg,row)
    assert all(spec[k]==v for k,v in fields.items())and all(spec[k]==template[k]for k in UNTOUCHED)
    assert pinned(spec['registered_panel'])==[item]
    assert spec['comparison_model']==reg['comparison_model']and spec['interface_comparison_link']=='L1'
    a=pinned(spec['sim_only_project_authorization']);r=role(reg)
    assert a['actual_V97_user_allocation']==r['actual_grant']and a['V97_roster']==reg['v97_roster']
    assert a['new_scientific_role']=='V97_D9_ASSISTED_CORRECTION_NOT_NATURAL'
    assert spec['max_ticks']==35703 and spec['policy_queries']==120 and spec['new_optimizer_updates_budget']==0
    if r.get('v99_T1_qualification'):
        assert spec['actual_scientific_role']=='V99_T1_F1_QUAL_ONLY'
        assert spec['new_model_generations_budget']==40
    if r.get('v99_A2_qualification'):
        assert spec['actual_scientific_role']=='V99_A2_D9_F1_THEN_F2'
        assert spec['new_model_generations_budget']==40
    if r.get('v910_collection_only'):
        assert spec['actual_scientific_role']=='V910_COLLECTION_ONLY'
        assert spec['new_model_generations_budget']==40


def entry():
    assert sha(LAUNCHER)=='904f54907cf46b19cd025c24294ab98b3fcd259ded248df2edf8a2ffd04a0bae'
    sys.path.insert(0,str(LAUNCHER.parent))
    s=importlib.util.spec_from_file_location('v97_original_physical_executor',LAUNCHER)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    m.V4_PLAN=PLAN;m.comparison_manifest=component_manifest;m.v4_panel_rows=lambda reg:(role(reg)and reg['schedule'])
    m.validate_place_case=validate_case
    original_scope_source=m.place_scope_source
    def scope_source(original):
        body=original_scope_source(original)
        before="or spec['new_model_generations_budget']!=(spec['policy_queries'] if student else 0)"
        assert body.count(before)==1
        return body.replace(before,"or spec['new_model_generations_budget']!=(40 if spec.get('actual_scientific_role') in ('V99_T1_F1_QUAL_ONLY','V99_A2_D9_F1_THEN_F2','V910_COLLECTION_ONLY') else spec['policy_queries'] if student else 0)")
    m.place_scope_source=scope_source
    original_load=m.load_code
    def load(spec,relative,transform,module):
        digest=original_load(spec,relative,transform,module)
        if relative==m.V6:
            from v97_d9_episode import episode
            original_episode=module.episode
            module.v97_original_episode=original_episode
            module.episode=lambda adapter:episode(module,adapter)
        return digest
    m.load_code=load
    source=inspect.getsource(m.worker_main)
    before='self.model = provider_from_manifest(path,manifest,receiver["model"],\n                                                data,receiver["tokenizer"]["path"])'
    assert source.count(before)==1
    patched=source.replace(before,'self.model = v97_provider_factory(spec)')
    def factory(worker):
        from v97_d9_provider import Provider
        r=pinned(worker['v97_roster'])
        return Provider(Path(worker['v97_root']),r,Path(worker['campaign_root'])/'COMPONENT_CALLS.jsonl')
    m.v97_provider_factory=factory
    exec(compile(patched,'<V97-nonphysical-IPC-provider-only>','exec'),m.__dict__)
    m.v97_worker_source_SHA256=hashlib.sha256(patched.encode()).hexdigest()
    return m
