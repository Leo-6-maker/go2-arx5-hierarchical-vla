"""Explicitly allocated F1-only C6/C0 pilot; original global D2 remains failed."""
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
from v94_r4_experience_prepare import read,ref,sha
from v94_r4_experience_entry_repair import historical_ref
from v94_r4_experience_native import UNTOUCHED
import v914_native_entry as old


def role(reg):
    assert reg['plan']==old.PLAN and reg['v914_role']=='F1_ONLY_RESPONSE_TASK'
    r=old.pinned(reg['v914_roster']);g=old.pinned(r['actual_grant']);allocation=old.pinned(r['F1_only_allocation'])
    assert g['actual_grant']and g['plan_SHA']==old.PLAN
    assert allocation['actual_grant']and allocation['proposal_commit']=='24c8d290ed4adfd6622324232868374d3ae8169e'
    assert allocation['native_starts_max']==2 and allocation['neural_components_total_max']==720
    if r.get('technical_successor'):
        assert allocation['technical_successor_proposal_commit']=='8b62bc18b8fa1e69b4763e9c219f7a99f4b107aa'
        assert old.pinned(r['actual_callsite_qualification'])['passed']
    assert r['caps']==dict(starts=2,ticks=71406,requests=240,components=720)
    assert [c['scientific_condition']for c in r['cards']]==['C6','C0']
    assert all(c['family']=='F1'and c['scene_name']=='CHV1-TRAIN-F1-G03'and c['reset']==1721046573 and c['policy_seed']==531914000 for c in r['cards'])
    assert [c['id']for c in r['cards']]==[x['id']for x in reg['schedule']]
    original=old.pinned(r['original_D2_response_gate']);assert not any(original['response_arms'].values())
    F1=next(p for p in original['qualified_pairs']if p['family']=='F1')
    assert F1['D2_admitted']and all(x['passed']for x in F1['arm_gates'].values())
    for p in r['ports']:assert old.pinned(p)['passed']
    assert sha(Path(r['selector_source']['path']))==r['selector_source']['sha256']
    return r


def manifest(reg,original=None):
    r=role(reg)
    for k in ['Control_complete','Control_inference','head_binding','head_complete']:old.pinned(r['behavior'][k])
    assert sha(Path(r['models']['path']))==r['models']['sha256']
    identity=hashlib.sha256(json.dumps(dict(behavior=r['behavior'],models=r['models'],selector=r['selector_source']),sort_keys=True).encode()).hexdigest()
    return dict(checkpoint_sha256=identity,actual_component_references=r['behavior'],models=r['models'],
        role='APPROVED_F1_ONLY_C6_C0',original_global_D2_not_passed=True)


def fields(template,reg,row):
    r=role(reg);c=next(c for c in r['cards']if c['id']==row['id']);teacher=old.pinned(c['source_teacher_spec'])
    condition=dict(teacher['mobile_condition'],method=template['mobile_condition']['method'],reset=c['reset'],seed=c['reset'],collection_episode=c['id'])
    frozen=dict(template['frozen_files']);del frozen[template['model_path']];frozen[teacher['model_path']]=c['source_scene']['sha256']
    f=dict(collection_split='TASK_DIAGNOSTIC_NOT_TRAIN',evaluation_split='APPROVED_F1_ONLY_TASK_PILOT',
        collection_contract='FROZEN_VLA_PLUS_FIXED_RESPONSE_SELECTOR_NO_TEACHER',panel_entry_id=c['id'],mobile_condition=condition,
        model_path=teacher['model_path'],frozen_files=frozen,task_instruction_id='HOLD-blue',language=teacher['language'],
        multitask_geometry=teacher['multitask_geometry'],comparison_place_layout='V914_F1_ONLY_MEMBERSHIP',
        v914_condition_role='B0',v914_scientific_condition=c['scientific_condition'],
        comparison_policy_seed=c['policy_seed'],new_model_generations_budget=120)
    item=dict(id=c['id'],instruction='HOLD-blue',role='STUDENT',arm=template['arm'],condition=condition,
        geometry=teacher['multitask_geometry'],scene=c['source_scene'])
    return f,item


def validate(spec,reg,row,historical):
    source,base,template=historical_ref();assert historical==base and spec['comparison_original_case']==source
    f,item=fields(template,reg,row);assert all(spec[k]==v for k,v in f.items())
    assert all(spec[k]==template[k]for k in UNTOUCHED)
    assert old.pinned(spec['registered_panel'])==[item]and spec['interface_comparison_link']=='L1'
    authority=old.pinned(spec['sim_only_project_authorization']);r=role(reg)
    assert authority['actual_V914_user_allocation']==r['actual_grant']and authority['V914_roster']==reg['v914_roster']
    assert authority['actual_F1_only_allocation']==r['F1_only_allocation']


def provider(root,r,ledger):
    import v914_provider as module
    # Only scope/cap admission changes; inherited predict and weight loaders stay exact.
    source=textwrap.dedent(inspect.getsource(module.Provider.__init__))
    before="assert {k:role['caps'][k]for k in ['requests','components']}=={k:grant['D0_caps'][k]for k in ['requests','components']}and role['caps']['requests']==480 and role['caps']['components']==1440"
    assert source.count(before)==1
    after="assert role['caps']==dict(starts=2,ticks=71406,requests=240,components=720) and read_F1_allocation(role)['actual_grant']"
    source=source.replace(before,after);ns=dict(module.__dict__)
    ns['read_F1_allocation']=lambda role:old.pinned(role['F1_only_allocation'])
    exec(compile(source,'<V914-approved-F1-admission-only>','exec'),ns)
    cls=type('F1Provider',(module.Provider,),dict(__init__=ns['__init__']))
    return cls(root,r,ledger)


def qualified_episode_source(raw):
    from scripts.sla.m38_native_link_v1 import episode_source
    source=episode_source(raw)
    old_import='from scripts.sla.m38_native_link_v1 import compile_link'
    assert source.count(old_import)==1
    source=source.replace(old_import,'from v914_f1_native import live_compile_link as compile_link')
    call='                    program,evidence,speed = compile_link(adapter,prepared,sample,reference,response)'
    assert source.count(call)==1
    return source.replace(call,call+'\n                    if "v914_selected_d_m" not in evidence:\n                        raise RuntimeError("ACTUAL_SELECTOR_NOT_REACHED_BEFORE_INSTALL")')


def live_compile_link(adapter,prepared,sample,reference,response):
    from scripts.sla.m38_native_link_v1 import compile_link
    from v914_live_selector import Selector
    if not hasattr(adapter,'_v914_live_selector'):
        r=role(read(Path(adapter.spec['comparison_registration']['path'])))
        adapter._v914_live_selector=Selector(r['models'],'P6'if adapter.spec['v914_scientific_condition']=='C6'else'P0',compile_link)
    return adapter._v914_live_selector(adapter,prepared,sample,reference,response)


def install_pause_reader():
    """Keep original1s outer fresh-ACK wait and every original same-pause check."""
    import go2arx5_vla.world_model.fusion_paused_observation as f
    if hasattr(f,'_v914_transient_read_patch'):return f._v914_transient_read_patch
    source=inspect.getsource(f._after_pause)
    anchor='        value = _read_live_snapshot(adapter, "pause_ack.json", decode_json=True)'
    assert source.count(anchor)==1 and 'adapter.spin(1., fresh)'in source
    bound=source.replace(anchor,'        try:\n    '+anchor+'\n        except (FileNotFoundError, json.JSONDecodeError):\n            return False')
    ns=dict(f.__dict__);exec(compile(bound,'<V914-original-one-second-fresh-ACK-read-repair>','exec'),ns)
    assert not ns['_after_pause'].__code__.co_freevars
    # Keep imported aliases pointing at the same function object. Only the
    # predicate's transient read handling changes, never the physical clock.
    f._after_pause.__code__=ns['_after_pause'].__code__
    f._v914_transient_read_patch=dict(original_source_SHA256=hashlib.sha256(source.encode()).hexdigest(),
        bound_source_SHA256=hashlib.sha256(bound.encode()).hexdigest(),outer_wait_s=1.,
        no_cached_ACK_or_packet=True,no_reference_or_physics_write=True,
        original_same_pause_and_frozen_counters_unchanged=True)
    return f._v914_transient_read_patch


def entry():
    m=old.entry();m.comparison_manifest=manifest;m.v4_panel_rows=lambda reg:(role(reg)and reg['schedule']);m.validate_place_case=validate
    def factory(worker):
        reg=read(Path(worker['comparison_registration']['path']));r=role(reg)
        return provider(Path(worker['v914_root']),r,Path(worker['campaign_root'])/'COMPONENT_CALLS.jsonl')
    m.v914_provider_factory=factory;load=m.load_code
    def overlay(spec,relative,transform,module):
        result=load(spec,relative,qualified_episode_source if relative==m.V6 else transform,module)
        if relative==m.V6:
            install_pause_reader()
            assert 'v914_f1_native'in module.episode.__code__.co_names and 'live_compile_link'in module.episode.__code__.co_names
        return result
    m.load_code=overlay
    return m
