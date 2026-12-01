"""D1 membership only on original native case/WorldLock/STOP; no model service."""
from pathlib import Path
from v94_r4_experience_prepare import read,ref,sha
from v94_r4_experience_entry_repair import historical_ref
from v94_r4_experience_native import UNTOUCHED
import v914_native_entry as original


def role(reg):
    assert reg['plan']==original.PLAN and reg['v914_role']in('D1_FIXED_NONCONTACT_RESPONSE','D1_D3_FIXED_NONCONTACT_SUCCESSOR','D3_F2_FIXED_RESPONSE_REPLICATION')
    r=original.pinned(reg['v914_roster']);g=original.pinned(r['actual_grant'])
    assert g['actual_grant']and g['plan_SHA']==original.PLAN and g['remaining_discovery_caps']['D1']==4
    count=2 if reg['v914_role']=='D3_F2_FIXED_RESPONSE_REPLICATION'else 4
    assert r['caps']==dict(starts=count,ticks=6203*count,requests=0,components=0)
    assert len(r['cards'])==count and [c['id']for c in r['cards']]==[c['id']for c in reg['schedule']]
    if reg['v914_role']=='D1_D3_FIXED_NONCONTACT_SUCCESSOR':
        assert [c['scientific_role']for c in r['cards']]==['D3','D1','D1','D1']
        assert r['accounting']['D1_total_starts_max']==4 and r['accounting']['D3_starts_max']==1
        assert g['remaining_discovery_caps']['D3']==4
    if reg['v914_role']=='D3_F2_FIXED_RESPONSE_REPLICATION':
        assert r['actual_D1_starts_before_stage']==4 and r['actual_D3_starts_before_stage']==1
        assert all(c['scientific_role']=='D3'and c['family']=='F2'for c in r['cards'])
        assert g['remaining_discovery_caps']['D3']==4 and r['D3_starts_max_after_stage']==3
    assert original.pinned(r['risk_review'])['D1_far_field_scope_admitted']
    return r


def fields(template,reg,row):
    r=role(reg);card=next(c for c in r['cards']if c['id']==row['id']);s=original.pinned(card['source_teacher_spec'])
    condition=dict(s['mobile_condition'],method=template['mobile_condition']['method'],reset=card['reset'],
        seed=card['reset'],collection_episode=card['id'])
    frozen=dict(template['frozen_files']);del frozen[template['model_path']];frozen[s['model_path']]=card['source_scene']['sha256']
    f=dict(collection_split='RESPONSE_DIAGNOSTIC_NOT_TRAIN',evaluation_split='V914_FIXED_NONCONTACT',
        collection_contract='V914_D1_FIXED_ONE_H40_TWO_P10_NO_NEURAL_NO_TEACHER',panel_entry_id=card['id'],
        mobile_condition=condition,model_path=s['model_path'],frozen_files=frozen,task_instruction_id='HOLD-blue',
        language=s['language'],multitask_geometry=s['multitask_geometry'],comparison_place_layout='V914_D1_MEMBERSHIP_ONLY',
        v914_condition_role='D1_PROBE',new_model_generations_budget=0,
        v914_probe=dict(d_m=card['d_m'],models=r['models'],max_atoms=20))
    item=dict(id=card['id'],instruction='HOLD-blue',role='STUDENT',arm=template['arm'],condition=condition,
        geometry=s['multitask_geometry'],scene=card['source_scene'])
    return f,item


def validate(spec,reg,row,historical):
    source,base,template=historical_ref();assert historical==base and spec['comparison_original_case']==source
    f,item=fields(template,reg,row);assert all(spec[k]==v for k,v in f.items())
    assert all(spec[k]==template[k]for k in UNTOUCHED)
    assert original.pinned(spec['registered_panel'])==[item]and spec['interface_comparison_link']=='L1'
    authority=original.pinned(spec['sim_only_project_authorization']);r=role(reg)
    assert authority['actual_V914_user_allocation']==r['actual_grant']and authority['V914_roster']==reg['v914_roster']


def entry():
    # Reuse the exact case_main and source loaders. Only upper role and episode change.
    m=original.entry();m.comparison_manifest=lambda reg:dict(checkpoint_sha256='D1_NO_NEURAL_MODEL',models=role(reg)['models'])
    m.v4_panel_rows=lambda reg:(role(reg)and reg['schedule']);m.validate_place_case=validate
    scope=m.place_scope_source
    def d1_scope(body):
        value=scope(body);old="0 if spec.get('v914_condition_role')=='TEACHER' else"
        assert value.count(old)==1
        return value.replace(old,"0 if spec.get('v914_condition_role') in ('TEACHER','D1_PROBE') else")
    m.place_scope_source=d1_scope;load=m.load_code
    def d1_load(spec,relative,transform,module):
        digest=load(spec,relative,transform,module)
        if relative==m.V6:
            from v914_probe_episode import episode
            module.episode=episode
        return digest
    m.load_code=d1_load
    return m
