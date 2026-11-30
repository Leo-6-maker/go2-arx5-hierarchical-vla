"""V96 actual TRAIN membership over the original byte-pinned M38 physical executor."""
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys
from v94_r4_experience_prepare import read,ref,sha
from v94_r4_experience_native import UNTOUCHED,LAUNCHER
from v94_r4_experience_entry_repair import historical_ref

PLAN='1b8072ae8484c16a6801aa449219ae0056f784f8'


def pinned(r):
    p=Path(r['path']);assert sha(p)==r['sha256'];return read(p)


def role(reg):
    assert reg['plan']==PLAN and reg['v96_role']=='GUARDED_F7B_NATURAL_TRAIN'
    r=pinned(reg['v96_roster']);g=pinned(r['actual_grant']);plan=pinned(r['plan_registry'])
    assert g['actual_grant']and g['plan_SHA']==PLAN
    assert r['caps']==g['callable_caps']==plan['DATA19']['callable_cap']
    assert r['quarantine_suffixes']==g['quarantine_suffixes']==[3,14,18]
    assert r['source_proposal_not_permission']and r['any_physical_STOP_pauses_remainder']
    assert len(r['cards'])==16 and [x['id']for x in r['cards']]==[x['id']for x in reg['schedule']]
    assert [int(x['id'][-2:])for x in r['cards']]==g['callable_card_suffixes']
    assert all(c['scene_name']!='CHV1-TRAIN-F2-G00'for c in r['cards'])
    return r


def component_manifest(reg,original=None):
    r=role(reg);b=r['behavior']
    for key in ['head_binding','head_complete','Control_complete','Control_inference']:pinned(b[key])
    identity=hashlib.sha256(__import__('json').dumps(b,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert reg['comparison_model']==dict(path=str(Path(b['Control_inference']['path']).parent),sha256=b['Control_inference']['sha256'])
    return dict(checkpoint_sha256=identity,actual_component_references=b,role='F7_B250_TRAIN_ONLY_DIAGNOSTIC',
                old_release_science='NEGATIVE',no_old_R4_model_or_optimizer_substitution=True)


def case_fields(original,reg,row):
    roster=role(reg);card,=[c for c in roster['cards']if c['id']==row['id']]
    teacher=pinned(card['source_teacher_spec']);scene=card['source_scene']
    assert teacher['collection_split']=='TRAIN'and sha(Path(teacher['model_path']))==scene['sha256']
    assert original['policy_from_world']==teacher['policy_from_world']
    assert row['policy_seed']==card['policy_seed']and row['link']=='L1'and row.get('jaw_bridge')is None
    assert card['natural']and not card['Teacher_takeover']and card['scene_name']!='CHV1-TRAIN-F2-G00'
    condition=dict(teacher['mobile_condition'],method=original['mobile_condition']['method'],
                   reset=card['reset'],seed=card['reset'],collection_episode=card['id'])
    frozen=dict(original['frozen_files']);del frozen[original['model_path']];frozen[teacher['model_path']]=scene['sha256']
    fields=dict(collection_split='TRAIN',evaluation_split='TRAIN_GUARDED_V96',collection_contract='V96_F7B_GUARDED_NATURAL_TRAIN',
        panel_entry_id=card['id'],mobile_condition=condition,model_path=teacher['model_path'],frozen_files=frozen,
        task_instruction_id='HOLD-blue',language=teacher['language'],multitask_geometry=teacher['multitask_geometry'],
        comparison_policy_seed=card['policy_seed'],comparison_place_layout='V96_TRAIN_MEMBERSHIP_ONLY',
        v96_critic_role=card['critic_role'],v96_phase=card['phase'],v96_behavior='F7_B250_DIAGNOSTIC')
    item=dict(id=card['id'],instruction='HOLD-blue',role='STUDENT',arm=original['arm'],condition=condition,
              geometry=teacher['multitask_geometry'],scene=scene)
    return fields,item


def validate_case(spec,reg,row,historical):
    original_ref,base,template=historical_ref();assert historical==base and spec['comparison_original_case']==original_ref
    fields,item=case_fields(template,reg,row)
    assert all(spec[k]==v for k,v in fields.items())and all(spec[k]==template[k]for k in UNTOUCHED)
    assert pinned(spec['registered_panel'])==[item]
    assert spec['comparison_model']==reg['comparison_model']and spec['interface_comparison_link']=='L1'
    authority=pinned(spec['sim_only_project_authorization']);roster=role(reg)
    assert authority['actual_V96_user_allocation']==roster['actual_grant']and authority['V96_roster']==reg['v96_roster']
    assert authority['new_scientific_role']=='V96_GUARDED_NATURAL_TRAIN_NO_RELEASE_PROMOTION'
    assert spec['max_ticks']==35703 and spec['policy_queries']==120 and spec['new_optimizer_updates_budget']==0


def entry():
    assert sha(LAUNCHER)=='904f54907cf46b19cd025c24294ab98b3fcd259ded248df2edf8a2ffd04a0bae'
    sys.path.insert(0,str(LAUNCHER.parent))
    s=importlib.util.spec_from_file_location('v96_original_physical_executor',LAUNCHER)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    m.V4_PLAN=PLAN;m.comparison_manifest=component_manifest
    m.v4_panel_rows=lambda reg:(role(reg)and reg['schedule']);m.validate_place_case=validate_case
    # Same nonphysical model-factory seam as V95. No physical function/source edits.
    source=inspect.getsource(m.worker_main)
    before='self.model = provider_from_manifest(path,manifest,receiver["model"],\n                                                data,receiver["tokenizer"]["path"])'
    assert source.count(before)==1
    patched=source.replace(before,'self.model = v96_provider_factory(spec)')
    def factory(worker):
        from v96_f7b_provider import Provider
        r=pinned(worker['v96_roster'])
        assert worker['v96_root']==str(Path(r['actual_grant']['path']).parents[1])
        return Provider(Path(worker['v96_root']),r,Path(worker['campaign_root'])/'COMPONENT_CALLS.jsonl')
    m.v96_provider_factory=factory
    exec(compile(patched,'<V96-native-IPC-model-factory-only>','exec'),m.__dict__)
    m.v96_worker_source_SHA256=hashlib.sha256(patched.encode()).hexdigest()
    return m
