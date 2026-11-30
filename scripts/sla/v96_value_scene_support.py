"""Strict mixed/own natural-episode scene admission; descriptive only, no value fit."""
import argparse
from collections import Counter,defaultdict
import copy
import json
from pathlib import Path
from v94_r4_experience_prepare import read,ref,sha,write


def pinned(reference):
    p=Path(reference['path']);assert sha(p)==reference['sha256'];return read(p)


def eligible(e,expected):
    if e['id']!=expected['id'] or e['scene_SHA256']!=expected['scene_SHA256']or e['critic_role']!=expected['critic_role']:
        raise ValueError('ORIGINAL_EPISODE_SCENE_OR_CRITIC_ROLE_CHANGED')
    return bool(e['closed']and e['natural']and not e['Teacher_takeover']and e['split']=='TRAIN'
                and e['behavior']==expected['behavior']and e['outcome']in['SUCCESS','FAILURE']
                and e['terminal_and_consumption_verified'])


def counts(episodes):
    return {r:{o:sum(e['critic_role']==r and e['outcome']==o for e in episodes)for o in ['SUCCESS','FAILURE']}
            for r in ['TRAIN','HELDOUT']}


def class_gate(c):
    return all(c[r][o]>=n for r,n in [('TRAIN',6),('HELDOUT',2)]for o in ['SUCCESS','FAILURE'])


def run(root):
    proposal=read(root/'V95/PROPOSED_NATURAL_DATA19_02/REGISTRY_PROPOSED.json')
    r4=pinned(proposal['source_R4_roster']);se=pinned(proposal['source_SE_roster'])
    comparison=read(root/'V96/ENTRY_02/COMPARISON.json');v96=pinned(comparison['v96_roster'])
    assert v96['quarantine_suffixes']==[3,14,18]
    # R4/SE roles remain their original registrations; V96 uses its actual grant.
    grant=pinned(v96['actual_grant']);assert grant['actual_grant']
    expected={};catalog={}
    for roster in [r4,se]:
        for s in roster['scenes']:
            scene=s['scene'];key=scene['sha256']
            info=dict(scene_SHA256=key,scene_name=Path(scene['path']).parent.name,
                      critic_role=s['critic_role'],family=s['family'])
            if key in catalog:assert catalog[key]==info
            catalog[key]=info
        for c in roster['cards']:
            s=roster['scenes'][c['scene_index']]
            expected[c['id']]=dict(id=c['id'],scene_SHA256=s['scene']['sha256'],critic_role=c['critic_role'],
                family=c['family'],behavior='R4_200_DIAGNOSTIC'if c['id'].startswith('V94_')else'F7_B250_DIAGNOSTIC')
    for c in v96['cards']:
        key=c['source_scene']['sha256']
        assert key in catalog and catalog[key]['critic_role']==c['critic_role']and catalog[key]['family']==c['family']
        expected[c['id']]=dict(id=c['id'],scene_SHA256=key,critic_role=c['critic_role'],family=c['family'],behavior='F7_B250_DIAGNOSTIC')
    sources=[root/'V95/R4_REAL_REPLAY_01/EPISODES.json',root/'V95/SE_REAL_REPLAY_02/EPISODES.json',
             root/'V96/RECAP_REAL_ARCHIVE_01/EPISODES.json']
    cards={x['id']:x for x in read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')['cards']}
    for p in [root/'V95/SE_QUALIFICATION_01/STAGE_CLOSE_ACTUAL.json',root/'V96/ENTRY_02/STAGE_CLOSE_ACTUAL.json']:
        for x in read(p)['results']:assert x['id']not in cards;cards[x['id']]=x
    actual=[];seen=set()
    for source in sources:
        for e in read(source):
            assert e['id']not in seen;seen.add(e['id']);assert e['id']in expected
            locked=expected[e['id']];assert eligible(e,locked)
            card=cards[e['id']];result=pinned(card['result']);spec=pinned(card['spec'])
            case=Path(card['result']['path']).parent
            assert read(case/'control/LEASE.json')['status']=='CLOSED'and result['shutdown_clean']and not result['technical_failure']
            assert spec['collection_split']=='TRAIN'and spec['frozen_files'][spec['model_path']]==e['scene_SHA256']
            assert spec['mobile_condition']['family']==locked['family']
            assert result['trace_audit']['status']=='RECORDED_TRACE_CHECKS_PASS'
            assert not result['trace_audit']['errors']and not result['trace_audit']['missing']
            if result['unsafe']:
                assert e['outcome']=='FAILURE'and result['physics_stops']and result['trace_audit']['integrations_after_first_STOP']==0
            else:assert bool((result.get('detail')or{}).get('task_success'))==(e['outcome']=='SUCCESS')
            actual.append(dict(e,family=locked['family'],scene_name=catalog[e['scene_SHA256']]['scene_name'],
                               result=card['result'],spec=card['spec'],source_episode_archive=ref(source),
                               unsafe_terminal=bool(result['unsafe']),value_legal_prefix_only=True,Actor_label_admitted=False))
    assert len(actual)==8 and len(seen)==8
    train_scenes={k for k,v in catalog.items()if v['critic_role']=='TRAIN'}
    heldout_scenes={k for k,v in catalog.items()if v['critic_role']=='HELDOUT'}
    assert not train_scenes&heldout_scenes and len(train_scenes)==4 and len(heldout_scenes)==2
    folds=[]
    for scene in sorted(train_scenes):
        training=[e for e in actual if e['critic_role']=='TRAIN'and e['scene_SHA256']!=scene]
        validation=[e for e in actual if e['critic_role']=='TRAIN'and e['scene_SHA256']==scene]
        assert not{e['scene_SHA256']for e in training}&{e['scene_SHA256']for e in validation}
        classes=Counter(e['outcome']for e in training)
        folds.append(dict(excluded_scene=catalog[scene],training_episode_ids=[e['id']for e in training],
                          validation_episode_ids=[e['id']for e in validation],
                          training_classes=dict(classes),both_training_classes_present=bool(classes['SUCCESS']and classes['FAILURE'])))
    groups=defaultdict(Counter)
    for e in actual:
        groups[(e['behavior'],e['family'],e['scene_name'])][e['outcome']]+=1
    by_family={f:dict(Counter(e['outcome']for e in actual if e['family']==f))for f in ['F1','F2']}
    # This is an observed contingency, not a trained classifier or measured AUC.
    family_single_class=all(len(v)==1 for v in by_family.values())
    leave_family={f:dict(Counter(e['outcome']for e in actual if e['family']!=f))for f in ['F1','F2']}
    mixed=counts(actual);own=counts([e for e in actual if e['behavior']=='F7_B250_DIAGNOSTIC'])
    c=actual[0];test=expected[c['id']]
    for key,value in [('split','DEV'),('Teacher_takeover',True),('outcome','CENSORED'),('closed',False)]:
        changed=dict(c,**{key:value});assert not eligible(changed,test)
    for key,value in [('scene_SHA256','changed'),('critic_role','HELDOUT')]:
        changed=dict(c,**{key:value})
        try:eligible(changed,test)
        except ValueError:pass
        else:raise AssertionError('SCENE_ROLE_TAMPER_ACCEPTED')
    output=root/'V96/VALUE_SCENE_SUPPORT_01';assert not output.exists();output.mkdir(mode=0o700)
    write(output/'EPISODES_WITH_ADMISSION.json',actual)
    d=dict(schema='V96_NATURAL_VALUE_WHOLE_SCENE_SUPPORT_CPU_ONLY',source=ref(Path(__file__)),
           episodes=ref(output/'EPISODES_WITH_ADMISSION.json'),source_episode_archives=[ref(p)for p in sources],
           original_scene_catalog=list(catalog.values()),four_preregistered_train_scene_folds=folds,
           no_train_heldout_scene_overlap=True,mixed_counts=mixed,own_F7B_before_Actor_credit_counts=own,
           mixed_class_gate_pass=class_gate(mixed),own_class_gate_pass=class_gate(own),
           all_four_fold_training_sets_have_both_classes=all(f['both_training_classes_present']for f in folds),
           value_ready=False,value_gate_MAE_AUC_not_measured=True,
           behavior_family_scene_contingency=[dict(behavior=k[0],family=k[1],scene=k[2],outcomes=dict(v))for k,v in sorted(groups.items())],
           family_contingency=by_family,observed_family_outcome_perfect_separation=family_single_class,
           leave_whole_family_class_coverage_diagnostic=leave_family,
           family_diagnostic_does_not_replace_or_change_original_four_scene_gate=True,
           no_classifier_or_value_fit_or_AUC_claim=True,
           fixtures=dict(DEV_excluded=True,takeover_excluded=True,censored_excluded=True,not_closed_excluded=True,
                         scene_or_role_tamper_rejected=True,fixture_data_never_admitted_as_actual=True),
           existing_G00_failure_return_preserved_but_quarantine_never_released=True,
           no_Teacher_or_DEV_reclassified=True,Actor_labels_admitted=0,
           model_calls=0,optimizer_updates=0,physics_ticks=0)
    write(output/'ACTUAL.json',d)
    print(json.dumps(dict(mixed=mixed,own=own,four_fold_class_presence=d['all_four_fold_training_sets_have_both_classes'],
                         family=by_family,value_ready=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
