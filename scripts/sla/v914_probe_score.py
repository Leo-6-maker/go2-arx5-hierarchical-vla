"""Settle all probe starts and prelocked matched response gates; never refit."""
import argparse
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v911_motion import log


def run(root,stage_name='V914/D1_D3_01'):
    assert stage_name in('V914/D1_D3_01','V914/D3_F2_REPLICATION_01')
    out=root/stage_name;roster=read(out/'ROSTER.json');stage=read(out/'STAGE_CLOSE_ACTUAL.json')
    original=read(root/'V914/D1_04/STAGE_CLOSE_ACTUAL.json');byid={r['id']:r for r in stage['results']};p=roster['preregistered_decision']
    rows=[];loaded={}
    for card in roster['cards']:
        ident=card['id'];result=byid.get(ident)
        if result is None:rows.append(dict(id=ident,scientific_role=card['scientific_role'],status='NOT_STARTED'));continue
        folder=out/ident;initial=read(folder/'native-01/D1_PREINSTALL.private.json')
        record=read(folder/'RESULT.private.json');detail=record['detail']
        v=dict(id=ident,scientific_role=card['scientific_role'],family=card['family'],d_m=card['d_m'],
            actual_ticks=record['actual_native_integrations'],passed=result['passed'],unsafe=record['unsafe'],
            technical_failure=record['technical_failure'],result=ref(folder/'RESULT.private.json'),
            initial=ref(folder/'native-01/D1_PREINSTALL.private.json'),task_success_not_claimed=True)
        if detail:
            v.update(observed_delta_TCP_world_m={h:detail['states'][h]['delta_TCP_world_m']for h in ['150','500','1000']},
                predictions=initial['predictions'],confirmed_atoms=detail['consumed_task_atoms'])
        rows.append(v);loaded[card['family'],card['d_m']]=(initial,detail,record,result)
    pairs=[]
    for family in ['F1','F2']:
        if(family,0.)not in loaded or(family,.0025)not in loaded:
            pairs.append(dict(family=family,pair_complete=False,D2_admitted=False,reason='INCOMPLETE'));continue
        z,zd,zr,zs=loaded[family,0.];u,ud,ur,us=loaded[family,.0025]
        if not(zd and ud and zs['passed']and us['passed']):
            pairs.append(dict(family=family,pair_complete=False,D2_admitted=False,reason='QUALIFICATION_FAILURE'));continue
        A=np.asarray(z['actual_TCP']);B=np.asarray(u['actual_TCP']);R0=np.asarray(z['first_accepted_world_reference']);R1=np.asarray(u['first_accepted_world_reference'])
        initial_position=float(np.linalg.norm(A[:3,3]-B[:3,3]));initial_angle=float(np.linalg.norm(log(A[:3,:3]@B[:3,:3].T)))
        ref_position=float(np.linalg.norm(R0[:3,3]-R1[:3,3]));ref_angle=float(np.linalg.norm(log(R0[:3,:3]@R1[:3,:3].T)))
        match=bool(initial_position<=p['initial_TCP_position_match_m']and initial_angle<=p['initial_TCP_angle_match_rad']
            and ref_position<=p['initial_reference_match_m']and ref_angle<=p['initial_TCP_angle_match_rad']
            and abs(z['jaw_m'][0]-u['jaw_m'][0])<=p['initial_jaw_match_m'])
        actual={h:float(ud['states'][h]['delta_TCP_world_m'][2]-zd['states'][h]['delta_TCP_world_m'][2])for h in ['150','500']}
        tracking={}
        for name,pre,detail in [('ZERO',z,zd),('UP25',u,ud)]:
            # Both reference-relative tracking and actual-minus-initial effects
            # are reported; neither is substituted for a complete task result.
            command=np.asarray(pre['compiled_world']);achieved=np.array([detail['states'][str(50*k)]['TCP']for k in range(1,21)])
            tracking[name]=float(np.sqrt(np.mean(np.sum((achieved[:,:3,3]-command[1:21,:3,3])**2,axis=1))))
        common=dict(pair_complete=True,family=family,initial_position_difference_m=initial_position,initial_angle_difference_rad=initial_angle,
            initial_reference_position_difference_m=ref_position,initial_reference_angle_difference_rad=ref_angle,
            initial_match=match,actual_paired_z_effect_m=actual,tracking_RMS_m=tracking,
            tracking_worsening_m=tracking['UP25']-tracking['ZERO'],arm_gates={})
        for arm in ['P0','P6']:
            predicted={h:float(u['predictions'][arm][h]['predicted_delta_TCP_world_m'][2]-z['predictions'][arm][h]['predicted_delta_TCP_world_m'][2])for h in ['150','500']}
            support=all(pre['predictions'][arm][h]['in_support']for pre in [z,u]for h in ['150','500'])
            significant=actual['500']>=p['minimum_identifiable_pair_z_effect_m']
            opposite=actual['150'] < -p['minimum_identifiable_pair_z_effect_m']or actual['500']<0
            signs=all(actual[h]*predicted[h]>0 for h in ['150','500'])
            checks=dict(initial_match=match,all_original_native_and_ACK_pass=True,local_support=support,
                positive_identifiable_500ms=significant,no_opposite_response=not opposite,
                predicted_sign_matches_both_horizons=signs,
                tracking_not_clearly_worse=tracking['UP25']-tracking['ZERO']<=p['maximum_paired_tracking_RMS_worsening_m'])
            common['arm_gates'][arm]=dict(checks=checks,passed=all(checks.values()),predicted_paired_z_effect_m=predicted)
        common['D2_admitted']=all(a['passed']for a in common['arm_gates'].values());pairs.append(common)
    gates={arm:all(q.get('arm_gates',{}).get(arm,{}).get('passed',False)for q in pairs)for arm in ['P0','P6']}
    result=dict(schema='V914_FIXED_NONCONTACT_RESPONSE_SETTLEMENT',rows=rows,pairs=pairs,D2_arm_admitted=gates,
        D1_prior_technical_starts=1,D1_prior_technical_ticks=original['known_ticks'],
        new_stage_starts=len(stage['started']),D1_cumulative_starts=roster.get('actual_D1_starts_before_stage',1)+sum(c['scientific_role']=='D1'and c['id']in byid for c in roster['cards']),
        D3_cumulative_starts=roster.get('actual_D3_starts_before_stage',0)+sum(c['scientific_role']=='D3'and c['id']in byid for c in roster['cards']),
        stage_ticks=stage['known_ticks'],all_probe_ticks=roster.get('actual_probe_ticks_before_stage',original['known_ticks'])+stage['known_ticks'],
        all_task_first_starts=roster.get('actual_task_first_starts_before_stage',3)+len(stage['started']),
        all_task_first_ticks=roster.get('actual_task_first_ticks_before_stage',44256+original['known_ticks'])+stage['known_ticks'],
        model_calls=0,optimizer_updates=0,no_old_World_resumed=True,no_model_refit_or_parameter_retune=True,
        original_technical_failure_kept=True,prelocked_registry=ref(out/'ROSTER.json'),source=ref(Path(__file__)),
        positive_probe_is_local_not_task_or_broad_safety_proof=True)
    write(out/'RESPONSE_PROBE_ACTUAL.json',result)
    print('V914_FIXED_RESPONSE_SETTLEMENT',gates,'ticks',result['all_probe_ticks'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--stage',default='V914/D1_D3_01');a=p.parse_args();run(a.root,a.stage)
