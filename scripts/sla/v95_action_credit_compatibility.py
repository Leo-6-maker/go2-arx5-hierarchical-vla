"""Action representability screening for a jaw-only policy; no causal-advantage claim."""
import numpy as np

POSITION_EQUIVALENCE_M=1e-4
ROTATION_EQUIVALENCE_RAD=np.deg2rad(.1)


def screen(actual, candidate, *, start_ticks, candidate_start_ticks, mode, candidate_mode,
           actual_ACK, candidate_compiler_verified, other_channels_semantically_equal,
           frame_and_units_equal, actual_supported, jaw_inverse_valid):
    """Inputs are consumed world SE(3) references, never achieved TCP or raw H40 suffix."""
    a=np.asarray(actual,np.float64);b=np.asarray(candidate,np.float64);support=np.asarray(actual_supported,bool)
    if a.shape!=(10,4,4)or b.shape!=a.shape or support.shape!=(10,):
        raise ValueError('TEN_CONSUMED_ATOM_WORLD_REFERENCE_POSES_REQUIRED')
    if not np.isfinite(a).all()or not np.isfinite(b).all()or not support.any():
        raise ValueError('FINITE_ACTUAL_SUPPORTED_CONSUMPTION_REQUIRED')
    for poses in [a,b]:
        if not np.allclose(poses[:,3,:],np.array([0,0,0,1.]),rtol=0,atol=1e-12):
            raise ValueError('SE3_HOMOGENEOUS_ROW_REQUIRED')
        R=poses[:,:3,:3]
        if not np.allclose(R@R.transpose(0,2,1),np.eye(3),rtol=0,atol=1e-8)or not np.allclose(np.linalg.det(R),1.,rtol=0,atol=1e-8):
            raise ValueError('PROPER_SO3_CONSUMED_REFERENCE_REQUIRED')
    t=np.asarray(start_ticks);u=np.asarray(candidate_start_ticks)
    if t.shape!=(10,)or u.shape!=(10,)or not np.array_equal(t,u)or not np.all(np.diff(t)==25):
        return dict(compatible=False,reason='CONSUMED_TIME_GRID_MISMATCH',Actor_label_eligible=False)
    if not(actual_ACK and candidate_compiler_verified and other_channels_semantically_equal and frame_and_units_equal
           and mode==candidate_mode=='M_FREE'and jaw_inverse_valid):
        return dict(compatible=False,reason='ACK_FRAME_MODE_OTHER_CHANNEL_OR_INVERSE_NOT_VERIFIED',Actor_label_eligible=False)
    position=np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=-1)
    relative=a[:,:3,:3]@b[:,:3,:3].transpose(0,2,1)
    # atan2 remains stable at zero and for the small preregistered angle.
    skew=np.stack([relative[:,2,1]-relative[:,1,2],relative[:,0,2]-relative[:,2,0],relative[:,1,0]-relative[:,0,1]],axis=-1)/2
    angle=np.arctan2(np.linalg.norm(skew,axis=-1),np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1))
    exact=np.array_equal(a[support],b[support])
    match=bool(np.all(position[support]<=POSITION_EQUIVALENCE_M)and np.all(angle[support]<=ROTATION_EQUIVALENCE_RAD))
    return dict(compatible=match,Actor_label_eligible=match,exact_semantic_reference_values=exact,
                max_position_difference_mm=float(position[support].max()*1000),max_SO3_difference_deg=float(np.rad2deg(angle[support]).max()),
                actual_supported_atoms=int(support.sum()),position_screen_mm=.1,SO3_screen_deg=.1,
                screen_is_not_physical_tolerance_or_task_success=True,not_strict_causal_jaw_identification=True)


def policy_support(episodes, transitions):
    eligible={e['id']:e for e in episodes if e['split']=='TRAIN'and e['natural']and not e['Teacher_takeover']and e['closed']
              and e['terminal_and_consumption_verified']and e['outcome']in['SUCCESS','FAILURE']}
    by={role:{outcome:set()for outcome in ['SUCCESS','FAILURE']}for role in ['TRAIN','HELDOUT']}
    close={0:[],1:[]}
    for t in transitions:
        if t['episode']not in eligible or not t['action_compatible']or not t['legally_consumed']:
            continue
        e=eligible[t['episode']]
        by[e['critic_role']][e['outcome']].add(t['episode'])
        # Phase is reporting-only data admission coverage, never an Actor feature.
        if e['critic_role']=='TRAIN'and t['phase_for_coverage_only']=='CLOSE'and t['advantage_indicator']in[0,1]:
            close[t['advantage_indicator']].append(t['episode'])
    counts={r:{o:len(s)for o,s in v.items()}for r,v in by.items()}
    cls=counts['TRAIN']['SUCCESS']>=6 and counts['TRAIN']['FAILURE']>=6 and counts['HELDOUT']['SUCCESS']>=2 and counts['HELDOUT']['FAILURE']>=2
    close_pass=all(len(close[i])>=12 and len(set(close[i]))>=3 for i in [0,1])
    return dict(policy_support_ready=cls and close_pass,episode_counts=counts,
                CLOSE_transitions={str(i):len(close[i])for i in [0,1]},CLOSE_distinct_episodes={str(i):len(set(close[i]))for i in [0,1]},
                actual_compatible_episode_gate=cls,CLOSE_both_advantage_class_gate=close_pass,
                R4_motion_not_substituted=True,shared_BC_AC_action_dataset_required=True)


def fixtures():
    x=np.repeat(np.eye(4)[None],10,axis=0);ticks=np.arange(10)*25
    kw=dict(start_ticks=ticks,candidate_start_ticks=ticks,mode='M_FREE',candidate_mode='M_FREE',actual_ACK=True,
            candidate_compiler_verified=True,other_channels_semantically_equal=True,frame_and_units_equal=True,
            actual_supported=np.ones(10,bool),jaw_inverse_valid=True)
    assert screen(x,x,**kw)['compatible']
    b=x.copy();b[5,0,3]=.000101;assert not screen(x,b,**kw)['compatible']
    angle=np.deg2rad(.101);b=x.copy();b[3,:3,:3]=[[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]]
    assert not screen(x,b,**kw)['compatible']
    for k,v in [('actual_ACK',False),('other_channels_semantically_equal',False),('jaw_inverse_valid',False),('candidate_start_ticks',ticks+25)]:
        wrong=dict(kw);wrong[k]=v;assert not screen(x,x,**wrong)['compatible']
    assert not policy_support([],[])['policy_support_ready']
    return dict(SE3_exact_match_pass=True,position_101micron_reject=True,rotation_101millidegree_reject=True,
                timing_ACK_other_channel_inverse_mismatches_reject=True,empty_policy_support_blocks=True,
                no_real_Control_predictions_or_compatible_training_labels_claimed=True)
