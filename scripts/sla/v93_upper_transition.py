"""Upper-task transition contract. Backend owns existing safety, ACK and once-only effects."""
import math


def transition(pre,post,atoms,*,outcome,episode,lease,base_identity=None,noise=None):
    if outcome not in ['COMPLETE','PARTIAL','STOP','REJECTED','UNKNOWN']:
        raise ValueError('UPPER_STEP_OUTCOME_REQUIRED')
    if outcome in ['REJECTED','UNKNOWN']:
        if atoms or post is not None:raise ValueError('REJECTED_OR_UNKNOWN_CANNOT_FABRICATE_NEXT_PHYSICAL_STATE')
        return dict(status='NO_PHYSICAL_TRANSITION',outcome=outcome,pre=pre,post=None,atoms=[],actual_ticks=None if outcome=='UNKNOWN'else 0,
            actual_dt_s=None if outcome=='UNKNOWN'else 0.,replay_eligible=False,reward_scalar=None,terminated=False,
            truncated=outcome=='UNKNOWN',episode=episode,lease=lease)
    if not atoms or post is None:raise ValueError('REAL_CONSUMED_COMMAND_AND_POST_OBSERVATION_REQUIRED')
    start=int(pre['native_step']);end=start;sequence=None;accepted=[]
    for atom in atoms:
        if atom['native_start_step']!=end or atom['native_end_step']<=end:
            raise ValueError('NONCONTIGUOUS_PHYSICAL_COMMAND_INTERVAL')
        ticks=atom['native_end_step']-end
        if ticks>25 or not atom.get('actual_installed_ACK'):
            raise ValueError('ACTUAL25TICK_ATOM_AND_INSTALLED_ACK_REQUIRED')
        seq=atom['gripper_command']['sequence']
        if sequence is not None and seq!=sequence+1:raise ValueError('REAL_CONSUMED_SEQUENCE_GAP')
        sequence=seq;end=atom['native_end_step'];accepted.append(atom)
    actual=end-start
    if actual>250 or post['native_step']!=end:raise ValueError('P10_CAP_OR_CAUSAL_NEXT_OBSERVATION_MISMATCH')
    if outcome=='COMPLETE'and(actual!=250 or len(atoms)!=10):raise ValueError('COMPLETE_REQUIRES10_REAL_ATOMS_250TICKS')
    return dict(status='PHYSICAL_TRANSITION',outcome=outcome,pre=pre,post=post,atoms=accepted,
        actual_ticks=actual,actual_dt_s=actual*.002,nominal_decision_dt_s=.5,terminated=outcome=='STOP',
        truncated=outcome=='PARTIAL',episode=episode,lease=lease,base_policy_identity=base_identity,
        real_policy_noise=noise,reward_scalar=None,raw_base_H40=None,residual_action=None,decoded_H40=None,
        physical_teacher_replay_eligible=True,residual_SAC_RLPD_replay_eligible=False,
        residual_inversion='REQUIRES_SAME_OBSERVATION_BASE_HEAD_DECODER_AND_FEASIBLE1D_RESIDUAL_NOT_FABRICATED',
        Teacher_not_autonomous_success=True)


class UpperInteraction:
    """No default live backend: preparation cannot launch a physical environment."""
    def __init__(self,backend):self.backend=backend;self.closed=True;self.pre=None
    def reset(self,*,episode,lease):
        value=self.backend.reset(episode=episode,lease=lease)
        if value.get('accepted_reset')is not True:raise ValueError('REAL_RESET_AND_OWNED_LEASE_REQUIRED')
        self.pre=value['observation'];self.episode=episode;self.lease=lease;self.closed=False
        return self.pre,value
    def step(self,upper_action):
        if self.closed:raise PermissionError('EPISODE_TERMINAL_NO_FURTHER_BACKEND_EFFECTS')
        reply=self.backend.consume(upper_action,max_actual_ticks=250,max_atoms=10,full_H40_required=True)
        value=transition(self.pre,reply.get('post'),reply.get('atoms',[]),outcome=reply['outcome'],
            episode=self.episode,lease=self.lease,base_identity=reply.get('base_policy_identity'),noise=reply.get('noise'))
        if value['status']=='PHYSICAL_TRANSITION':self.pre=value['post']
        if reply['outcome']in ['STOP','UNKNOWN']:self.closed=True
        return value
