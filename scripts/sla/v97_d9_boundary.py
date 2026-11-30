"""Proposed D9 single-owner role state machine. No simulator, model or control API."""
from dataclasses import dataclass,field
import math


def complete_boundary(meta,consumed):
    step=meta['native_step'];before=meta['pause_before'];after=meta['pause_after']
    if not(consumed['full_P10']and consumed['confirmed_atoms']==10 and consumed['full_H40_compiled']):
        raise ValueError('COMPLETE_SAFE_P10_REQUIRED_NOT_PARTIAL_OR_REJECTED')
    if consumed['terminal_native_step']!=step:
        raise ValueError('EXACT_LIVE_BOUNDARY_REQUIRED_NO_OTHER_EPISODE_TIME_ALIGNMENT')
    if any(x['step']!=step or not x['clock_paused']or x['running'] for x in [before,after]):
        raise ValueError('REAL_PAUSED_OWNED_CLOCK_REQUIRED')
    atoms=consumed['confirmed_intervals'];cursor=consumed['native_start_step']
    if len(atoms)!=10:raise ValueError('TEN_CONFIRMED_INTERVALS_REQUIRED')
    for a in atoms:
        if a['native_start_step']!=cursor or a['native_end_step']!=cursor+25:
            raise ValueError('NO_GAPS_OR_FAKE_ACK')
        if not a['accepted_boundary']['exact_receiver_knot']:
            raise ValueError('REAL_CONSUMER_KNOT_REQUIRED')
        cursor+=25
    emitted=atoms[-1]['emitted_gripper_width_m'];previous=meta['previous_reference']['width_m']
    if not math.isfinite(emitted)or not math.isfinite(previous):
        raise ValueError('FINITE_ACTUAL_PREVIOUS_COMMAND_REQUIRED')
    if cursor!=step or abs(emitted-previous)>1e-10:
        raise ValueError('ACTUAL_PREVIOUS_COMMAND_JOIN_REQUIRED')
    return dict(native_step=step,structural_boundary_pass=True,not_a_live_lease_or_scope_grant=True)


@dataclass
class ProposedD9:
    """Far-field alternating correction; sticky Teacher-only near contact/closing."""
    student_max:int=40
    selected_Teacher_max:int=24
    teacher_oracle_takeover_distance_m:float=.040
    last_consumer:str='RESET'
    student_complete:int=0
    teacher_complete:int=0
    sticky_teacher:bool=False
    terminal:bool=False
    used_supervision_steps:set=field(default_factory=set)

    def next_role(self,*,oracle_distance_m,teacher_closing,measured_grasp,all_original_gates_pass,known_safe_boundary):
        if self.terminal:raise PermissionError('TERMINAL_WORLD_NEVER_RESUMED')
        if not known_safe_boundary:raise ValueError('UNKNOWN_BOUNDARY_NO_EFFECT')
        if (oracle_distance_m is None or oracle_distance_m<=self.teacher_oracle_takeover_distance_m
                or teacher_closing or measured_grasp or self.student_complete>=self.student_max):
            self.sticky_teacher=True
        if not all_original_gates_pass:self.sticky_teacher=True
        return 'TEACHER' if self.sticky_teacher or self.last_consumer=='STUDENT' else 'STUDENT'

    def record(self,role,*,native_step,confirmed_atoms,hard_stop=False,unknown=False):
        if self.terminal:raise PermissionError('NO_EVENT_AFTER_TERMINAL')
        if hard_stop or unknown:
            self.terminal=True;return dict(label_eligible=False,remaining_cards_pause=True)
        if role not in ['STUDENT','TEACHER']or confirmed_atoms!=10:
            raise ValueError('ONLY_COMPLETE_REAL_P10_MAY_JOIN_DATA')
        origin=self.last_consumer
        if role=='STUDENT':self.student_complete+=1
        else:
            self.teacher_complete+=1
            if native_step in self.used_supervision_steps:raise ValueError('DUPLICATE_STATE_NOT_A_NEW_CORRECTION')
            self.used_supervision_steps.add(native_step)
        self.last_consumer=role
        return dict(label_eligible=role=='TEACHER',genuine_student_visited_correction=role=='TEACHER'and origin=='STUDENT',
                    state_origin=origin,teacher_continuation=role=='TEACHER'and origin!='STUDENT',
                    autonomous_success=False,critic_natural_episode=False)


def require_new_effect_authority(allocation,*,new_world,lease_active,old_world_stopped):
    if not allocation.get('V97_actual_scientific_grant')or not new_world or not lease_active or old_world_stopped:
        raise PermissionError('NEW_D9_SCOPE_AND_NEW_LIVE_WORLD_REQUIRED_NO_OLD_WORLD_RESTORE')


def fixtures():
    p=ProposedD9();s=p.next_role(oracle_distance_m=.10,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)
    assert s=='STUDENT';assert not p.record(s,native_step=5703,confirmed_atoms=10)['label_eligible']
    t=p.next_role(oracle_distance_m=.09,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)
    assert t=='TEACHER';assert p.record(t,native_step=5953,confirmed_atoms=10)['genuine_student_visited_correction']
    assert p.next_role(oracle_distance_m=.03,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)=='TEACHER'
    assert p.next_role(oracle_distance_m=.10,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)=='TEACHER'
    assert p.record('TEACHER',native_step=6203,confirmed_atoms=10)['teacher_continuation']
    p.record('TEACHER',native_step=6453,confirmed_atoms=0,hard_stop=True)
    try:p.next_role(oracle_distance_m=.10,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)
    except PermissionError:pass
    else:raise AssertionError('STOP_WORLD_RESTARTED')
    for arguments in [dict(allocation={},new_world=True,lease_active=True,old_world_stopped=False),
        dict(allocation={'V97_actual_scientific_grant':True},new_world=False,lease_active=True,old_world_stopped=True)]:
        try:require_new_effect_authority(**arguments)
        except PermissionError:pass
        else:raise AssertionError('OLD_SCOPE_OR_TELEPORT_ADMITTED')
    return dict(STUDENT_THEN_TEACHER_same_state_label=True,Teacher_continuation_separate=True,
                sticky_teacher_near_object=True,STOP_terminal=True,unapproved_scope_and_old_World_rejected=True,
                synthetic_only_not_native_qualification=True,control_writes=0,physics_ticks=0,model_calls=0)
