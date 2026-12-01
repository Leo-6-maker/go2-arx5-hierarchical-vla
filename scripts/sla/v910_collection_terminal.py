"""One-shot observation-only termination at the original sticky boundary."""
import copy
import hashlib
from pathlib import Path
from v97_d9_boundary import complete_boundary

CLOSING=('CLOSE','LIFT','HOLD','CARRY','LOWER','OPEN','WITHDRAW')


def closing_preview(teacher,sample):
    """Original goal/phase update on a copy; no decide/H40/filter or control call."""
    probe=copy.deepcopy(teacher)
    probe.goal(sample)
    return probe.close_start is not None or probe.stage in CLOSING


class CollectionTerminal:
    def __init__(self):self.pending=False;self.done=False;self.record=None

    def after_teacher(self,sticky):
        if self.done:raise PermissionError('COLLECTION_ALREADY_TERMINAL')
        self.pending=bool(sticky)

    def finish(self,meta,consumed,previous_role,*,guard_passed,model_requests,task_atoms,reason):
        if self.done:raise PermissionError('NO_DUPLICATE_COLLECTION_TERMINAL')
        if not guard_passed:raise PermissionError('STOP_OR_UNKNOWN_PRECEDES_COLLECTION_TERMINAL')
        for ack in [meta['pause_before'],meta['pause_after']]:
            if ack['step']!=meta['native_step']or ack['running']or not ack['clock_paused']:
                raise ValueError('EXACT_PAUSED_TERMINAL_CAPTURE_REQUIRED')
        p=Path(meta['input']['path'])
        if hashlib.sha256(p.read_bytes()).hexdigest()!=meta['input']['sha256']:
            raise ValueError('REAL_TERMINAL_RGB_INPUT_HASH_REQUIRED')
        if previous_role=='RESET':
            if consumed is not None:raise ValueError('RESET_CANNOT_CLAIM_CONSUMED_PREFIX')
            joined=None;completed=False
        else:
            if previous_role!='TEACHER':raise ValueError('FINAL_REQUIRED_TEACHER_P10_NOT_COMPLETED')
            joined=complete_boundary(meta,consumed);completed=True
        self.done=True
        self.record=dict(schema='V910_ACTUAL_COLLECTION_TERMINAL_OBSERVATION',reason=reason,
            collection_completed=completed,previous_real_consumer=previous_role,
            observation_native_step=meta['native_step'],input=meta['input'],boundary=joined,
            model_requests_before_after=[model_requests,model_requests],task_atoms_before_after=[task_atoms,task_atoms],
            capture_pause_before=meta['pause_before'],capture_pause_after=meta['pause_after'],
            observation_only_no_action_or_integration=True,data_admission_pass=None,
            native_safe_and_array_admission_still_required=True,autonomous_success=False)
        return self.record
