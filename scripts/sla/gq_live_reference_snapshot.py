"""Read the latest completed same-thread API snapshot at a paused native boundary."""
import math
import struct
from pathlib import Path

RECORD=struct.Struct('<8sIIQdQ4d2QII')


def decode(raw, *, actual_step, actual_time_s, previous_consumed_sequence):
    if len(raw)!=RECORD.size:
        raise ValueError('INCOMPLETE_API_SNAPSHOT')
    r=RECORD.unpack(raw)
    if r[0]!=b'GQREF01\0' or r[1:3]!=(1,1) or r[13]!=1:
        raise ValueError('COMPLETED_V1_DIRECT_REFERENCE_API_REQUIRED')
    if r[12]!=3:
        raise ValueError('REFERENCE_API_NOT_INITIALIZED_OR_FAULT_LATCHED')
    if r[3]!=actual_step or r[11]!=actual_step or abs(r[4]-actual_time_s)>1e-8:
        raise ValueError('API_SNAPSHOT_NOT_CURRENT_CONFIRMED_PAUSED_INTEGRATION_BOUNDARY')
    if r[10]!=previous_consumed_sequence or r[5]<=0:
        raise ValueError('API_SNAPSHOT_CONSUMED_SEQUENCE_OR_THREAD_MISMATCH')
    if not all(math.isfinite(x)for x in r[6:10]) or not r[9]>actual_time_s:
        raise ValueError('API_SNAPSHOT_NONFINITE_OR_COMMAND_ALREADY_EXPIRED')
    if not all(.002<=x<=.044-.002 for x in r[6:8]):
        raise ValueError('API_INTERNAL_REFERENCE_OUTSIDE_ORIGINAL_WORKING_STROKE')
    return dict(internal_left_right_m=list(r[6:8]),sequence=r[10],actual_step=actual_step,
        native_time_s=r[4],source_thread_id=r[5],command_opening_fraction=r[8],command_expiry_s=r[9],
        provenance='ACTUAL_SAME_THREAD_DRIVER_READ_API_POST_STEP_NOT_MEASURED_FINGER_POSITION')


def latest(path, **expected):
    p=Path(path)
    with p.open('rb')as f:
        size=f.seek(0,2)
        if size<RECORD.size or size%RECORD.size:
            raise ValueError('PARTIAL_OR_EMPTY_API_TRACE_AT_PAUSED_BOUNDARY')
        f.seek(size-RECORD.size)
        raw=f.read(RECORD.size)
    return decode(raw,**expected)
