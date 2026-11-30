"""Publish a deadline only from an actually installed reference ACK in an isolated contract."""
import math,os,struct
from pathlib import Path

PACKET=struct.Struct('<8sQQdd')


def publish(active_reference, *, generation, native_time_s, token, packet_path, armed_path):
    source=float(active_reference['source_mpc_s']);now=float(native_time_s)
    if not all(map(math.isfinite,[source,now])) or abs(source-now)>1e-8:
        raise ValueError('DEADLINE_PUBLICATION_REQUIRES_CURRENT_REFERENCE_SOURCE_CLOCK')
    installed=[e for e in active_reference['receiver_events']if e.get('kind')=='installed']
    wire=active_reference['wire_sha256']
    if not installed or not all(e.get('ref_id')==wire and abs(float(e['bound_start'])-source)<1e-8 for e in installed):
        raise ValueError('REAL_INSTALLED_REFERENCE_ACK_AND_BOUND_SOURCE_REQUIRED')
    if not isinstance(generation,int)or generation<1 or not isinstance(token,int)or not 0<=token<2**64:
        raise ValueError('DECLARED_REFERENCE_GENERATION_AND_RUN_TOKEN_REQUIRED')
    path=Path(packet_path);armed=Path(armed_path)
    if path.exists():
        old=PACKET.unpack(path.read_bytes())
        if old[0]!=b'GQEEF001'or old[1]!=token or old[2]>=generation or old[3]>source:
            raise ValueError('DEADLINE_REFERENCE_REORDERED_OR_WRONG_RUN')
    until=source+.4
    content=PACKET.pack(b'GQEEF001',token,generation,source,until)
    pending=path.with_suffix('.pending')
    with pending.open('xb')as f:f.write(content);f.flush();os.fsync(f.fileno())
    os.replace(pending,path)
    if not armed.exists():
        with armed.open('xb')as f:f.write(b'EEF_REFERENCE_DEADLINE_GUARD_ARMED\n');f.flush();os.fsync(f.fileno())
    return dict(generation=generation,source_native_s=source,expiry_native_s=until,wire_sha256=wire,
        source='REAL_REFERENCE_INSTALLED_ACK_NOT_WALL_CLOCK_OR_GRIPPER_REFRESH',packet_bytes=len(content))
