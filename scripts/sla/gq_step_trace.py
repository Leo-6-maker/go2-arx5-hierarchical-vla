"""Read fixed-layout read-only pre/post observations, never run physics."""
import struct
from pathlib import Path
import numpy as np

FORMAT=struct.Struct('<8sIIQdQQQQQ99d')
assert FORMAT.size==864


def events(path):
    with Path(path).open('rb')as f:
        while data:=f.read(FORMAT.size):
            if len(data)!=FORMAT.size:raise ValueError('PARTIAL_GQ_STEP_EVENT')
            r=FORMAT.unpack(data)
            if r[0]!=b'GQSTEP01'or r[2]!=1 or r[1]not in(0,1):raise ValueError('GQ_STEP_ABI')
            a=np.asarray(r[10:],dtype=np.float64)
            yield dict(kind=r[1],call=r[3],time=r[4],monotonic_ns=r[5],tid=r[6],actual_steps=r[7],
                handler=r[8],signal_flags=r[9],q=a[:41],v=a[41:79],ctrl=a[79:])


def pairs(path):
    iterator=iter(events(path));last=0
    for before in iterator:
        after=next(iterator,None)
        if after is None:raise ValueError('MISSING_GQ_POST_EVENT')
        if before['kind']!=0 or after['kind']!=1 or before['call']!=after['call']or before['call']!=last+1:
            raise ValueError('GQ_CALL_PAIR_ORDER')
        if after['tid']!=before['tid']or after['monotonic_ns']<before['monotonic_ns']:raise ValueError('GQ_THREAD_CLOCK')
        last=before['call'];yield before,after
