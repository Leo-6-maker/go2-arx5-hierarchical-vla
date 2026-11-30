"""Save already-computed frozen-policy intermediates at a future cold boundary."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def save(directory,request,*,prefix,x,normalized,raw,physical,logits,previous,noise_id,identity):
    directory=Path(directory);directory.mkdir(mode=0o700,exist_ok=True)
    assert type(request)is int and request>0
    arrays=dict(prefix=np.asarray(prefix),x=np.asarray(x),normalized=np.asarray(normalized),raw_Control_H40=np.asarray(raw),
                physical_F7B_H40=np.asarray(physical),logits=np.asarray(logits),previous_actual_width_m=np.asarray(previous,np.float64),
                actual_native_noise_id=np.asarray(noise_id,np.int64))
    assert arrays['prefix'].shape==(1,2048)and arrays['x'].shape==(1,2336)and arrays['normalized'].shape==(1,40,32)
    assert arrays['raw_Control_H40'].shape==arrays['physical_F7B_H40'].shape==(40,10)and arrays['logits'].shape==(1,40)
    assert all(np.isfinite(v).all()for v in arrays.values())
    assert np.array_equal(arrays['raw_Control_H40'][:,:9],arrays['physical_F7B_H40'][:,:9])
    before={k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in arrays.items()}
    p=directory/f'{request:04d}.npz'
    with p.open('xb')as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    assert before=={k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in arrays.items()}
    receipt=dict(request=request,actual_native_noise_id=int(noise_id),model_component_identity=identity,
                 file_SHA256=hashlib.sha256(p.read_bytes()).hexdigest(),array_SHA256=before,
                 arrays_unchanged_by_archive=True,additional_model_calls=0,optimizer_updates=0,
                 archive_is_not_install_or_consumption_ACK=True)
    with(directory/f'{request:04d}.json').open('x')as f:
        f.write(json.dumps(receipt,indent=2)+'\n');f.flush();os.fsync(f.fileno())
    return receipt
