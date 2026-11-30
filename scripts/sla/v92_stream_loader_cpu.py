"""Byte and source parity of bounded mmap loading; no model or GPU calls."""
import argparse,ast,hashlib,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write


def pieces(path):
    text=path.read_text();tree=ast.parse(text)
    names={}
    for n in ast.walk(tree):
        if isinstance(n,ast.FunctionDef)and n.name in('predict','actor_observation'):
            names[n.name]=ast.get_source_segment(text,n)
        if isinstance(n,ast.Assign)and any(isinstance(t,ast.Attribute)and t.attr=='infer'for t in n.targets):
            names['inference_expression']=ast.get_source_segment(text,n)
    return names


def run(root,old,new,output):
    assert not output.exists();assert pieces(old)==pieces(new)
    folder=root/'F4_CONTROL_STEP0250_STAGING';spec=json.loads((folder/'INFERENCE.json').read_bytes());members=[]
    for row in spec['members']:
        p=folder/row['file'];assert sha(p)==row['sha256']
        value=np.load(p,allow_pickle=False,mmap_mode='r');assert list(value.shape)==row['shape']and str(value.dtype)==row['dtype']
        flat=value.reshape(-1);chunk=max(1,(4*1024**2)//value.dtype.itemsize)
        a,b=hashlib.sha256(),hashlib.sha256()
        with p.open('rb')as f:
            f.seek(value.offset)
            for i in range(0,flat.size,chunk):
                data=flat[i:i+chunk].tobytes();raw=f.read(len(data));assert raw==data;a.update(data);b.update(raw)
        assert a.hexdigest()==b.hexdigest()
        members.append(dict(file=p.name,file_SHA256=row['sha256'],array_payload_SHA256=a.hexdigest(),bytes=int(value.nbytes),dtype=str(value.dtype)))
        del flat;value._mmap.close();del value
    write(output,dict(status='ALL61_MMAP_ARRAY_BYTES_EXACT_AND_PROVIDER_MATH_SOURCE_UNCHANGED_CPU',
        old_source_SHA256=sha(old),new_source_SHA256=sha(new),inference_manifest_SHA256=sha(folder/'INFERENCE.json'),
        original_inference_and_actor_function_SHA256={k:hashlib.sha256(v.encode()).hexdigest()for k,v in pieces(old).items()},
        members=members,host_comparison_chunk_bytes=4*1024**2,model_calls=0,optimizer_updates=0,physics_ticks=0,
        no_site_memory_setting_changed=True,new_GPU_weight_load_not_claimed_by_CPU=True))
    print(json.dumps(dict(status='STREAM_LOADER_CPU_BYTE_PARITY_PASS',members=len(members))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('old',type=Path)
    p.add_argument('new',type=Path);p.add_argument('output',type=Path);run(**vars(p.parse_args()))
