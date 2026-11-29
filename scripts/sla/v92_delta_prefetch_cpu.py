"""Real-bank old/direct vs new/prefetched CPU input parity; zero model calls."""
import argparse,ast,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write


def function_hashes(path):
    source=path.read_text();tree=ast.parse(source)
    return {n.name:hashlib.sha256(ast.get_source_segment(source,n).encode()).hexdigest()
            for n in tree.body if isinstance(n,ast.FunctionDef)}


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def run(root,old,new,output):
    import jax
    from v92_fast_worker import load_data
    from v92_perf_kernels import Prefetch
    assert jax.default_backend()=='cpu'and not output.exists()
    oldhash,newhash=function_hashes(old),function_hashes(new)
    names=('load_aux','update_function','step','sampler_parity')
    assert all(oldhash[n]==newhash[n]for n in names)
    a,b=module(old,'qualified_delta_input'),module(new,'prefetched_delta_input')
    data=load_data(root);folder=root/'F4_PHYSICAL_DELTA_CANDIDATE_CPU_01'
    aux={p.stem:np.load(p,mmap_mode='r',allow_pickle=False)for p in folder.glob('*.npy')}
    pipe=Prefetch(data,range(3),depth=2);checks=[]
    try:
        for observed,payload,rows in pipe:
            reference,reference_evidence=a.make_inputs(data,aux,observed)
            candidate,candidate_evidence=b.make_inputs(data,aux,observed,(payload,rows))
            x,xd=jax.tree.flatten(reference);y,yd=jax.tree.flatten(candidate)
            assert xd==yd and len(x)==len(y)
            assert all(np.array_equal(np.asarray(v),np.asarray(w),equal_nan=True)for v,w in zip(x,y,strict=True))
            assert reference_evidence==candidate_evidence
            checks.append(dict(step=observed,all_input_leaves_exact=True,leaf_count=len(x),
                all_evidence_hashes_exact=True,FM_rows=reference_evidence['FM_rows'],aux_rows=reference_evidence['aux_rows']))
    finally:pipe.close()
    write(output,dict(status='REAL3_BANK_BATCHES_PREFETCHED_FM64_AUX4_EQUAL_QUALIFIED_DIRECT_INPUT_CPU',
        checks=checks,old_source_SHA256=sha(old),new_source_SHA256=sha(new),
        unchanged_neural_kernel_function_SHA256={n:oldhash[n]for n in names},
        actual_prefetch_workers=2,depth=2,neural_calls=0,optimizer_updates=0,physics_ticks=0,
        model_qualification_not_replaced=True,source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(status='REAL_PREFETCH_INPUT_CPU_PASS',batches=len(checks),no_neural_or_optimizer=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('old',type=Path)
    p.add_argument('new',type=Path);p.add_argument('output',type=Path);run(**vars(p.parse_args()))
