"""Bind the deadline proposal into the exact qualified native guard chain; CPU stub only."""
import argparse,hashlib,json,os,struct,subprocess
from pathlib import Path
import numpy as np


def run(root,source):
    from gq_stop_latch_prepare import setup_case
    from gq_step_trace import pairs
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out=root/'GQ/EEF_DEADLINE_FULL_CHAIN_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    case=root/'GQ_GOVERNOR_NATIVE_01/cases/GQ-G40-GOVERNOR-API-01'
    spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());chain=root/'GQ/GUARD_CHAIN_CPU_01'
    driver=Path(spec['outer_library']);original=[Path(spec[k])for k in ['gq_step_observer','trace_library','mobile_safety_library','outer_library','observer_library']]
    for p in original:assert sha(p)==spec['frozen_files'][str(p)]
    proposal=root/'GQ/EEF_DEADLINE_GUARD_CPU_01';guard=proposal/'eef_deadline_guard.so'
    proof=json.loads((proposal/'ACTUAL.json').read_bytes());assert sha(guard)==proof['guard_library_SHA256']
    build=json.loads((root/'GQ/G40_BUILD_BINDING_01/ACTUAL.json').read_bytes())
    includes=[x for x in build['command']if x.startswith('-I')];mj=next(x for x in build['command']if x.endswith('/libmujoco.so'))
    rpath=[x for x in build['command']if x.startswith('-Wl,-rpath,')]
    text=(source/'gq_chain_cpu_harness.cpp').read_text();assert text.count('k<4')==1
    program_cpp=out/'deadline_guard_chain.cpp';program_cpp.write_text(text.replace('k<4','k<204'))
    program=out/'deadline_guard_chain';command=['g++','-std=c++17','-O2',*includes,str(program_cpp),mj,*rpath,'-ldl','-o',str(program)]
    compiled=subprocess.run(command,capture_output=True,text=True,timeout=120);assert compiled.returncode==0,compiled.stderr
    state=(chain/'STATE.private.txt').read_text().split();initial_time=float(state[3]);outputs={}
    for variant in ['QUALIFIED_N1_BASELINE','GUARD_NORMAL','GUARD_NATURAL_EXPIRY']:
        p=out/variant;env=setup_case(p)
        (p/'contact_armed').touch();(p/'mobile_armed').write_bytes((case/'native-01/MOBILE_SAFETY_ARMED').read_bytes())
        preload=list(original)
        if variant!='QUALIFIED_N1_BASELINE':preload.insert(1,guard)
        preload.append(chain/'bottom_stub.so')
        env.update(LD_PRELOAD=':'.join(map(str,preload)),MOBILE_SAFETY_BINDING=spec['mobile_safety_binding'],
            MOBILE_SAFETY_ARMED=str(p/'mobile_armed'),MOBILE_SAFETY_STOP=str(p/'mobile_stop'),MOBILE_SAFETY_TRACE=str(p/'mobile_trace'),
            MFREE_V6_SELECTED_COLOR='red',PI0288_PHYSICS_TRACE=str(p/'observer.jsonl'),PI0288_PHYSICS_CAP='500',
            PI0288_CONTACT_SAFETY_MARKER=str(p/'contact_armed'),WM02_INIT_TRACE=str(p/'init.trace'),GQ_LOADED_MAPS=str(p/'maps'),
            GQ_STEP_TRACE=str(p/'steps.bin'),GQ_SIGNAL_IDENTITY=str(p/'signal.tsv'),GQ_REFERENCE_TRACE=str(p/'reference.bin'))
        if variant!='QUALIFIED_N1_BASELINE':
            expiry=initial_time+.4
            packet_source=initial_time
            # A fresh reference must not have a future source. Normal case is
            # tested over the same200-tick prefix; use unarmed startup for
            # four extra tail calls instead of forging a longer TTL.
            if variant=='GUARD_NORMAL':packet_source=initial_time;expiry=initial_time+.4
            (p/'eef_packet').write_bytes(struct.pack('<8sQQdd',b'GQEEF001',123,1,packet_source,expiry))
            if variant=='GUARD_NATURAL_EXPIRY':(p/'eef_armed').touch()
            env.update(GQ_EEF_EXPIRY_ARMED=str(p/'eef_armed'),GQ_EEF_EXPIRY_PACKET=str(p/'eef_packet'),
                GQ_EEF_EXPIRY_TOKEN='123',GQ_EEF_EXPIRY_ERROR=str(p/'eef_error'))
        actual=subprocess.run([str(program),spec['model_path'],str(chain/'STATE.private.txt'),'close'],
            env=env,capture_output=True,text=True,timeout=30)
        assert actual.returncode==0,(variant,actual.stderr)
        outputs[variant]=json.loads(actual.stdout)
    baseline=list(pairs(out/'QUALIFIED_N1_BASELINE/steps.bin'))
    normal=list(pairs(out/'GUARD_NORMAL/steps.bin'));expired=list(pairs(out/'GUARD_NATURAL_EXPIRY/steps.bin'))
    assert len(baseline)==len(normal)==len(expired)==204
    for reference,comparison in [(baseline,normal),(baseline[:200],expired[:200])]:
        for (b,a),(d,c)in zip(reference,comparison,strict=True):
            assert b['time']==d['time']and a['time']==c['time']
            assert all(np.array_equal(x[k],y[k])for x,y in [(b,d),(a,c)]for k in ['q','v','ctrl'])
    for b,a in expired[200:]:
        assert b['time']==a['time']and all(np.array_equal(b[k],a[k])for k in ['q','v','ctrl'])
    assert outputs['GUARD_NATURAL_EXPIRY']['calls'][-1]['bottom_stub_calls']==200
    assert outputs['GUARD_NATURAL_EXPIRY']['calls'][-1]['signals']==1
    assert(out/'GUARD_NATURAL_EXPIRY/eef_error').read_text().splitlines()==['EEF_WHOLE_REFERENCE_EXPIRED']
    result=dict(status='DEADLINE_WRAPPER_EXACT_N1_GUARD_CHAIN_CPU_PREFIX_PARITY_AND_EXPIRY_INHIBITION_PASS_NOT_NATIVE',
        baseline_and_unarmed_wrapper_all204calls_exact=True,armed_wrapper_first200_before_expiry_exact=True,
        expiry_and_next3calls_zero_downstream_and_q_v_ctrl_time_unchanged=True,one_SIGINT_then_latch=True,
        control_chain_original_library_SHA256={str(p):sha(p)for p in original},new_guard_SHA256=sha(guard),
        declared_EEF_TTL_s=.4,real_deadline_source_publication_and_ack_binding='PENDING',typed26tick_fault_entry='PENDING',
        actual_physics_integrations=0,native_starts=0,model_calls=0,optimizer_updates=0,no_driver_WBC_default_change=True)
    (out/'ACTUAL.json').open('x').write(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('source',type=Path);a=p.parse_args();run(a.root,a.source)
