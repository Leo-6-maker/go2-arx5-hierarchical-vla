"""Qualify actual in-process read-API capture around the existing guard chain; CPU only."""
import argparse
import json
import os
import struct
import subprocess
from pathlib import Path
from v91_runtime_audit import sha, write
from gq_stop_latch_prepare import setup_case


CAPTURE = r'''
#pragma pack(push,1)
struct GQRefEvent {char magic[8];uint32_t kind,version;uint64_t call;double time;
 uint64_t tid;double values[4];uint64_t counters[2];uint32_t flags,ok;};
#pragma pack(pop)
static_assert(sizeof(GQRefEvent)==96);
static void capture_reference(const mjData*d,uint32_t kind,uint64_t call){
 using Read=int(*)(double*,uint64_t*,uint32_t*);
 static auto reader=reinterpret_cast<Read>(dlsym(RTLD_NEXT,"GQReadReferenceStateV1"));
 if(!reader)std::abort();
 static int fd=-1;
 if(fd<0){const char*p=std::getenv("GQ_REFERENCE_TRACE");if(!p)std::abort();
  fd=::open(p,O_WRONLY|O_CREAT|O_EXCL,0600);if(fd<0)std::abort();}
 GQRefEvent e{};std::memcpy(e.magic,"GQREF01",8);e.kind=kind;e.version=1;e.call=call;
 e.time=d->time;e.tid=syscall(SYS_gettid);e.ok=reader(e.values,e.counters,&e.flags);
 if(e.ok!=1||::write(fd,&e,sizeof(e))!=sizeof(e))std::abort();
}
'''


def run(root, source):
    out = root / 'GQ/F6_READ_API_OBSERVER_CPU_01'
    assert not out.exists(); out.mkdir(mode=0o700)
    text = source.read_text()
    marker = 'static void record('
    call = ' if(::write(file,&e,sizeof(e))!=sizeof(e))std::abort();'
    assert text.count(marker) == text.count(call) == 1
    revised = text.replace(marker, CAPTURE + '\n' + marker).replace(call,
        ' capture_reference(d,kind,call);\n' + call)
    cpp = out / 'gq_reference_observer.cpp'; cpp.write_text(revised)
    proof = json.loads((root / 'GQ/G40_BUILD_BINDING_01/ACTUAL.json').read_bytes())
    includes = [x for x in proof['command'] if x.startswith('-I')]
    library = out / 'gq_reference_observer.so'
    subprocess.run(['g++', '-std=c++17', '-O2', '-shared', '-fPIC', *includes,
        str(cpp), '-ldl', '-o', str(library)], capture_output=True, check=True, timeout=120)
    chain = root / 'GQ/GUARD_CHAIN_CPU_01'
    original = json.loads((chain / 'ACTUAL.json').read_bytes())
    old = json.loads((root / 'GQ/STOP_LATCH_CHAIN_CPU_02/ACTUAL.json').read_bytes())['results']['G40_STOP_LATCH']
    api = root / 'GQ/REFERENCE_TELEMETRY_CPU_01/G40_STOP_LATCH/task_actuation.so'
    api_proof = json.loads((root / 'GQ/REFERENCE_TELEMETRY_CPU_01/ACTUAL.json').read_bytes())
    assert sha(api) == api_proof['variants']['G40_STOP_LATCH']['proposal_library_SHA256']
    libs = [Path(x) for x in original['original_library_SHA256']]
    for path in libs: assert sha(path) == original['original_library_SHA256'][str(path)]
    preload = [library, *libs]; preload[3] = api; preload.append(chain / 'bottom_stub.so')
    case = Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases/V92-DEV-F1-0-TEACHER')
    spec = json.loads((case / 'EXECUTION_SPEC.json').read_bytes())
    record = struct.Struct('<8sIIQdQ4d2QII'); assert record.size == 96
    results = {}
    for name in ('open', 'close', 'invalid_high', 'reordered'):
        folder = out / name; env = setup_case(folder)
        (folder / 'contact_armed').touch()
        (folder / 'mobile_armed').write_bytes((case / 'native-01/MOBILE_SAFETY_ARMED').read_bytes())
        env.update(LD_PRELOAD=':'.join(map(str, preload)), MOBILE_SAFETY_BINDING=spec['mobile_safety_binding'],
            MOBILE_SAFETY_ARMED=str(folder / 'mobile_armed'), MOBILE_SAFETY_STOP=str(folder / 'mobile_stop'),
            MOBILE_SAFETY_TRACE=str(folder / 'mobile_trace'), MFREE_V6_SELECTED_COLOR='red',
            PI0288_PHYSICS_TRACE=str(folder / 'observer.jsonl'), PI0288_PHYSICS_CAP='500',
            PI0288_CONTACT_SAFETY_MARKER=str(folder / 'contact_armed'), WM02_INIT_TRACE=str(folder / 'init.trace'),
            GQ_LOADED_MAPS=str(folder / 'maps.private.txt'), GQ_STEP_TRACE=str(folder / 'steps.private.bin'),
            GQ_SIGNAL_IDENTITY=str(folder / 'signal.private.tsv'), GQ_REFERENCE_TRACE=str(folder / 'reference.private.bin'))
        p = subprocess.run([str(chain / 'guard_chain_harness'), spec['model_path'],
            str(chain / 'STATE.private.txt'), name], env=env, capture_output=True, text=True, timeout=15)
        assert p.returncode == 0, p.stderr
        actual = json.loads(p.stdout); assert actual['calls'] == old[name]['calls']
        raw = (folder / 'reference.private.bin').read_bytes()
        assert len(raw) == 8 * record.size
        values = list(record.iter_unpack(raw))
        assert all(x[0] == b'GQREF01\0' and x[-1] == 1 for x in values)
        assert len({x[5] for x in values}) == 1
        for i, x in enumerate(values): assert x[1] == i % 2 and x[3] == i // 2 + 1
        if name in ('invalid_high', 'reordered'):
            assert any(x[-2] & 4 for x in values), 'Fault latch not captured in same driver'
        results[name] = dict(pairs=4, actual_control_call_results_equal_old_R2=True,
            single_thread_direct_driver_API_captured=True,
            latched_fault_seen=any(bool(x[-2] & 4) for x in values),
            trace_SHA256=sha(folder / 'reference.private.bin'), physics_integrations=0)
    result = dict(status='IN_PROCESS_READ_API_OBSERVER4_CPU_GUARD_CHAIN_CASES_PASS_NOT_NATIVE',
        observer_source_SHA256=sha(cpp), observer_library_SHA256=sha(library),
        qualified_API_driver_SHA256=sha(api), original_step_observer_source_SHA256=sha(source),
        worker_source_SHA256=sha(Path(__file__)), record_bytes=96, results=results,
        normal_control_and_fault_results_unchanged=True, actual_native_capture_not_yet_qualified=True,
        physics_ticks=0, native_starts=0, model_calls=0, optimizer_updates=0,
        new_ELFs_not_deployed=True, old_native_STOP_proof_not_automatically_transferred=True)
    write(out / 'ACTUAL.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('source', type=Path)
    run(**vars(p.parse_args()))
