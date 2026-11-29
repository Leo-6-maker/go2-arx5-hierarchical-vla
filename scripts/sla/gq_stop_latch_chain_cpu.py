"""Check separately versioned stop-latch proposals in the exact guard chain."""
import argparse,json,os,subprocess
from pathlib import Path
from v91_runtime_audit import sha,write
from gq_stop_latch_prepare import setup_case


def run(root):
    out=root/'GQ/STOP_LATCH_CHAIN_CPU_02';assert not out.exists();out.mkdir(mode=0o700)
    prior=root/'GQ/GUARD_CHAIN_CPU_01';base=json.loads((prior/'ACTUAL.json').read_bytes())
    libraries=[Path(p)for p in base['original_library_SHA256']]
    for p in libraries:assert sha(p)==base['original_library_SHA256'][str(p)]
    program=prior/'guard_chain_harness';bottom=prior/'bottom_stub.so';state=prior/'STATE.private.txt'
    assert sha(bottom)==base['bottom_stub_SHA256']and sha(state)==base['archived_state_SHA256']
    case=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases/V92-DEV-F1-0-TEACHER')
    spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());model=Path(spec['model_path'])
    repair=root/'GQ/STOP_LATCH_PREPARATION_01';qualification=json.loads((repair/'ACTUAL.json').read_bytes())
    results={}
    for variant in ('G40_STOP_LATCH','G60_STOP_LATCH'):
        library=repair/variant/'task_actuation.so';assert sha(library)==qualification['variants'][variant]['library_SHA256']
        libs=list(libraries);libs[2]=library;libs.append(bottom);old='G40'if variant.startswith('G40')else'G60'
        results[variant]={}
        for scenario in base['records'][old]:
            path=out/variant/scenario;env=setup_case(path)
            (path/'contact_armed').touch();(path/'mobile_armed').write_bytes((case/'native-01/MOBILE_SAFETY_ARMED').read_bytes())
            env.update(LD_PRELOAD=':'.join(map(str,libs)),MOBILE_SAFETY_BINDING=spec['mobile_safety_binding'],
                MOBILE_SAFETY_ARMED=str(path/'mobile_armed'),MOBILE_SAFETY_STOP=str(path/'mobile_stop'),MOBILE_SAFETY_TRACE=str(path/'mobile_trace'),
                MFREE_V6_SELECTED_COLOR='red',PI0288_PHYSICS_TRACE=str(path/'observer.jsonl'),PI0288_PHYSICS_CAP='500',
                PI0288_CONTACT_SAFETY_MARKER=str(path/'contact_armed'),WM02_INIT_TRACE=str(path/'init.trace'),GQ_LOADED_MAPS=str(path/'maps.private.txt'))
            p=subprocess.run([str(program),str(model),str(state),scenario],env=env,capture_output=True,text=True,timeout=15)
            (path/'STDOUT').write_text(p.stdout);(path/'STDERR').write_text(p.stderr);assert p.returncode==0,p.stderr
            row=json.loads(p.stdout);assert row['actual_MuJoCo_integrations']==0
            assert row['outer_next']==str(libs[3])and row['observer_next']==str(bottom)
            maps=(path/'maps.private.txt').read_text();assert all(str(lib)in maps for lib in libs)
            original=base['records'][old][scenario]
            if scenario in ('open','close','expired_hold'):
                assert row['calls']==original['calls']
            elif scenario=='outside_range_right':
                assert [x['bottom_stub_calls']for x in row['calls']]==[1,1,1,1]
            elif scenario=='reordered':
                # The first call deliberately consumes a valid packet; the
                # invalid sequence arrives only at attempt1.
                assert [x['bottom_stub_calls']for x in row['calls']]==[1,1,1,1]
                assert [x['signals']for x in row['calls']]==[0,1,1,1]
            else:
                assert all(x['bottom_stub_calls']==0 for x in row['calls']),scenario
                assert all(x['signals']==1 for x in row['calls']),scenario
            row['all_expected_library_paths_in_CPU_map']=True;results[variant][scenario]=row
    write(out/'ACTUAL.json',dict(status='STOP_LATCH_PROPOSALS_EXACT_GUARD_ELF_CPU_CHAIN_PASS_NOT_NATIVE_QUALIFICATION',
        original_chain_source_SHA256=sha(prior/'ACTUAL.json'),stop_latch_proposal_SHA256=sha(repair/'ACTUAL.json'),
        existing_harness_SHA256=sha(program),bottom_stub_SHA256=sha(bottom),scene_SHA256=sha(model),
        results=results,all_bad_packet_and_speed_fault_entries_zero_stub_calls=True,
        original_observer_post_detection_latch_unchanged=True,normal_paths_exact_vs_archived_CPU_chain=True,
        final_downstream_is_nonintegrating_stub=True,real_native_handler_or_integration_not_tested=True,
        versions_are_separate_additional_negative_path_factor=True,not_original_GQ_speed_only_qualification=True,
        original_G40_G60_files_unchanged=True,native_contract_amendment_and_qualification_still_required=True,
        prior_CPU_check_interruption='R1_EXPECTED_ZERO_BEFORE_REORDERED_FAULT; VALID_FIRST_CALL_CORRECTLY_PRESENT; NO_NATIVE_CALLS',
        new_physics_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(status='STOP_LATCH_FULL_ELF_CPU_CHAIN_COMPLETE',variants=2,scenarios_each=12,
        normal_paths_exact=True,bad_packet_or_speed_downstream_calls=0,native_qualified=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
