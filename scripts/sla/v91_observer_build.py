"""Compile a passive direct-use hook beside the exact original controller.

No installed binary/library/config is changed and no binary is executed.
Physical timing/output equivalence and end-to-end trace joining remain gates.
"""
import argparse,json,os,time
from pathlib import Path
from v91_controller_build import RECOVERY,execute
from v91_runtime_audit import BASE,FROZEN,sha,write

def run(root):
    prior=root/'A0_CONTROLLER_BUILD_R2/ACTUAL.json';proof=json.loads(prior.read_bytes())
    assert proof['baseline_relink_byte_equal_frozen']and proof['source_complete_object_exact']
    source=BASE/'src/ctrl/go2_x5_ocs2/src/WbcBridgeCore.cpp';original=source.read_text();assert sha(source)==proof['source_sha256']
    out=root/'A0_PASSIVE_OBSERVER_BUILD';out.mkdir(mode=0o700);start=time.monotonic()
    header=root/'CODE/v91_selected_observer.hpp';assert header.is_file()
    enable='#ifdef V91_OBSERVER\n#include "v91_selected_observer.hpp"\n#endif\n'
    hook='        mrt_.evaluatePolicy(eval_time, observation.state, opt_state, opt_input, opt_mode);'
    assert original.count(hook)==1
    traced=enable+original.replace(hook,hook+'\n#ifdef V91_OBSERVER\n        if (::v91::enabled()) ::v91::used(mrt_, observation, eval_time, opt_state, opt_input, opt_mode);\n#endif')
    tail='    has_last_command_ = true;\n    return true;';assert traced.count(tail)==1
    traced=traced.replace(tail,'    has_last_command_ = true;\n#ifdef V91_OBSERVER\n    if (::v91::enabled()) ::v91::command(out);\n#endif\n    return true;')
    src=out/'WbcBridgeCore.cpp';src.open('x').write(traced)
    compiler=json.loads((RECOVERY/'compile_COMMAND.private.json').read_bytes());cwd=Path(compiler['cwd'])
    argv=list(compiler['argv']);argv[argv.index('-o')+1]=str(out/'WbcBridgeCore.DISABLED.o');argv[argv.index('-c')+1]=str(src)
    argv.insert(1,'-I'+str(root/'CODE'))
    execute(argv,cwd,out,'DISABLED_COMPILE',150)
    # Source basename is identical; no observer macros compile into disabled code.
    disabled_exact=sha(out/'WbcBridgeCore.DISABLED.o')==proof['original_object_sha256']
    write(out/'DISABLED_ACTUAL.json',dict(disabled_object_byte_equal_frozen_object=disabled_exact,
        expected=proof['original_object_sha256'],actual=sha(out/'WbcBridgeCore.DISABLED.o'),physics_ticks=0))
    if not disabled_exact:raise ValueError('Observer-disabled source does not reconstruct original object exactly')
    argv[argv.index('-o')+1]=str(out/'WbcBridgeCore.OBSERVED.o');argv.insert(1,'-DV91_OBSERVER=1')
    execute(argv,cwd,out,'OBSERVED_COMPILE',150)
    link=json.loads((RECOVERY/'link_COMMAND.private.json').read_bytes());argv=list(link['argv'])
    old='CMakeFiles/go2_x5_ocs2_node.dir/src/WbcBridgeCore.cpp.o';assert argv.count(old)==1
    argv=[str(out/'WbcBridgeCore.OBSERVED.o')if a==old else a for a in argv]
    argv=['/opt/ros/jazzy/lib/libfastcdr.so.2.2.8'if a=='/opt/ros/jazzy/lib/libfastcdr.so.2.2.7'else a for a in argv]
    argv[argv.index('-o')+1]=str(out/'go2_x5_ocs2_node_OBSERVER')
    execute(argv,link['cwd'],out,'OBSERVED_LINK',60)
    value=dict(status='ISOLATED_PASSIVE_OBSERVER_BUILD_PASS_NOT_RUNTIME_OR_PHYSICS_QUALIFIED',
        plan_sha='4f8d815afabaf3d410cea78176c5cdb53d4a11c7',code_sha256=sha(Path(__file__)),header_sha256=sha(header),
        original_controller_sha256=FROZEN,original_Core_source_sha256=sha(source),
        baseline_relink_proof_sha256=sha(prior),observer_disabled_complete_object_byte_exact=True,
        candidate=str(out/'go2_x5_ocs2_node_OBSERVER'),candidate_sha256=sha(out/'go2_x5_ocs2_node_OBSERVER'),
        selected_reference_capture_site='IMMEDIATELY_AFTER_REAL_EVALUATE_POLICY_INSIDE_CORE_AFTER_INTERNAL_UPDATE',
        extra_updatePolicy_calls=0,extra_evaluatePolicy_calls=0,stored_selected_data='DIRECT_ACTIVE_COMMAND_TARGET_AND_POLICY_OUTPUT',
        solver_native_sequence='MISSING; OBSERVED_CONTENT_FINGERPRINT_AND_ADDRESS_ARE_SEPARATE',
        physical_tick_join='NOT_YET_QUALIFIED; DO_NOT_INFER_TICK_FROM_BRIDGE_LOCAL_TIME',
        accepted_wire_join='NOT_YET_QUALIFIED; NO_NEAREST_PUBLICATION_SUBSTITUTION',
        original_PD_consumer_mapping='SEPARATE_STATIC_AND_USE_TIME_OBSERVER_REQUIRED',
        observer_output_enabled_only_with_fresh_explicit_path=True,baseline_files_changed=False,
        native_timing_and_output_parity=False,physical_runtime_selected_reference_evidence=False,
        model_forwards=0,optimizer_updates=0,physics_ticks=0,new_native_attempts=0,wall_seconds=time.monotonic()-start)
    write(out/'ACTUAL.json',value);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
