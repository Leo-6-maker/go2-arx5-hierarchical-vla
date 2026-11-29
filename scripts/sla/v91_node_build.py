"""Build node publication/ROS clock hooks beside the byte-proven controller.

Build only: no node is launched; unknown consumption is never called an ACK.
"""
import argparse,json,time
from pathlib import Path
from v91_controller_build import RECOVERY,execute
from v91_runtime_audit import sha,write

def run(root,attempt='01'):
    out=root/('A0_NODE_PUBLICATION_BUILD' if attempt=='01' else 'A0_NODE_PUBLICATION_BUILD_R2');out.mkdir(mode=0o700);start=time.monotonic()
    prior=root/'A0_PASSIVE_OBSERVER_BUILD/ACTUAL.json';proof=json.loads(prior.read_bytes())
    assert sha(root/'CODE/v91_selected_observer.hpp')==proof['header_sha256']
    node=RECOVERY/'go2_x5_ocs2_node.cpp';original=node.read_text()
    patched='#ifdef V91_OBSERVER\n#include "v91_node_observer.hpp"\n#endif\n'+original
    arm='    command_pub_->publish(msg);';base='      base_command_pub_->publish(base);'
    assert patched.count(arm)==patched.count(base)==1
    patched=patched.replace(arm,arm+'\n#ifdef V91_OBSERVER\n    if (::v91::enabled()) ::v91::node_arm(source_tick, start_time_.nanoseconds(), static_cast<int>(get_clock()->get_clock_type()), msg.header.stamp.sec, msg.header.stamp.nanosec);\n#endif')
    patched=patched.replace(base,base+'\n#ifdef V91_OBSERVER\n      if (::v91::enabled()) ::v91::node_base();\n#endif')
    if attempt=='02':
        # RCLCPP uses __FILE__/__LINE__ in diagnostics. Preserve their original
        # values in disabled code; never waive complete-object equality.
        lines=original.splitlines();pieces=['#ifdef V91_OBSERVER','#include "v91_node_observer.hpp"','#endif',f'#line 1 "{node}"']
        for number,line in enumerate(lines,1):
            pieces.append(line)
            if line in (arm,base):
                expression='::v91::node_arm(source_tick, start_time_.nanoseconds(), static_cast<int>(get_clock()->get_clock_type()), msg.header.stamp.sec, msg.header.stamp.nanosec)'if line==arm else'::v91::node_base()'
                pieces.extend(['#ifdef V91_OBSERVER',f'    if (::v91::enabled()) {expression};','#endif',f'#line {number+1} "{node}"'])
        patched='\n'.join(pieces)+'\n'
    source=out/'go2_x5_ocs2_node.cpp';source.open('x').write(patched)
    compile_spec=json.loads((RECOVERY/'compile_COMMAND.private.json').read_bytes());argv=list(compile_spec['argv'])
    argv[argv.index('-c')+1]=str(source);argv[argv.index('-o')+1]=str(out/'NODE_DISABLED.o');argv.insert(1,'-I'+str(root/'CODE'))
    execute(argv,compile_spec['cwd'],out,'NODE_DISABLED_COMPILE',150)
    link=json.loads((RECOVERY/'link_COMMAND.private.json').read_bytes());original_node=next(Path(a)for a in link['argv']if a.endswith('.o')and'go2_x5_ocs2_node.cpp.o'in a)
    original_node=original_node if original_node.is_absolute()else Path(link['cwd'])/original_node
    equal=sha(out/'NODE_DISABLED.o')==sha(original_node)
    write(out/'DISABLED_PROOF.json',dict(byte_exact_original_node_object=equal,original_object=str(original_node),
        original_sha256=sha(original_node),disabled_sha256=sha(out/'NODE_DISABLED.o')))
    if not equal:
        write(out/'ACTUAL.json',dict(status='NODE_OBSERVER_DISABLED_OBJECT_MISMATCH_NO_OBSERVED_NODE_BUILD_OR_DEPLOYMENT',
            original_object_sha256=sha(original_node),disabled_object_sha256=sha(out/'NODE_DISABLED.o'),
            original_source_sha256=sha(node),code_sha256=sha(Path(__file__)),
            optimizer_updates=0,model_calls=0,physics_ticks=0,baseline_modified=False))
        raise ValueError('No deployment: observer-disabled node differs from frozen node object')
    argv[argv.index('-o')+1]=str(out/'NODE_OBSERVED.o');argv.insert(1,'-DV91_OBSERVER=1')
    execute(argv,compile_spec['cwd'],out,'NODE_OBSERVED_COMPILE',150)
    argv=list(link['argv']);replaced=0
    for i,a in enumerate(argv):
        if a.endswith('.o')and'go2_x5_ocs2_node.cpp.o'in a:argv[i]=str(out/'NODE_OBSERVED.o');replaced+=1
        elif a.endswith('src/WbcBridgeCore.cpp.o'):argv[i]=str(root/'A0_PASSIVE_OBSERVER_BUILD/WbcBridgeCore.OBSERVED.o');replaced+=1
        elif a=='/opt/ros/jazzy/lib/libfastcdr.so.2.2.7':argv[i]='/opt/ros/jazzy/lib/libfastcdr.so.2.2.8'
    assert replaced==2
    binary=out/'go2_x5_ocs2_node_OBSERVED_WITH_ROS_CLOCK';argv[argv.index('-o')+1]=str(binary)
    execute(argv,link['cwd'],out,'NODE_OBSERVED_LINK',60)
    write(out/'ACTUAL.json',dict(status='ISOLATED_NODE_AND_CORE_OBSERVER_BUILD_PASS_NOT_NATIVE_QUALIFIED',
        code_sha256=sha(Path(__file__)),node_hook_header_sha256=sha(root/'CODE/v91_node_observer.hpp'),
        original_node_source_sha256=sha(node),observer_disabled_node_complete_object_exact=True,
        original_node_object_sha256=sha(original_node),Core_observer_proof_sha256=sha(prior),
        candidate=str(binary),candidate_sha256=sha(binary),
        physical_tick_not_inferred_from_bridge_relative_time=True,
        added_fields=['DIRECT_CORE_CALL_TO_ARM_PUBLISH_RETURN','DIRECT_CORE_CALL_TO_BASE_PUBLISH_RETURN','SOURCE_ROS_CLOCK_NS','BRIDGE_START_ROS_CLOCK_NS','ARM_HEADER_STAMP','ROS_CLOCK_TYPE'],
        missing=['REAL_PHYSICAL_RUNTIME','EXACT_ROS_CLOCK_TO_NATIVE_TICK_JOIN','ACTUAL_CONSUMPTION_NOT_PUBLICATION','PD_AXIS_MAPPING_AND_USE_TIME_JOIN','NATIVE_TIMING_OUTPUT_PARITY'],
        baseline_runtime_modified=False,controller_node_started=False,optimizer_updates=0,model_calls=0,physics_ticks=0,
        wall_seconds=time.monotonic()-start))
    print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--attempt',choices=('01','02'),default='01');run(**vars(p.parse_args()))
