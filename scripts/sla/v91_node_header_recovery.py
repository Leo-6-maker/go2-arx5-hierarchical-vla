"""Recover frozen node header semantics privately, requiring exact rebuild.

The installed rclcpp loaned-message template differs from the frozen object.
Use official pinned headers in this task directory, not a system downgrade.
Do not build an observer unless original whole node object AND binary match.
"""
import argparse,hashlib,io,json,tarfile,time,urllib.request
from pathlib import Path
from v91_runtime_audit import sha,write,FROZEN
from v91_controller_build import RECOVERY,execute

ROS_COMMIT='3aa906a2c7ad13d1623b31a55731993f56538e72'
SUBSCRIPTION_BLOB='b0fa228524756feb727fa66235fff3af0c26ff16'

def run(root):
    out=root/'A0_NODE_HEADER_RECOVERY';out.mkdir(mode=0o700);start=time.monotonic()
    url=f'https://codeload.github.com/ros2/rclcpp/tar.gz/{ROS_COMMIT}'
    with urllib.request.urlopen(url,timeout=60)as f:archive=f.read(8*1024**2+1)
    assert len(archive)<8*1024**2
    (out/'official_headers.tar.gz').open('xb').write(archive)
    prefix=f'rclcpp-{ROS_COMMIT}/rclcpp/include/'
    overlay=out/'header_overlay';overlay.mkdir(mode=0o700);members=[]
    with tarfile.open(fileobj=io.BytesIO(archive),mode='r:gz')as bundle:
        for m in bundle:
            if not m.isfile()or not m.name.startswith(prefix):continue
            relative=Path(m.name[len(prefix):]);assert not relative.is_absolute()and'..'not in relative.parts
            p=overlay/relative;p.parent.mkdir(parents=True,exist_ok=True)
            data=bundle.extractfile(m).read();assert len(data)<4*1024**2
            p.open('xb').write(data);members.append(dict(path=str(relative),sha256=sha(p)))
    assert 100<len(members)<600
    header=overlay/'rclcpp/subscription.hpp';data=header.read_bytes()
    gitblob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    assert gitblob==SUBSCRIPTION_BLOB
    current=Path('/opt/ros/jazzy/include/rclcpp/rclcpp/subscription.hpp')
    evidence=dict(upstream_commit=ROS_COMMIT,upstream_tag='28.1.22',archive_sha256=sha(out/'official_headers.tar.gz'),
        independent_GitHub_subscription_blob=gitblob,private_header_sha256=sha(header),current_system_subscription_sha256=sha(current),
        members=members,system_headers_or_libraries_changed=False)
    write(out/'HEADERS.json',evidence)
    compile_spec=json.loads((RECOVERY/'compile_COMMAND.private.json').read_bytes())
    link=json.loads((RECOVERY/'link_COMMAND.private.json').read_bytes())
    original_node=RECOVERY/'go2_x5_ocs2_node.cpp.o';source=RECOVERY/'go2_x5_ocs2_node.cpp'
    argv=list(compile_spec['argv']);argv[1:1]=['-isystem',str(overlay),'-ffile-prefix-map='+str(overlay)+'=/opt/ros/jazzy/include/rclcpp']
    argv[argv.index('-c')+1]=str(source);argv[argv.index('-o')+1]=str(out/'NODE_ORIGINAL.o')
    execute(argv,compile_spec['cwd'],out,'ORIGINAL_NODE_COMPILE',150)
    exact=sha(out/'NODE_ORIGINAL.o')==sha(original_node)
    proof=dict(status='PRIVATE_PINNED_HEADERS_ORIGINAL_NODE_OBJECT_MATCH'if exact else'PRIVATE_HEADERS_STILL_NODE_OBJECT_MISMATCH_NO_DEPLOY',
        original_object_sha256=sha(original_node),reconstructed_object_sha256=sha(out/'NODE_ORIGINAL.o'),
        original_node_source_sha256=sha(source),headers_receipt_sha256=sha(out/'HEADERS.json'),
        code_sha256=sha(Path(__file__)),object_byte_exact=exact,model_calls=0,optimizer_updates=0,physics_ticks=0)
    write(out/'ORIGINAL_PROOF.json',proof)
    if not exact:write(out/'ACTUAL.json',proof);print(json.dumps(proof),flush=True);return
    original=source.read_text();pieces=['#ifdef V91_OBSERVER','#include "v91_node_observer.hpp"','#endif',f'#line 1 "{source}"']
    hooks={'    command_pub_->publish(msg);':'::v91::node_arm(source_tick, start_time_.nanoseconds(), static_cast<int>(get_clock()->get_clock_type()), msg.header.stamp.sec, msg.header.stamp.nanosec)',
           '      base_command_pub_->publish(base);':'::v91::node_base()'}
    for n,line in enumerate(original.splitlines(),1):
        pieces.append(line)
        if line in hooks:pieces.extend(['#ifdef V91_OBSERVER',f'    if (::v91::enabled()) {hooks[line]};','#endif',f'#line {n+1} "{source}"'])
    patched=out/'go2_x5_ocs2_node.cpp';patched.open('x').write('\n'.join(pieces)+'\n')
    argv[argv.index('-c')+1]=str(patched);argv[argv.index('-o')+1]=str(out/'NODE_DISABLED.o');argv.insert(1,'-I'+str(root/'CODE'))
    execute(argv,compile_spec['cwd'],out,'DISABLED_NODE_COMPILE',150)
    assert sha(out/'NODE_DISABLED.o')==sha(original_node),'Observer-disabled node must remain complete-object exact'
    def linked(node,core,name):
        args=list(link['argv']);count=0
        for i,a in enumerate(args):
            if a.endswith('.o')and'go2_x5_ocs2_node.cpp.o'in a:args[i]=str(node);count+=1
            elif a.endswith('src/WbcBridgeCore.cpp.o'):args[i]=str(core);count+=1
            elif a=='/opt/ros/jazzy/lib/libfastcdr.so.2.2.7':args[i]='/opt/ros/jazzy/lib/libfastcdr.so.2.2.8'
        assert count==2
        binary=out/name;args[args.index('-o')+1]=str(binary)
        execute(args,link['cwd'],out,name+'_LINK',60);return binary
    baseline=linked(out/'NODE_DISABLED.o',root/'A0_CONTROLLER_BUILD_R2/WbcBridgeCore.BASELINE.o','BASELINE_DISABLED')
    assert sha(baseline)==FROZEN,'Disabled full binary must remain exact frozen controller'
    argv[argv.index('-o')+1]=str(out/'NODE_OBSERVED.o');argv.insert(1,'-DV91_OBSERVER=1')
    execute(argv,compile_spec['cwd'],out,'OBSERVED_NODE_COMPILE',150)
    candidate=linked(out/'NODE_OBSERVED.o',root/'A0_PASSIVE_OBSERVER_BUILD/WbcBridgeCore.OBSERVED.o','go2_x5_ocs2_node_OBSERVED_WITH_ROS_CLOCK')
    write(out/'ACTUAL.json',dict(status='PRIVATE_PINNED_HEADERS_NODE_AND_CORE_OBSERVER_BUILD_PASS_NOT_NATIVE_QUALIFIED',
        code_sha256=sha(Path(__file__)),node_hook_header_sha256=sha(root/'CODE/v91_node_observer.hpp'),
        headers_receipt_sha256=sha(out/'HEADERS.json'),original_node_object_byte_exact=True,disabled_node_object_byte_exact=True,
        disabled_complete_binary_byte_exact=True,baseline_sha256=sha(baseline),candidate=str(candidate),candidate_sha256=sha(candidate),
        baseline_files_changed=False,system_headers_changed=False,node_started=False,
        missing=['NATIVE_OUTPUT_AND_TIMING_PARITY','ROS_CLOCK_TO_NATIVE_TICK_JOIN','REAL_CONSUMER_ACK','PD_AXIS_AND_USE_JOIN'],
        optimizer_updates=0,model_calls=0,physics_ticks=0,wall_seconds=time.monotonic()-start))
    print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
