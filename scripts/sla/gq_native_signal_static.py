"""Bind the native signal-return path and its explicit ROS init option."""
import argparse,json,re,shlex,subprocess
from pathlib import Path
from v91_runtime_audit import sha,write


def run(root):
    out=root/'GQ/NATIVE_SIGNAL_STATIC_R2';assert not out.exists();out.mkdir(mode=0o700)
    build=Path('/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/task-learning-native-ui-build-20261109-03')
    binary=build/'candidate-01/rl_sim_mujoco';spec_path=build/'EXECUTION_SPEC.json';spec=json.loads(spec_path.read_bytes())
    assert sha(binary)=='39e5136603f51c092b2f3e595245468dbb0c12dbca79818b0df08da8dd4af7dd'
    portions={}
    for role,start,end in [('main',0xede00,0xede80),('SIGINT_handler',0xf0110,0xf0200),('ROS_init',0xfdb00,0xfdb30)]:
        cmd=['objdump','-d','-C',f'--start-address={hex(start)}',f'--stop-address={hex(end)}',str(binary)]
        text=subprocess.check_output(cmd,text=True);(out/(role+'.private.txt')).write_text(text);portions[role]=text
    assert 'signalHandler(int)'in portions['main']and '$0x2,%edi'in portions['main']and 'signal@plt'in portions['main']
    assert 'xchg'in portions['SIGINT_handler']and 'ret'in portions['SIGINT_handler']
    assert '$0x3,%ecx'in portions['ROS_init']and 'rclcpp::init'in portions['ROS_init']
    flags=Path(spec['main_flags']);includes=next(l.split('=',1)[1]for l in flags.read_text().splitlines()if l.startswith('CXX_INCLUDES ='))
    header=Path('/opt/ros/jazzy/include/rclcpp/rclcpp/utilities.hpp')
    source='#include <rclcpp/utilities.hpp>\nstatic_assert(static_cast<int>(rclcpp::SignalHandlerOptions::None)==3);\n'
    command=['g++','-std=c++17',*shlex.split(includes),'-x','c++','-fsyntax-only','-']
    p=subprocess.run(command,input=source,capture_output=True,text=True,timeout=60)
    (out/'HEADER_CHECK.private.log').write_text(p.stdout+p.stderr);assert p.returncode==0,p.stderr
    write(out/'ACTUAL.json',dict(status='PINNED_NATIVE_SIGINT_RETURN_AND_EXPLICIT_ROS_NONE_STATIC_ABI_CHECK_PASS',
        native_SHA256=sha(binary),build_spec_SHA256=sha(spec_path),current_build_include_flags_SHA256=sha(flags),
        ROS_signal_enum_header_SHA256=sha(header),header_compile_static_assert_None_equals3=True,
        binary_main_registers_SIGINT2_with_returning_flag_setter=True,binary_ROS_init_fourth_argument=3,
        explicit_ROS_init_handler_option='None_BY_CURRENT_BUILD_HEADER_ABI',
        static_interpretation='THIS_INIT_CALL_REQUESTS_NO_SIGNAL_HANDLER_INSTALLATION; NOT_OBSERVATION_OF_LIVE_SIGACTION',
        actual_runtime_SIGINT_handler='NOT_MEASURED',native_postSTOP_zero_integrations='NOT_PHYSICALLY_TESTED',
        private_disassembly_SHA256={role:sha(out/(role+'.private.txt'))for role in portions},
        CPU_header_compile_only=True,new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(status='NATIVE_STATIC_SIGNAL_ABI_BOUND',ROS_init_option='None',native_runtime_not_launched=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
