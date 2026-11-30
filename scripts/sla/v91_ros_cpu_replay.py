"""Real frozen/observed ROS nodes, synthetic MPC messages, NO physics/solver.

All topics, including /clock and absolute hardware-looking names, are remapped
to a fresh private namespace on localhost. The independent subscriber proves
ROS delivery only, never actuator consumption or physical qualification.
"""
import argparse,json,math,os,shutil,signal,subprocess,time
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from builtin_interfaces.msg import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from std_msgs.msg import String,Float32MultiArray
from trajectory_msgs.msg import JointTrajectory
from ocs2_msgs.msg import MpcFlattenedController,MpcState,MpcInput,ControllerData
from ocs2_msgs.srv import Reset
from v91_runtime_audit import sha,write,FROZEN,CASE,BASE

class Fixture(Node):
    def __init__(self,ns):
        super().__init__('fixture',namespace=ns);self.ns=ns;self.clock_ns=0;self.marker=.12;self.expired=False
        self.arm=[];self.base=[];self.modes=[];self.resets=0;self.phase='CONSTRUCT';self.policy_messages=0
        latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
        self.clock_pub=self.create_publisher(Clock,ns+'/clock',10)
        self.joint_pub=self.create_publisher(JointState,ns+'/arm_state',10)
        self.slam_pub=self.create_publisher(Odometry,ns+'/odom',10)
        self.mode_pub=self.create_publisher(String,ns+'/mode',latched)
        self.policy_pub=self.create_publisher(MpcFlattenedController,ns+'/mobile_manipulator_mpc_policy',1)
        self.create_subscription(JointTrajectory,ns+'/arm_request',self.receive_arm,10)
        self.create_subscription(Float32MultiArray,ns+'/base_request',self.receive_base,10)
        self.create_subscription(String,ns+'/mode_request',lambda m:self.modes.append(m.data),10)
        self.create_service(Reset,ns+'/mobile_manipulator_mpc_reset',self.reset)
        self.create_timer(.02,self.publish_policy)
    def stamp(self):return Time(sec=self.clock_ns//10**9,nanosec=self.clock_ns%10**9)
    def publish_clock(self):self.clock_pub.publish(Clock(clock=self.stamp()))
    def sensors(self):
        j=JointState();j.header.stamp=self.stamp();j.name=['x5_joint'+str(i+1)for i in range(6)];j.position=[0.,.9,.9,0.,0.,0.];j.velocity=[0.]*6
        o=Odometry();o.header.stamp=self.stamp();o.pose.pose.position.z=.3;o.pose.pose.orientation.w=1.
        self.joint_pub.publish(j);self.slam_pub.publish(o)
    def publish_policy(self):
        msg=MpcFlattenedController();msg.controller_type=msg.CONTROLLER_FEEDFORWARD
        msg.init_observation.time=self.marker;msg.init_observation.state=MpcState(value=[0.]*12);msg.init_observation.input=MpcInput(value=[0.]*12)
        msg.plan_target_trajectories.time_trajectory=[0.,120.]
        msg.plan_target_trajectories.state_trajectory=[MpcState(value=[self.marker,0.,.6,0.,0.,0.,1.])for _ in range(2)]
        msg.plan_target_trajectories.input_trajectory=[MpcInput(value=[0.]*12)for _ in range(2)]
        msg.time_trajectory=[0.,.1 if self.expired else 120.]
        x=[.05,0.,.4,0.,0.,0.]+[self.marker]*6;u=[.02]*12
        msg.state_trajectory=[MpcState(value=x)for _ in range(2)];msg.input_trajectory=[MpcInput(value=u)for _ in range(2)]
        msg.mode_schedule.mode_sequence=[0];msg.data=[ControllerData(data=u)for _ in range(2)]
        self.policy_pub.publish(msg);self.policy_messages+=1
    def reset(self,request,response):self.resets+=1;response.done=True;return response
    def receive_arm(self,msg):
        assert len(msg.points)==1
        p=msg.points[0];self.arm.append(dict(phase=self.phase,receive_monotonic_ns=time.monotonic_ns(),
            stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,names=list(msg.joint_names),q=list(p.positions),dq=list(p.velocities)))
    def receive_base(self,msg):self.base.append(dict(phase=self.phase,receive_monotonic_ns=time.monotonic_ns(),data=list(msg.data)))

def drive(f,p,seconds):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if p is not None and p.poll()is not None:raise RuntimeError('Isolated controller exited '+str(p.returncode))
        rclpy.spin_once(f,timeout_sec=min(.01,max(0,end-time.monotonic())))

def one(root,out,spec,label,binary):
    arm=out/label;arm.mkdir(mode=0o700);cache=arm/'codegen';src=Path(spec['codegen_lib'])
    total=sum(p.stat().st_size for p in src.rglob('*')if p.is_file());assert total<256*1024**2
    shutil.copytree(src,cache)
    ns=f'/v91_cpu_{os.getpid()}_{label.lower()}';fixture=Fixture(ns)
    args=[str(binary),'--ros-args','-r','__ns:='+ns,'-p','use_sim_time:=true',
        '-p','taskFile:='+str(BASE/'src/ctrl/go2_x5_ocs2/config/task_floating.info'),
        '-p','urdfFile:='+str(BASE/'src/ctrl/go2_x5_description/urdf/arx5_ac1_floating.urdf'),'-p','libFolder:='+str(cache)]
    for param,topic in [('arm_state_topic','arm_state'),('slam_topic','odom'),('mode_topic','mode'),
                        ('command_topic','arm_request'),('base_command_topic','base_request'),('gait_phase_topic','gait_phase')]:
        args+=['-p',param+':='+ns+'/'+topic]
    for old,new in [('/clock','clock'),('/go2_x5/ee/state','ee_state'),('/go2_x5/arm/mode/request','mode_request')]:args+=['-r',old+':='+ns+'/'+new]
    env={k:v for k,v in os.environ.items()if not k.startswith(('WM02_','MOBILE_','PI0294_'))}
    env.pop('LD_PRELOAD',None);env.pop('V91_SELECTED_TRACE',None);env.update(ROS_LOG_DIR=str(arm/'ros_logs'),CUDA_VISIBLE_DEVICES='')
    env['LD_LIBRARY_PATH']=spec['native_environment']['LD_LIBRARY_PATH']
    if label=='OBSERVED':env['V91_SELECTED_TRACE']=str(arm/'SELECTED_TRACE.jsonl')
    log=arm/'controller.log';p=None;closed=False;start=time.monotonic();measured=[]
    try:
        with log.open('xb')as stream:
            p=subprocess.Popen(args,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,start_new_session=True)
        write(arm/'START.json',dict(pid=p.pid,argv=args,binary_sha256=sha(binary),ROS_DOMAIN_ID=os.environ.get('ROS_DOMAIN_ID'),
            namespace=ns,all_control_topics_private=True,physical_simulator_or_solver=False,model_calls=0,physics_ticks=0))
        fixture.mode_pub.publish(String(data='HOLD'))
        deadline=time.monotonic()+40
        while 'ready; waiting for'not in log.read_text(errors='replace'):
            if time.monotonic()>deadline:raise TimeoutError('CPU node construction40s bound')
            fixture.publish_clock();fixture.sensors();drive(fixture,p,.05)
        assert fixture.clock_ns==0
        exe=Path(os.readlink(f'/proc/{p.pid}/exe'));assert sha(exe)==sha(binary)
        write(arm/'LOADED.json',dict(pid=p.pid,executable=str(exe),sha256=sha(exe),
            loaded_map_paths=sorted(set(l.split()[-1]for l in Path(f'/proc/{p.pid}/maps').read_text().splitlines()if'/'in l))))
        fixture.phase='WARMUP';fixture.mode_pub.publish(String(data='WBC'));drive(fixture,p,.1)
        for _ in range(32):
            fixture.clock_ns+=20_000_000;fixture.publish_clock();fixture.sensors();drive(fixture,p,.04)
        assert fixture.resets==1 and fixture.arm and fixture.base
        for marker,phase,count in[(.12,'WBC_12',16),(.24,'WBC_24',16),(.24,'ARM_ONLY',8)]:
            fixture.phase=phase;fixture.marker=marker
            if phase=='ARM_ONLY':fixture.mode_pub.publish(String(data='OCS2'))
            drive(fixture,p,.12)
            for _ in range(count):
                a0=len(fixture.arm);b0=len(fixture.base)
                fixture.clock_ns+=20_000_000;fixture.publish_clock();fixture.sensors()
                deadline=time.monotonic()+2
                while len(fixture.arm)==a0 or(phase!='ARM_ONLY'and len(fixture.base)==b0):
                    if time.monotonic()>deadline:raise TimeoutError('No expected synthetic command at '+phase)
                    drive(fixture,p,.01)
                drive(fixture,p,.015)
                aa=fixture.arm[a0:];bb=fixture.base[b0:]
                assert len(aa)==1 and aa[0]['stamp_ns']==fixture.clock_ns
                assert all(abs(q-marker)<1e-6 for q in aa[0]['q'])
                assert len(bb)==(0 if phase=='ARM_ONLY'else 1)
                measured.append(dict(phase=phase,clock_ns=fixture.clock_ns,q=aa[0]['q'],dq=aa[0]['dq'],base=None if not bb else bb[0]['data']))
        fixture.phase='HELD_CLOCK';counts=(len(fixture.arm),len(fixture.base));fixture.sensors();drive(fixture,p,.15)
        assert counts==(len(fixture.arm),len(fixture.base))
        fixture.phase='EXPIRED_POLICY';fixture.expired=True;drive(fixture,p,.12)
        fixture.clock_ns+=20_000_000;fixture.publish_clock();fixture.sensors();drive(fixture,p,.15)
        assert counts==(len(fixture.arm),len(fixture.base))
        fixture.phase='STALE_ODOM';fixture.clock_ns+=2_000_000_000;fixture.publish_clock();drive(fixture,p,.2)
        assert 'HOLD'in fixture.modes and counts==(len(fixture.arm),len(fixture.base))
        write(arm/'DELIVERY.json',dict(measured=measured,all_arm_receives=fixture.arm,all_base_receives=fixture.base,
            reset_requests=fixture.resets,mode_requests=fixture.modes,policy_messages=fixture.policy_messages,
            ROS_receive_is_not_actuator_ACK=True,source_clock_is_synthetic_not_physics=True,
            wall_seconds=time.monotonic()-start))
    finally:
        if p is not None:
            if p.poll()is None:os.killpg(p.pid,signal.SIGINT)
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
            closed=p.poll()is not None
            write(arm/'EXIT.json',dict(pid=p.pid,returncode=p.returncode,no_live_owned_node=closed))
        fixture.destroy_node()
    return measured

def run(root,attempt='01'):
    out=root/('A0_ROS_CPU'if attempt=='01'else'A0_ROS_CPU_R2');out.mkdir(mode=0o700);spec=json.loads((CASE/'EXECUTION_SPEC.json').read_bytes())
    proof=root/'A0_NODE_HEADER_RECOVERY/ACTUAL.json';build=json.loads(proof.read_bytes())
    assert build['disabled_complete_binary_byte_exact']and build['baseline_sha256']==FROZEN
    assert os.environ.get('ROS_DOMAIN_ID')=='202'and os.environ.get('ROS_LOCALHOST_ONLY')=='1'
    baseline=root/'A0_NODE_HEADER_RECOVERY/BASELINE_DISABLED';observed=Path(build['candidate'])
    assert sha(baseline)==FROZEN and sha(observed)==build['candidate_sha256']
    rclpy.init(args=[])
    try:
        left=one(root,out,spec,'BASELINE',baseline);right=one(root,out,spec,'OBSERVED',observed)
        assert left==right and len(left)==40
        trace=[json.loads(l)for l in(out/'OBSERVED/SELECTED_TRACE.jsonl').read_text().splitlines()]
        calls={r['call']:r for r in trace if r['event']=='POLICY_USED'}
        commands={r['call']:r for r in trace if r['event']=='BRIDGE_COMMAND'}
        pubs=[r for r in trace if r['event']=='NODE_ARM_PUBLISH_RETURNED'];selected=0
        delivery=json.loads((out/'OBSERVED/DELIVERY.json').read_bytes())
        for r in delivery['measured']:
            matching=[p for p in pubs if p['arm_message_stamp_sec']*10**9+p['arm_message_stamp_nanosec']==r['clock_ns']]
            assert len(matching)==1;pub=matching[0];use=calls[pub['call']];command=commands[pub['call']]
            assert pub['source_ROS_clock_ns']==r['clock_ns']and pub['bridge_start_ROS_clock_ns']==0
            assert use['physics_tick']is None and pub['consumer_ack']is None
            assert abs(use['selected_target_states'][0][0]-r['q'][0])<1e-7
            assert command['arm_q_cmd']==r['q'];selected+=1
        write(out/'ACTUAL.json',dict(status='REAL_ROS_NODE_SELECTED_POLICY_CLOCK_AND_DELIVERY_REPLAY_PASS_NOT_PHYSICAL_QUALIFICATION',
            code_sha256=sha(Path(__file__)),build_receipt_sha256=sha(proof),matched_measured_commands=40,
            baseline_and_observed_command_fields_exact=True,direct_selected_to_actual_ROS_arm_delivery_joins=selected,
            pose_only_arm_commands=8,WBC_arm_and_base_pairs=32,held_clock_no_extra_commands=True,
            expired_policy_no_commands=True,stale_odom_real_HOLD_request_no_commands=True,
            all_topics_remapped_to_private_localhost_namespace=True,all_owned_nodes_exited=True,
            missing=['ACTUAL_PHYSICS_RUNTIME_TIMING','ACTUATOR_CONSUMPTION_AND_NATIVE_TICK_JOIN'],
            native_attempts=0,physics_ticks=0,neural_model_calls=0,optimizer_updates=0))
        print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)
    finally:rclpy.shutdown()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--attempt',choices=('01','02'),default='01');args=p.parse_args()
    try:run(args.root,args.attempt)
    except Exception as e:
        out=args.root/('A0_ROS_CPU'if args.attempt=='01'else'A0_ROS_CPU_R2')
        if out.exists()and not(out/'FAILURE.json').exists():write(out/'FAILURE.json',dict(status='ROS_CPU_QUALIFICATION_FAILED_NO_NATIVE_OR_GPU_DISPATCH',error_type=type(e).__name__,error=str(e),physics_ticks=0,neural_model_calls=0,optimizer_updates=0))
        raise
