"""Rehearse the actual Governor execute_episode with explicit CPU boundary stubs."""
import argparse,hashlib,json,os,sys,types
from pathlib import Path
import numpy as np


def run(root):
    overlay=root/'GQ/GOVERNOR_NATIVE_OVERLAY_03'
    parent=json.loads((overlay/'PARENT_UNREGISTERED.json').read_bytes())
    source=Path(parent['source_root']);sys.path[:0]=[str(source/'scripts/sla'),*parent['native_environment']['PYTHONPATH'].split(':')]
    import scripts.sla.gq_stop_native as entry
    import scripts.wm02.mobile_boundary_runner_v1 as boundary
    import go2arx5_vla.world_model.native_live_control_v3 as live
    from scripts.pi0294.task_gripper_contract import require_working_target,MECHANICAL_TRAVEL,WORKING_OPEN
    from scripts.sla.gq_live_reference_snapshot import RECORD
    out=overlay/'EPISODE_CPU_FIXTURE';assert not out.exists();out.mkdir(mode=0o700)
    class Wrapper:
        def __init__(self):self.closed=False
        def poll(self):return 0 if self.closed else None
    class Adapter:
        def __init__(self):
            self.output=out;self.step=2503;self.ref=np.full(2,WORKING_OPEN);self.velocity=np.zeros(2)
            self.last=np.asarray([0]*9+[WORKING_OPEN/MECHANICAL_TRAVEL],float);self.action=None;self.installs=0;self.consumes=0
            self.spec=dict(scope=entry.SCOPE,max_ticks=6204);self.wrapper=Wrapper();self.processes=[('sim',self.wrapper)]
            self.actual_state=types.SimpleNamespace(model=types.SimpleNamespace(jnt_dofadr=np.array([0,1]),
                joint=lambda name:types.SimpleNamespace(id=0 if 'left'in name else 1)))
        def prepare_dynamic(self):pass
        def observe(self):return dict(step=self.step,time_s=.002*self.step,qvel=self.velocity.copy())
        def measured_task_state(self):return dict(tcp=np.eye(4),finger_q=self.ref.copy(),left_object_contact=False,right_object_contact=False)
        def advance_to(self,target):
            assert target==6204 and self.step==6203
            assert entry.allow_fault_boundary(self,6204)
            self.wrapper.closed=True
            raise RuntimeError('CPU_FAULT_BOUNDARY_STUB_NOT_PHYSICS')
    adapter=Adapter()
    def install(a,action,base):
        assert action.shape==(40,10) and base.shape==(41,4,4)
        require_working_target(action[:,9]);width=MECHANICAL_TRAVEL*action[:,9]
        previous=MECHANICAL_TRAVEL*a.last[9]
        assert np.max(abs(np.diff(np.r_[previous,width]))/.05)<=.04+1e-12
        a.action=action.copy();a.installs+=1
    def consume(a,action,*,sequence):
        assert a.action is not None and sequence==a.consumes
        start=a.step;target=MECHANICAL_TRAVEL*a.action[0,9]
        with(out/'GQ_REFERENCE.private.bin').open('ab')as trace:
            for _ in range(25):
                old=a.ref.copy();a.ref+=np.clip(target-a.ref,-.04*.002,.04*.002);a.velocity=(a.ref-old)/.002;a.step+=1
                trace.write(RECORD.pack(b'GQREF01\0',1,1,a.step,.002*a.step,123,*a.ref,target/MECHANICAL_TRAVEL,
                    .002*start+.4,sequence,a.step,3,1))
        a.last=a.action[0].copy();a.consumes+=1
        row=dict(native_start_step=start,native_end_step=a.step,ticks=25,installed_EEF10=a.last.tolist(),
            gripper_command=dict(sequence=sequence,source_native_s=.002*start),CPU_STUB_NOT_ACTUAL_CONSUMPTION=True)
        with(out/'MOBILE_SAMPLES.private.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
        return a.measured_task_state(),np.eye(4)
    boundary.arm=lambda a:np.eye(4);boundary.install=install;boundary.consume=consume
    live.live_path=lambda a,name:a.output/name
    entry.mapped=lambda a:dict(CPU_STUB_NOT_LOADED_PROCESS=True)
    intent=entry.execute_episode(adapter)
    assert adapter.step==6203 and adapter.consumes==148 and adapter.installs==39
    assert intent['boundary_native_step']==6203 and adapter.wrapper.closed
    recorded=json.loads((out/'GOVERNOR20_CONSUMED.json').read_bytes());assert len(recorded['rows'])==20
    value=dict(status='ACTUAL_GOVERNOR_EXECUTE_EPISODE_CPU_BOUNDARY_STUB_REHEARSAL_PASS_NOT_NATIVE',
        exact_episode_source_SHA256=hashlib.sha256(Path(entry.__file__).read_bytes()).hexdigest(),
        warmup_atoms=128,Governor_query_atoms=20,reference_installs=39,
        real_consume_return_contract_is_measured_task_state_not_record=True,
        all_generated_H40_ranges_and_first_seams_checked=True,
        typed_fault_allowance_route_checked=True,one_invalid_packet_built=True,
        all_control_physics_ACK_and_processes_are_explicit_CPU_stubs=True,
        no_real_ros_nodes_or_native_children_started=True,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0)
    (overlay/'EPISODE_CPU_ACTUAL.json').open('x').write(json.dumps(value,indent=2)+'\n');print(json.dumps(value))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
