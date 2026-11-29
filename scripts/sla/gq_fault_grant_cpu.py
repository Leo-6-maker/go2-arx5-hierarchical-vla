"""Exercise the real advance_to -> require_live_window -> once-ENTER path.

All publisher/state/owner objects here are explicitly CPU fixtures. The real
clock gate and file handoff functions execute only in new private fixtures;
there is no ROS node, native process or physical integration.
"""
import argparse,importlib.util,json,types,hashlib
from pathlib import Path
from types import SimpleNamespace
from v91_runtime_audit import sha,write


def run(root):
    from scripts.sla.gq_stop_native import SCOPE
    from go2arx5_vla.world_model import target_reference
    out=root/'GQ/FAULT_GRANT_FULL_ENTRY_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    source=root/'GQ/STOP_NATIVE_OVERLAY_03/source/src/go2arx5_vla/world_model/target_sequential.py'
    old=source.read_text()
    changed=old.replace('        if self.spec.get("gq_card_id"):\n','        gq_fault_grant=False\n        if self.spec.get("gq_card_id"):\n')
    assert changed!=old
    a='            if allow_fault_boundary(self,ticks):allowed.add(ticks)'
    b='            gq_fault_grant=allow_fault_boundary(self,ticks)\n            if gq_fault_grant:allowed.add(ticks)'
    assert changed.count(a)==1;changed=changed.replace(a,b)
    a="packet=self.observe();require_live_window(self.active_reference['source_mpc_s'],packet['time_s'],ticks-packet['step'])"
    b="packet=self.observe();require_live_window(self.active_reference['source_mpc_s'],packet['time_s'],25 if gq_fault_grant else ticks-packet['step'])"
    assert changed.count(a)==1;changed=changed.replace(a,b)
    compile(changed,str(out/'target_sequential_cpu.py'),'exec');(out/'target_sequential_cpu.py').write_text(changed)
    results=[]
    for revision,text in [('ORIGINAL_FAULT_BRIDGE',old),('STRICT_25TICK_FRESHNESS_PROOF_FOR_ONE_FAULT_TICK',changed)]:
        path=out/(revision+'.py');path.write_text(text)
        name='go2arx5_vla.world_model._gq_fault_cpu_'+revision
        spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for scenario in ('registered_fault','expired_reference','future_reference','outside_cap','changed_packet','repeated_ENTER','normal25'):
            folder=out/revision/scenario;folder.mkdir(parents=True,mode=0o700)
            state=dict(step=6203,time_s=12.406000000000812);source_time=12.106
            ticks=6204
            if scenario=='expired_reference':source_time=12.006
            if scenario=='future_reference':source_time=12.506
            if scenario=='outside_cap':ticks=6205
            if scenario=='normal25':state=dict(step=6153,time_s=12.306000000000778);source_time=12.106;ticks=6178
            packet=b'PREDECLARED_CPU_FAULT_PACKET';(folder/'gripper.bin').write_bytes(packet)
            write(folder/'GQ_FAULT_INTENT.json',dict(invalid_packet_SHA256=hashlib.sha256(packet).hexdigest()))
            if scenario=='changed_packet':(folder/'gripper.bin').write_bytes(packet+b'bad')
            if scenario=='repeated_ENTER':(folder/'CLOCK_RESUME_REQUESTS.jsonl').write_text(json.dumps(dict(requested_step=6204))+'\n')
            sent=[];windows=[]
            fake=SimpleNamespace(spec=dict(scope=SCOPE,gq_card_id='CPU_FIXTURE',max_ticks=6204,
                phase='collect-target-mobile-wbc-boundary-v1',mobile_wbc_boundary_v1=True,startup_pause_stride_ticks=25),
                output=folder,observe=lambda:dict(state),trace_sealed=False,dynamic_phase=lambda:True,
                active_reference=dict(source_mpc_s=source_time),ros_journal=None,performance=None,
                keys=SimpleNamespace(get_subscription_count=lambda:1),publish=lambda pub,text:sent.append(text))
            def spin(seconds,predicate=None):
                if sent:raise RuntimeError('CPU_SIMULATED_OWNER_STOP_BEFORE_NEXT_STATE')
                return bool(predicate())if predicate else True
            fake.spin=spin;fake.resume_clock_once=types.MethodType(module.TargetSequentialAdapter.resume_clock_once,fake)
            original=target_reference.require_live_window
            def checked(src,clock,count):
                value=original(src,clock,count);windows.append(dict(value,requested_reference_proof_ticks=count));return value
            target_reference.require_live_window=checked
            error=None
            try:module.TargetSequentialAdapter.advance_to(fake,ticks)
            except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc))
            finally:target_reference.require_live_window=original
            if scenario=='normal25' or(revision.startswith('STRICT')and scenario=='registered_fault'):
                assert sent==['ENTER']and len(windows)==1 and windows[0]['requested_reference_proof_ticks']==25
                assert error['message']=='CPU_SIMULATED_OWNER_STOP_BEFORE_NEXT_STATE'
                assert int((folder/'step_quota').read_text())==ticks
            else:assert sent==[]
            if scenario=='registered_fault'and revision.startswith('ORIGINAL'):
                assert error['message']=='ACTUAL_SOURCE_AND_COMPLETE_RELATIVE_ATOMS_REQUIRED'
            results.append(dict(revision=revision,scenario=scenario,ENTER_count=len(sent),requested_actual_step_quota=ticks,
                original_EEF_freshness_proofs=windows,expected_CPU_exception=error,actual_integrations=0))
    write(out/'ACTUAL.json',dict(status='FULL_REAL_ADVANCE_CLOCK_FRESHNESS_AND_ONCE_ENTER_CPU_PATH_PASS_NO_NATIVE',
        actual_old_source_SHA256=sha(source),prepared_new_source_SHA256=sha(out/'target_sequential_cpu.py'),
        original_failure_reproduced=True,new_registered_single_fault_grant_accepted_once=True,
        unchanged_original_reference_check_proves_full25_ticks_not_one=True,
        original_normal25_route_unchanged=True,expired_future_outside_cap_changed_packet_and_duplicate_rejected=True,
        actual_tick_cap_remains6204=True,no_new_reference_or_physics_clock_relaxation=True,
        all_objects_are_private_CPU_fixture=True,results=results,new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(status='FULL_ADVANCE_AND_ONCE_ENTER_CPU_PATH_PASS',checks=len(results),new_ticks=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
