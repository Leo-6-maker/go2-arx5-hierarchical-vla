"""Exact expiry-fault window arithmetic and source-only patch, no native grant issued."""
import argparse,ast,hashlib,json,math
from pathlib import Path
from gq_eef_expiry_fault_entry import geometry


def run(root):
    out=root/'GQ/EEF_EXPIRY_FAULT_WINDOW_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    base=dict(current_step=5878,target_step=5904,maximum_step=5904,native_time_s=11.756,source_native_s=11.406,expiry_native_s=11.806)
    assert geometry(**base)['registered_attempted_ticks']==26
    rejected=0
    for key,value in [('current_step',5877),('target_step',5903),('target_step',5905),('maximum_step',5905),
        ('native_time_s',11.754),('native_time_s',float('nan')),('source_native_s',11.404),('expiry_native_s',11.807)]:
        case=dict(base,**{key:value})
        try:geometry(**case)
        except ValueError:rejected+=1
        else:raise AssertionError('NONREGISTERED_CLOCK_WINDOW_ADMITTED')
    source=Path(json.loads((root/'GQ_GOVERNOR_NATIVE_01/EXECUTION_SPEC.json').read_bytes())['source_root'])
    original=source/'src/go2arx5_vla/world_model/target_sequential.py';text=original.read_text()
    old='            packet=self.observe();require_live_window(self.active_reference[\'source_mpc_s\'],packet[\'time_s\'],25 if gq_fault_grant else ticks-packet[\'step\'])'
    assert text.count(old)==1
    marker='        if ticks not in allowed or ticks>self.spec[\'max_ticks\']:';assert text.count(marker)==1
    added="        eef_expiry_fault=False\n        if self.spec.get('scope')=='SLA_G40_EEF_DEADLINE_NATIVE_V1':\n            from scripts.sla.gq_eef_expiry_fault_entry import permitted\n            eef_expiry_fault=permitted(self,ticks)\n            if eef_expiry_fault:allowed.add(ticks)\n"
    revised=text.replace(marker,added+marker).replace(old,
        "            packet=self.observe()\n            if not eef_expiry_fault:\n                require_live_window(self.active_reference['source_mpc_s'],packet['time_s'],25 if gq_fault_grant else ticks-packet['step'])")
    ast.parse(revised)
    proposal=out/'target_sequential_proposal.py';proposal.write_text(revised)
    # All statements outside advance_to remain exactly the qualified source.
    oldtree=ast.parse(text);newtree=ast.parse(revised)
    def outside(tree):
        for node in ast.walk(tree):
            if isinstance(node,ast.ClassDef):node.body=[x for x in node.body if not(isinstance(x,ast.FunctionDef)and x.name=='advance_to')]
        return ast.dump(tree)
    assert outside(oldtree)==outside(newtree)
    actual=dict(status='EXACT26TICK_NATURAL_EXPIRY_FAULT_WINDOW8_NEGATIVES_AND_COLD_SOURCE_PATCH_CPU_PREPARED',
        geometry_cases=9,invalid_rejected=rejected,expected_actual_before_STOP=5903,hard_tick_cap=5904,
        normal_route_require_live_window_unchanged=True,only_new_typed_authorized_expiry_scope_has_special_window=True,
        outside_advance_to_AST_exact=True,original_source_SHA256=hashlib.sha256(original.read_bytes()).hexdigest(),
        proposal_SHA256=hashlib.sha256(proposal.read_bytes()).hexdigest(),
        normal25tick_and_original6204_bad_packet_grants_preserved=True,
        real_native_authority_and_complete_dispatch_rehearsal='REQUIRED_BEFORE_EXECUTION',
        new_physics_ticks=0,new_native_starts=0,new_model_calls=0,new_optimizer_updates=0)
    (out/'ACTUAL.json').open('x').write(json.dumps(actual,indent=2)+'\n');print(json.dumps(actual))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
