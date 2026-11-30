"""Audit reference expiry vs jaw expiry vs bounded clock, no native launch."""
import argparse,ast,json,math
from pathlib import Path
from v91_runtime_audit import sha,write


def run(root):
    from go2arx5_vla.world_model.target_reference import require_live_window,deadline
    source=root/'GQ/STOP_NATIVE_OVERLAY_04/source'
    receiver=source/'scripts/pi0294/native_receiver.py';tree=ast.parse(receiver.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='reference_expired')
    namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(receiver),'exec'),namespace)
    reference_expired=namespace['reference_expired']
    assert not reference_expired(None,12.)and not reference_expired(12.4,None)
    assert not reference_expired(12.4,12.398)and reference_expired(12.4,12.4)
    checks=0;accepted=0;rejected=0;min_margin=math.inf;counterexamples=[]
    examples=[]
    for tick in range(0,251):
        age=tick*.002
        for atoms in range(1,11):
            ticks=25*atoms;clock=12.+age;expected=clock+ticks*.002<deadline(12.)-1e-10
            try:r=require_live_window(12.,clock,ticks)
            except ValueError:
                rejected+=1
                if expected:counterexamples.append(dict(age=age,ticks=ticks,unexpected='REJECT'))
            else:
                accepted+=1;min_margin=min(min_margin,r['expiry_margin_s'])
                if not expected or reference_expired(deadline(12.),r['native_end_s']):counterexamples.append(dict(age=age,ticks=ticks,unexpected='ACCEPT'))
            checks+=1
    assert not counterexamples
    for age in (0.,.025,.1,.3,.35):
        row=dict(source_age_s=age,safe_atoms=[])
        for atoms in range(1,9):
            try:require_live_window(12.,12.+age,25*atoms);row['safe_atoms'].append(atoms)
            except ValueError:pass
        examples.append(row)
    try:require_live_window(12.,12.3,1)
    except ValueError as exc:assert str(exc)=='ACTUAL_SOURCE_AND_COMPLETE_RELATIVE_ATOMS_REQUIRED'
    else:raise AssertionError('ORIGINAL_COMPLETE_ATOM_GATE_MISSING')
    hold=[n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='hold']
    assert len(hold)==1
    hold_text=ast.get_source_segment(receiver.read_text(),hold[0])
    assert "msg.data='HOLD'"in hold_text and "ORIGINAL_NATIVE_HOLD"in hold_text
    assert not any(x in hold_text for x in ('SIGINT','killpg','mj_step','step_quota','STOP'))
    output=root/'GQ/GQ_REFERENCE_EXPIRY_CPU_ACTUAL.json';assert not output.exists()
    write(output,dict(status='ORIGINAL_COMPLETE_ATOM_REFERENCE_TTL_ADMISSION_CPU_GRID_PASS_NOT_NATIVE_EXPIRY_QUALIFICATION',
        original_receiver_source_SHA256=sha(receiver),reference_expired_function_AST_SHA256=__import__('hashlib').sha256(ast.dump(fn).encode()).hexdigest(),
        original_target_reference_source_SHA256=sha(Path(__import__('go2arx5_vla.world_model.target_reference',fromlist=['x']).__file__)),
        checks=checks,accepted=accepted,rejected=rejected,minimum_accepted_expiry_margin_s=min_margin,
        accepted_normal_clock_window_never_reaches_reference_expiry=True,examples=examples,
        original_one_tick_request_still_rejected=True,
        receiver_expiry_action='ORIGINAL_NATIVE_HOLD; NOT_AN_INTEGRATOR_STOP_PRIMITIVE',
        valid_jaw_expiry_action='BOUND_DRIVER_HOLDS_INTERNAL_TARGET; NOT_SAME_AS_INVALID_PACKET_STOP',
        bounded_paused_clock_implication='NORMAL_LEGAL_GRANTS_END_BEFORE_TTL; NO_FURTHER_INTEGRATION_WITHOUT_FRESH_AUTHORIZED_GRANT',
        caveat='SOURCE_PROPERTY_ONLY; NOT_PROOF_OF_ALL_NATIVE_DISPATCH_ROUTES_OR_ASYNCHRONOUS_CLOCK_EXPIRY',
        deliberate_whole_reference_expiry_native_fault='NOT_TESTED; REQUIRES_ITS_OWN_CAUSAL_CLOCK_CONTRACT_AND_SCOPE',
        bad_packet_native_STOP_remains_separate=True,no_TTL_or_clock_or_driver_change=True,
        new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(checks=checks,accepted=accepted,rejected=rejected,accepted_crosses_TTL=0,
        expiry_native_action='HOLD_NOT_INTEGRATOR_STOP',native_qualified=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
