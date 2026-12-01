"""Original native L1 replay of local bump endpoints on closed real trajectories.

This decomposes reference changes conditional on observed states. It never
predicts the physical trajectory of an unexecuted alternative closed loop.
"""
import argparse
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v94_r4_experience_entry_repair import historical_ref
from v914_f1_native import entry
from v911_native_cpu import NativeCase,g02_context,pose7


def run(root):
    stage=root/'V914/F1_ONLY_TECH02_RESOURCE_SHARED50_01'
    assert(stage/'STAGE_CLOSE_ACTUAL.json').exists()
    out=root/'V914/BUMP_REPLANNING_AUDIT_02';out.mkdir(mode=0o700)
    write(out/'PRESPEC.json',dict(source=ref(Path(__file__)),stage=ref(stage/'STAGE_CLOSE_ACTUAL.json'),
        population='ALL120_QUERIES_EACH_C6_C0; original missing query0 pastACK retained',
        compile_population='ALL_NONZERO_SELECTIONS_WITH_ORIGINAL_REAL_TWO_PAST_ACKS',
        comparisons='SAME_OBSERVED_STATE_BASELINE_AND_SELECTED_REFERENCE_ENDPOINTS',
        original_native_interpreter=True,no_new_neural_calls_no_fit_no_World_no_integration=True,
        no_counterfactual_physical_trajectory_claim=True,no_new_candidate_or_control_factor=True))
    m=entry();_,_,template=historical_ref();m.bind_native(template)
    summaries=[]
    for name in ['V914_F1_TECH02_C6','V914_F1_TECH02_C0']:
        case=stage/name;assert read(case/'control/LEASE.json')['status']=='CLOSED'
        rows=[];runtime_nonzero=[]
        for folder in sorted((case/'native-01/g7-queries').iterdir()):
            q=int(folder.name);selection=read(folder/'V914_REFERENCE_SELECTION/SELECTION.private.json')
            if selection['selected_d_m']!=0:
                runtime_nonzero.append(dict(query=q,source_advance_atoms=selection['selected']['source_advance_atoms']))
            actual=read(folder/'QUERY_ACTUAL.private.json');atoms=actual['confirmed_intervals']
            if q==0 or len(atoms)!=10:
                rows.append(dict(query=q,status='UNKNOWN_ORIGINAL_PAST_ACK_OR_INCOMPLETE_P10',d_m=selection['selected_d_m']));continue
            with np.load(folder/'INPUT.npz')as f:start=f['accepted_reference_TCP'].copy()
            end=pose7(atoms[-1]['accepted_boundary']['accepted_pose7'])
            row=dict(query=q,d_m=selection['selected_d_m'],status='PASS',actual_reference_increment_m=(end[:3,3]-start[:3,3]).tolist())
            if selection['selected_d_m']==0:
                row.update(baseline_reference_increment_m=row['actual_reference_increment_m'],local_candidate_endpoint_delta_m=[0.,0.,0.],
                    selected_replay_needed=False)
                rows.append(row);continue
            Bpath=Path(selection['raw_B0_action']['path']);Cpath=Path(selection['converted_action']['path'])
            assert ref(Bpath)==selection['raw_B0_action']and ref(Cpath)==selection['converted_action']
            with np.load(Bpath)as f:B=f['physical_H40'].copy();normal=f['normalized'].copy()
            with np.load(Cpath)as f:C=f['physical_H40'].copy()
            context=g02_context(root,dict(case=str(case),query=q))
            work=out/(name+f'_q{q:04d}');compiler=NativeCase(context,normal,work);original=compiler.link.compile_link;box={}
            def capture(*a,**kw):
                program,evidence,speed=original(*a,**kw);box.update(program=program,evidence=evidence)
                return program,evidence,speed
            compiler.link.compile_link=capture
            try:
                baseline=compiler.compile(B);assert baseline['original_pass'];base_end=compiler.matrix10(box['program'].preview(10)[0])
                selected=compiler.compile(C);assert selected['original_pass'];selected_end=compiler.matrix10(box['program'].preview(10)[0])
                evidence=box['evidence'];indices=evidence.get('original_knot_atoms',list(range(40)))
            finally:compiler.link.compile_link=original
            error=float(np.abs(selected_end[:3,3]-end[:3,3]).max())
            if error>1e-7:
                row.update(status='UNKNOWN_SELECTED_REPLAY_POSITION_MISMATCH',
                    actual_ACK_endpoint_replay_max_error_m=error,
                    observed_source_advance_atoms=selection['selected']['source_advance_atoms'],
                    original_threshold_m=1e-7,no_threshold_relaxation=True)
                rows.append(row);continue
            row.update(baseline_reference_increment_m=(base_end[:3,3]-start[:3,3]).tolist(),
                local_candidate_endpoint_delta_m=(selected_end[:3,3]-base_end[:3,3]).tolist(),
                actual_ACK_endpoint_replay_max_error_m=error,baseline_and_selected_original_L1_pass=True,
                source_advance_atoms_at500ms=selected['source_advance_atoms_at_500ms'],
                raw_bump_return_knot=20,compiled_bump_return_atom=float(indices[20]),
                bump_return_not_consumed_in_own_P10=bool(float(indices[20])>10),
                raw_rotation_and_jaw_bitwise=bool(np.array_equal(B[:,3:],C[:,3:])),selected_replay_needed=True)
            rows.append(row)
        valid=[x for x in rows if x['status']=='PASS'];nonzero=[x for x in valid if x['d_m']!=0]
        observed=np.sum([x['actual_reference_increment_m']for x in valid],axis=0)
        baseline=np.sum([x['baseline_reference_increment_m']for x in valid],axis=0)
        local=np.sum([x['local_candidate_endpoint_delta_m']for x in valid],axis=0)
        summaries.append(dict(case=name,queries=len(rows),qualified_reference_decomposition_queries=len(valid),
            missing_queries=[x['query']for x in rows if x['status']!='PASS'],nonzero_replayed=len(nonzero),
            sum_observed_reference_increment_mm=(1000*observed).tolist(),
            sum_same_state_baseline_increment_mm=(1000*baseline).tolist(),
            sum_local_candidate_endpoint_delta_mm=(1000*local).tolist(),
            decomposition_max_error_m=float(np.abs(observed-baseline-local).max()),
            nonzero_bump_returns_not_consumed=sum(x['bump_return_not_consumed_in_own_P10']for x in nonzero),
            runtime_nonzero_queries=len(runtime_nonzero),
            runtime_nonzero_return_raw_knot20_not_reached=sum(x['source_advance_atoms']<20 for x in runtime_nonzero),
            runtime_nonzero_source_advance_range=[min(x['source_advance_atoms']for x in runtime_nonzero),max(x['source_advance_atoms']for x in runtime_nonzero)]if runtime_nonzero else None,
            max_actual_ACK_endpoint_replay_error_m=max((x['actual_ACK_endpoint_replay_max_error_m']for x in nonzero),default=None),
            rows=rows))
    write(out/'ACTUAL.json',dict(source=ref(Path(__file__)),prespec=ref(out/'PRESPEC.json'),cases=summaries,
        same_state_reference_decomposition_not_closed_loop_causal_effect=True,
        future_suffix_is_CPU_plan_only_not_consumed_or_expert_labels=True,
        new_neural_calls=0,new_optimizer_updates=0,new_Worlds=0,new_physics_ticks=0))
    print('REAL_NATIVE_LOCAL_BUMP_REPLANNING_AUDIT_COMPLETE',[(x['case'],x['nonzero_replayed'],x['sum_local_candidate_endpoint_delta_mm'])for x in summaries],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
