"""Three predeclared same-endpoint cache recomputations within the R1 cap."""
from pathlib import Path
import sys
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from v911_study import write


def run(root):
    import jax
    jax.config.update('jax_enable_x64',True);assert jax.default_backend()=='cpu'
    from v97_pose_math import head_logits
    from v912_r1_math import decode
    from v912_evaluate import call,events
    from v911_native_cpu import NativeCase
    from v911_motion import residual,apply,ALPHAS,JAW_ATOL_M,select
    from scripts.pi0292.eval_contract import matrix10
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json');out=root/'V912/CACHE_AUDIT_01';assert not out.exists();out.mkdir(mode=0o700)
    ids=['ROW_029','ROW_402','G02_0020'];roster=read(pinned(b['evaluation_roster']));contexts=read(pinned(b['contexts']))
    before=sum(x['kind']=='START'for x in events(root));assert before==288 and before+3<=432
    write(out/'INTENT.json',dict(purpose='V912 section2 independent full-composite/cache recomputation; same original inputs and endpoint100',
        ids=ids,step=100,maximum_new_R1_head_calls=3,prior_R1_START=before,R1_START_cap_unchanged=432,
        actual_gate100_already_failed_no_use_to_select_or_rescue_endpoint=True,
        same_weights_no_optimizer_or_new_source_or_physics=True,source_SHA256=sha(Path(__file__))))
    with np.load(root/'V912/EVAL_STEP0100/PARAMETERS.npz')as f:parameters={k:jax.device_put(f[k])for k in f.files}
    with np.load(pinned(b['evaluation_cache']))as f:cache={k:f[k].copy()for k in f.files}
    with np.load(pinned(b['dataset']))as f:target=f['target_position'].copy();mask=f['original_mask'].copy()
    original=read(root/'V912/EVAL_STEP0100/NATIVE_CPU/ACTUAL.private.json');lookup={r['id']:r for r in original['rows']}
    result=[]
    for ident in ids:
        i=next(i for i,r in enumerate(roster['rows'])if r['id']==ident);r=roster['rows'][i];B=cache['base'][i]
        z=np.asarray(call(root,100,ident,'R1_INDEPENDENT_CACHED_COMPONENT',lambda:head_logits(parameters,jax.device_put(cache['x'][i:i+1]))))[0]
        value=decode(B,z)
        with np.load(root/f'V912/EVAL_STEP0100/{ident}.npz')as f:fresh={k:f[k].copy()for k in f.files}
        case=NativeCase(contexts[ident],cache['normalized'][i],out/ident);base=case.compile(B);delta=residual(B,value,matrix10);grid=[]
        for alpha in ALPHAS:
            v=apply(B,delta,alpha,matrix10);g=case.compile(v);g['alpha']=alpha
            g['jaw_isolated']=bool(g['original_pass']and np.max(np.abs(np.asarray(g['P11_jaw_0_to_500ms_m'])-base['P11_jaw_0_to_500ms_m']))<=JAW_ATOL_M)
            grid.append(g)
        selected=select(grid)
        item=dict(id=ident,independent_cached_alpha=selected['alpha']if selected else None,
            original_full_alpha=lookup[ident]['selected_alpha'],
            full_vs_cached_B0_raw_P10_max_position_delta_mm=float(1000*np.linalg.norm(fresh['base_B0'][:10,:3]-B[:10,:3],axis=1).max()),
            full_vs_cached_R1_logits_max_difference=float(np.abs(fresh['logits']-z).max()),
            full_vs_cached_R1_raw_P10_max_position_delta_mm=float(1000*np.linalg.norm(fresh['physical_H40'][:10,:3]-value[:10,:3],axis=1).max()))
        if r['dataset_row']is not None:
            row=r['dataset_row'];valid=mask[row,:10]
            sq=np.linalg.norm(np.asarray(selected['P10_policy_intent'])[:,:3,3]-target[row,:10],axis=1)**2
            item['independent_cached_P10_position_squared_norm_m2']=sq[valid].tolist()
        result.append(item)
    score=read(root/'V912/EVAL_STEP0100/SCORE_V02_ACTUAL.json');main=[r for r in score['rows']if r['scope']=='G01_EXPOSED12']
    replacement=next(r for r in result if r['id']=='ROW_402')['independent_cached_P10_position_squared_norm_m2']
    sq=[v for r in main for v in(replacement if r['id']=='ROW_402'else r['selected_position_squared_norm_m2'])]
    failed=set(read(root/'V912/R1_STEP0100_GATE_ACTUAL.json')['new_raw_F1_failures'])
    regenerated={r['actor_id']for r in roster['rows']if r['id']in ids and r['actor_id']}
    write(out/'ACTUAL.json',dict(schema='V912_SAME_ENDPOINT_CACHE_COMPONENT_RECOMPUTATION_ACTUAL',rows=result,
        G01_all_cached_counterfactual_RMS_mm=float(1000*np.sqrt(np.mean(sq))),
        G01_registered_primary_RMS_mm=score['populations']['G01_EXPOSED12']['compiled_RMS_mm'],
        main_primary_and_gate_not_replaced=True,F1_gate_failure_ids_intersect_recomputed_slots=sorted(failed&regenerated),
        actual_new_R1_component_calls=3,actual_new_Control_prefix_or_F7B_calls=0,prior_START=before,final_START=before+3,
        no_new_optimizer_updates=True,no_physics=True))
    print('R1_CACHE_AUDIT_COMPLETE',result,'G01_cached_RMS',float(1000*np.sqrt(np.mean(sq))),flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]);from v97_d9_native_entry import entry
    entry().bind_native(read(root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(root);assert not effects
