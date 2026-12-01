"""Compare native NumPy selector to fixed CPU selector on actual archived inputs."""
import argparse
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v911_study import Inputs
from v911_native_cpu import NativeCase
from v914_live_selector import Selector


def run(root,native_subset=False):
    prior=read(root/'V914/SELECTOR_CPU_02/SELECTOR_ACTUAL.private.json')
    db=Inputs(root);tag='LIVE_NATIVE_QUAL_02'if native_subset else'LIVE_SELECTOR_QUAL_02'
    out=root/'V914'/tag;out.mkdir(mode=0o700);rows=[]
    chosen=[r for r in prior['rows']if r['base']['original_pass']]
    if native_subset:chosen=[r for r in chosen if r['id']in ['ROW_061','ROW_402']]
    for r in chosen:
        ident=r['id']
        # Actual frozen roster carries the original dataset index or G02 key.
        binding=read(root/'V912/PREPARED_01/CORE_BINDING.json')
        roster=read(Path(binding['evaluation_roster']['path']))['rows'];item=next(x for x in roster if x['id']==ident)
        B,n,c=db.values(item['dataset_row']if item['dataset_row']is not None else ident)
        folder=out/(r['arm']+'_'+ident);case=NativeCase(c,n,folder)
        path=folder/'ACTUAL_ARCHIVED_ACTION.npz'
        with path.open('xb')as f:np.savez(f,physical_H40=B,normalized=n)
        inputs=folder/'ACTUAL_ARCHIVED_STATE.npz'
        with inputs.open('xb')as f:np.savez(f,state_eef10=np.asarray(c['state_eef10']))
        case.prepared['metadata']['input']=ref(inputs)
        selector=Selector(prior['models'],r['arm'],case.link.compile_link)
        response=dict(action=ref(path));program,evidence,speed=selector(case.adapter,case.prepared,
            dict(tcp=np.asarray(c['actual_TCP']),native_step=c['native_step']),case.reference,response)
        result=read(folder/'V914_REFERENCE_SELECTION/SELECTION.private.json')
        assert result['selected_d_m']==r['selected_d_m'],(ident,r['arm'],result['selected_d_m'],r['selected_d_m'])
        assert abs(result['selected']['score_mm']-r['selected']['score_mm'])<1e-6
        jaw=np.array([program.preview(k)[0][9]*.044 for k in range(11)])
        assert np.max(np.abs(jaw-np.asarray(r['selected']['compiled']['P11_jaw_0_to_500ms_m'])))<=1e-12
        rows.append(dict(id=ident,arm=r['arm'],selected_d_m=result['selected_d_m'],same_fixed_choice=True,
            same_score_atol_mm=1e-6,same_jaw11=True,actual_two_ACK_ticks=[b['native_step']for b in c['two_boundaries']]))
    assert len(rows)==(4 if native_subset else 256)
    write(out/'ACTUAL.json',dict(passed=True,actual_real_contexts=len(rows)//2,actual_arm_checks=len(rows),rows=rows,
        actual_interpreter=__import__('sys').executable,models=prior['models'],
        only_original_current_inputs_and_predicted_responses=True,source=ref(Path(__file__)),
        no_new_network_or_optimizer_calls=True,physics_ticks=0,original_unknown8_not_fabricated=True,
        native_membership_and_scientific_scope_still_required=True))
    print('V914_LIVE_SELECTOR_REAL_CONTEXTS_IDENTICAL',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--native-subset',action='store_true');a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root,a.native_subset);assert not effects
