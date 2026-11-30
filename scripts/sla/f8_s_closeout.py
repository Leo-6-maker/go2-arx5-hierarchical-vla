"""Close the one approved F8 role using real ledgers and saved cold outputs."""
import argparse,json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,write,ref,sha


def run(root):
    s=root/'V95/F8_S';e=read(s/'HEAD_EVAL_01/ACTUAL.json');counts=[]
    for name in ['HEAD_EVAL_01','END_TO_END_01','END_TO_END_02']:
        p=s/name/'COMPONENT_CALLS.jsonl';rows=[json.loads(x)for x in p.read_text().splitlines()]
        a,b=[sum(x['kind']==k for x in rows)for k in ['START','COMPLETE']]
        assert a==b==(156 if name=='HEAD_EVAL_01'else 12)
        counts.append(dict(name=name,START=a,COMPLETE=b,ledger=ref(p)))
    assert all(not x['all_necessary_pass']for x in e['results'].values())
    transfer=read(s/'HEAD_STATES_01/TRANSFER_ACTUAL.json');assert transfer['job']=='742458.hopper-m-02'
    cold=[]
    for name in ['DIAG00','DIAG06','DIAG12','DIAG18']:
        values=[]
        for repeat in [1,2]:
            with np.load(s/f'END_TO_END_{repeat:02d}/{name}.npz',allow_pickle=False)as f:
                values.append({k:f[k]for k in ['physical_H40','base','x']})
        a,b=values;assert all(np.array_equal(v['physical_H40'][:,:9],v['base'][:,:9])for v in values)
        cold.append(dict(id=name,base_xyz_peak_process_difference_mm=float(1000*abs(a['base'][:,:3]-b['base'][:,:3]).max()),
                         jaw_peak_process_difference_mm=float(40*abs(a['physical_H40'][:,9]-b['physical_H40'][:,9]).max()),
                         actual_command_slot_exact=bool(a['x'][0,-1]==b['x'][0,-1]),own_base_nonjaw_bitwise=True))
    value=dict(status='F8_S_ONE_FACTOR_SCIENTIFIC_NEGATIVE_ROLE_CLOSED180_ALL_COLD_CHECKS_COMPLETE',
        job='742458.hopper-m-02',formal=250,engineering=4,components_START=180,components_COMPLETE=180,
        ledger_counts=counts,cold_process_comparison=cold,profile_preentry_failure=ref(s/'END_TO_END_PROFILE_REPAIR_ACTUAL.json'),
        profile_failure_before_model_zero_component_START=True,live_requests=8,live_complete=8,
        results=e['results'],all_CLOSING_direction_at250=True,old_original_intent_and_retention_gates_not_passed=True,
        native_release_admitted=False,no_automatic_continuation=True,second_F8_factor_not_authorized=True,
        global_new_formal=2500,global_new_engineering=56,historical_engineering=26,
        global_fixed_START=2364,global_fixed_COMPLETE=2362,fixed_cap=5700,formal_cap=7000,
        missing_fixed=dict(legacy_unknown=1,D8_known_prevalidation=1),experience_separate=dict(starts=3,ticks=65803,components=195),
        actual_value_updates=0,actual_RECAP_head_updates=0,actual_F7_safe_exploration_starts=0,
        new_model_calls_in_closeout=0,new_optimizer_updates=0,new_physics_ticks=0,
        A_FAST_A_GATE_not_passed=True,frozen_all_lower_controls=True,source_SHA256=sha(Path(__file__)))
    write(s/'SCOPE_TERMINAL_ACTUAL.json',value)
    print(json.dumps({k:value[k]for k in ['status','global_new_formal','global_fixed_START','global_fixed_COMPLETE','native_release_admitted']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
