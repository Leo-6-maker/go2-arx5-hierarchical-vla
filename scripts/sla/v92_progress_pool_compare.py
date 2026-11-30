"""Compare the two controlled cold fractions and preserved historical witness."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write


def compare(a,b):
    from scipy.spatial.transform import Rotation
    from scripts.pi0292.eval_contract import matrix10
    x,y=a['physical_H40'],b['physical_H40'];ta,tb=matrix10(x),matrix10(y)
    xyz=float(np.linalg.norm(ta[:,:3,3]-tb[:,:3,3],axis=1).max())
    angle=float(np.rad2deg(Rotation.from_matrix(ta[:,:3,:3]@np.swapaxes(tb[:,:3,:3],-1,-2)).magnitude()).max())
    jaw=float(.040*np.max(abs(x[:,9]-y[:,9])))
    return dict(TCP_max_m=xyz,SO3_max_deg=angle,jaw_max_m=jaw,
        normalized_max_abs=float(np.max(abs(a['normalized']-b['normalized']))),
        normalized_bitwise_equal=np.array_equal(a['normalized'],b['normalized']),original_physical_parity=xyz<=.0001 and angle<=.1 and jaw<=.00005)


def run(root):
    paths=dict(FIRST60=root/'F5_SHARED_RESOURCE_PROBE_01/OUTPUT.npz',NEW75=root/'F5_POOL_DIAGNOSTIC_75_01/OUTPUT.npz',
        NEW60=root/'F5_POOL_DIAGNOSTIC_60_01/OUTPUT.npz',HISTORICAL=root/'F4_CONTROL_DIAG_STEP0250_03/DIAG06.npz')
    values={}
    for k,p in paths.items():
        with np.load(p,allow_pickle=False)as f:values[k]={n:f[n]for n in ('normalized','physical_H40')}
    pairs={f'{a}_vs_{b}':compare(values[a],values[b])for a,b in [('FIRST60','NEW60'),('NEW75','NEW60'),('NEW75','HISTORICAL'),('NEW60','HISTORICAL')]}
    assertions=dict(dot60_repeat_matches=pairs['FIRST60_vs_NEW60']['original_physical_parity'],
        dot75_and_dot60_match=pairs['NEW75_vs_NEW60']['original_physical_parity'])
    receipts={k:json.loads((root/f'F5_POOL_DIAGNOSTIC_{k}_01/ACTUAL.json').read_bytes())for k in ('75','60')}
    gpu_peak=max(v['memory']['peak_bytes_in_use']for v in receipts.values());rss_peak=max(v['peak_RSS_bytes']for v in receipts.values())
    memory=gpu_peak<20610813132 and rss_peak<20*1024**3
    history=pairs['NEW75_vs_HISTORICAL']['original_physical_parity']and pairs['NEW60_vs_HISTORICAL']['original_physical_parity']
    passed=all(assertions.values())and memory
    out=root/'F5_POOL_CONTROLLED_COMPARISON_ACTUAL.json';assert not out.exists()
    write(out,dict(status='CURRENT_COLD_DOT60_DOT75_RESOURCE_AND_MATCH_PASS'if passed else'CURRENT_POOL_DIAGNOSTIC_UNRESOLVED_NO_ADMISSION',
        pairs=pairs,checks=assertions,measured_GPU_peak_bytes=gpu_peak,measured_RSS_peak_bytes=rss_peak,
        shared_resource_profile_qualified=passed,historical_reference_physical_parity=history,
        original_historical_failure_preserved=True,
        controlled_implication='POOL_FRACTION_NOT_SUPPORTED_AS_CAUSE_OF_HISTORICAL_DIFFERENCE'if passed and not history else'REFER_TO_PAIR_VALUES',
        historical_panel_reuse_for_strict_new_comparison_allowed=history,
        required_if_history_not_equal='RERUN_OLD_CONTROL_AND_R4_WITH_SAME_CURRENT_PROFILE_IN_SEPARATE_PREDECLARED_BASELINE_PANEL; NO_RETRAIN',
        single_known_observation_not_all_inputs_numeric_equivalence=True,
        actual_new_calls_in_this_comparison=0,total_three_known_probe_calls=3,optimizer_updates=0,physics_ticks=0,
        source_SHA256=sha(Path(__file__)),output_members={k:dict(path=str(p),SHA256=sha(p))for k,p in paths.items()}))
    print(json.dumps(dict(status='PASS'if passed else'UNRESOLVED',historical_parity=history,pairs=pairs)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
