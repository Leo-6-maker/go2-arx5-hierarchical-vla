"""Native NumPy port compared to pinned source math on real archived boundaries."""
import argparse
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v914_probe_math import base6,features,forecast,bump


def run(root):
    from v913_base6 import from_record
    from v914_selector import Models,features as original_features
    binding=read(root/'V912/PREPARED_01/CORE_BINDING.json');contexts=read(Path(binding['contexts']['path']))
    original=read(root/'V914/SELECTOR_CPU_02/SELECTOR_ACTUAL.private.json');models=Models(Path(original['models']['path']))
    a=models.a;rows=[];n=0
    for ident,c in contexts.items():
        current=next((s for s in c['two_samples']if s['native_end_step']==c['native_step']),None)
        if current is None:continue
        six=base6(current,c['native_step']);old=from_record(current,c['native_step'])
        assert np.allclose(six,old,rtol=0,atol=1e-12)
        for delta in[-25,25]:
            try:base6(current,c['native_step']+delta)
            except ValueError:pass
            else:raise AssertionError('NONCURRENT_TICK_ADMITTED')
        item=next(r for r in original['rows']if r['id']==ident and r['arm']=='P0')
        if not item['base']['original_pass']:continue
        compiled=item['base'];actual=np.asarray(c['actual_TCP']);world=np.asarray(compiled['P11_world'])
        for arm in ['P0','P6']:
            extension=np.zeros(6)if arm=='P0'else six
            for h in [150,500]:
                x=features(actual,c['state_eef10'][9]*.044,c['previous_reference']['width_m'],world[h//50],extension)
                y=original_features(c,compiled,extension,h);assert np.allclose(x,y,atol=1e-10,rtol=0)
                p=forecast(a,arm,h,x);pred,dist,support=models.forecast(arm,h,y)
                assert np.allclose(p['predicted_delta_TCP_world_m'],pred,atol=1e-10,rtol=0)
                assert abs(p['NN_distance']-dist)<1e-8 and p['in_support']==support;n+=1
        rows.append(ident)
    assert len(rows)==128 and n==512
    assert np.array_equal(bump()[21:],np.zeros(19))and bump()[0]==0 and bump()[10]==1 and bump()[20]==0
    # Native interpreter must import the whole new episode before any World.
    import subprocess,sys,os
    native='/var/cache/users/liuyu-nfs/Projects/go2-arx5/PI0290/runtime/venv/bin/python'
    p=subprocess.run([native,'-B','-c','import v914_probe_episode; import scipy'],capture_output=True,text=True)
    # Confirm native episode import precedes the deliberate absence-of-SciPy probe.
    assert p.returncode!=0 and "No module named 'scipy'"in p.stderr and 'v914_probe_episode.py'not in p.stderr
    write(root/'V914/D1_04/PORT_CPU_ACTUAL.json',dict(passed=True,known_contexts=len(rows),matched_forecasts=n,
        current_base6_tolerance=1e-12,feature_and_prediction_tolerance=1e-10,NN_tolerance=1e-8,
        NumPy_native_episode_imported_without_SciPy=True,models=original['models'],source=ref(Path(__file__)),
        same_original_feature_units_frames_and_same_pause_tick=True,new_model_calls=0,physics_ticks=0,
        original_four_case_native_membership=ref(root/'V914/D1_04/PREPARED_ENTRY.json')))
    print('V914_D1_REAL128_BOUNDARIES_512_MATCHED_PORT_FORECASTS_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
