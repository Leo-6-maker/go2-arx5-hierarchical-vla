"""Replay all98 targets with fresh V9 statistics against actual old commands.

No new simulation/model/optimizer. Original failure denominators are retained.
Early suffixes use tiny label-only temporary archives for the unchanged case
replay function; original RGB stays in its already-read immutable shards.
"""
import argparse,json,tarfile,time
from pathlib import Path
import numpy as np
from m38_gpu_preflight_v1 import pin,read,sha
from scripts.pi0292.durable import write

INDEX='9d9396b503064b9fc94646db1e38c0c3a3ca1a1a24b254310644bd21fca43f56'
EARLY=(('v7-d1-early-native-cold-20261128-01','34e4d7432c4372e3eb8d4ff6b8cf4757c99c409f732d2c848cef7ad117f5a029','V7-D1-EARLY-NATIVE-01'),
 ('v7-d1-early-second-red-cold-20261128-01','697a31cc889ec6f48e31ede16f25bd94936ffcb26d281bc72d42dcd58fb8e51a','V7-D1-EARLY-NATIVE-03'))

def run(work,root,prior_path):
    import v7_physical_label_replay as replay
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    out=root/'P2_FULL98_PHYSICAL_REPLAY';out.mkdir(mode=0o700);start=time.monotonic()
    prior=read(prior_path);assert prior['status']=='FULL_96_PHYSICAL_LABEL_REPLAY_PASS'and len(prior['episodes'])==96
    assert sha(Path(replay.__file__))==prior['case_replay_script_sha256']
    package=Path('/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/slago2-embodiment-a93-r3-hub-20261127-01')
    index=read(pin(package/'index.json',INDEX))
    stats_path=root/'P2_TARGET_NUMERIC_RECOVERY/STATISTICS.json';proof=read(root/'P2_TARGET_NUMERIC_RECOVERY/ACTUAL.json')
    s=read(pin(stats_path,proof['statistics_sha256']))['roles']['actions'];q=Quantiles(s['q01'],s['q99'])
    write(out/'START.json',dict(prior_full96_receipt_sha256=sha(prior_path),case_code_sha256=sha(Path(replay.__file__)),
        new_stats_sha256=sha(stats_path),optimizer_updates=0,physics_ticks=0))
    cases=[];old_by_name={r['episode']:r for r in prior['episodes']}
    for ep in index['episodes']:
        previous=old_by_name[ep['episode']];case=Path(previous['canonical_original_case'])
        pin(case/'RESULT.private.json',previous['result_sha256']);cases.append((case,ep,package))
    project=root.parent;label_only=out/'EARLY_LABEL_ONLY';label_only.mkdir(mode=0o700)
    for folder,manifest_sha,native in EARLY:
        cold=project/folder;manifest=read(pin(cold/'MANIFEST.json',manifest_sha));ep,=manifest['episodes']
        label=pin(cold/ep['labels']['file'],ep['labels']['sha256']);tar=label_only/(ep['id']+'.tar')
        with tarfile.open(tar,'x')as bundle:bundle.add(label,arcname='labels.npz',recursive=False)
        record=dict(episode=ep['id'],windows=ep['windows'],T_policy_from_mount=ep['T_policy_from_mount'],path=tar.name,archive_sha256=sha(tar))
        case=work/native/ep['id'];pin(case/'RESULT.private.json',ep['native_result_sha256']);cases.append((case,record,label_only))
    assert len(cases)==98 and len({ep['episode']for _,ep,_ in cases})==98
    rows=[];errors=[]
    for i,(case,ep,pack)in enumerate(cases):
        try:
            value=replay.replay_case(case,ep,pack,q)
            assert np.all(np.asarray(value['max_position_mm_SO3_deg_width_mm'])<=[.001,.001,.01])
            assert value['action_boundary_clock_error_s']<1e-8
            write(out/f'{i:03d}_EPISODE.json',value);rows.append(value)
            print('V9_FULL_PHYSICAL_REPLAY',len(rows),98,ep['episode'],flush=True)
        except Exception as e:
            failure=dict(episode=ep['episode'],type=type(e).__name__,message=str(e));errors.append(failure)
            write(out/f'{i:03d}_FAILURE.json',failure)
    successful=len(rows)==98 and not errors
    value=dict(status='FULL98_V9_STATS_REAL_COMMAND_REPLAY_PASS'if successful else'FULL98_REPLAY_INCOMPLETE_OR_FAILED',
        plan_sha='9df4a3a999890a02ae43fec7292b7f143c1500ef',code_sha256=sha(Path(__file__)),
        prior_full96_sha256=sha(prior_path),new_statistics_sha256=sha(stats_path),episodes=rows,errors=errors,
        completed_episodes=len(rows),windows=sum(r['windows']for r in rows),support_points=sum(r['valid_action_points']for r in rows),
        p10_points=sum(r['p10_points']for r in rows),maximum_residual_mm_deg_mm=np.max([r['max_position_mm_SO3_deg_width_mm']for r in rows],axis=0).tolist()if rows else None,
        inverse_transport_label_updates=0,model_forwards=0,optimizer_updates=0,physics_ticks=0,wall_seconds=time.monotonic()-start)
    if successful:assert value['windows']==8245 and value['support_points']==323920
    write(out/'ACTUAL.json',value);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in('work','root','prior_path'):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
