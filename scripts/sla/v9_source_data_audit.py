"""Audit current public TRAIN numeric bytes, protocols and pooled V9 statistics.

Native clocks/IO semantics stay separate. SC-VLA is excluded. No model/update.
RGB source readers remain required separately; numeric statistics aren't proof
of camera decoding, a GPU batch or full source admission.
"""
import argparse,gc,hashlib,json,os,time
from collections import Counter
from pathlib import Path
import numpy as np
from m38_gpu_preflight_v1 import pin,read,sha
from scripts.pi0292.durable import write

CATALOGUE='165f388dabc4f6d5ecd147f709c1749ee726daa820a828dc560ef985f936877f'
def run(work,root):
    out=root/'P2_PUBLIC_NUMERIC';out.mkdir(mode=0o700);start=time.monotonic()
    c=read(pin(work/'ARX5-MIX2K-CORE-0608.json',CATALOGUE))
    assert c['episodes_by_domain']==dict(robodojo=499,ville=58,sc_vla=51)and c['independent_source_dev_preserved']
    write(out/'START.json',dict(pid=os.getpid(),code_sha256=sha(Path(__file__)),catalogue_sha256=CATALOGUE))
    results={};records=[];versions=[]
    for role,width,horizon,hz in(('robodojo',14,50,30),('ville',7,40,20)):
        fit_state=[];fit_action=[];seen=set();protected=set();rows=[];old_stats={}
        releases=[v for v in c['versions']if v['domain']==role]
        for release in releases:
            mpath=pin(release['manifest']['path'],release['manifest']['sha256']);m=read(mpath)
            assert(m.get('nominal_frequency_Hz',m.get('native_hz')),m['horizon'])==(hz,horizon)
            assert m.get('target_commands',m.get('target_command'))is False
            if role=='robodojo':assert m['schema']=='SLA_SOURCE_FUTURE_LOGGED_REFERENCE_V1'and m['coordinates']=='SOURCE_ARM_LOCAL_V1'
            else:assert m['label_kind']=='FUTURE_LOGGED_STATE_REFERENCE'
            stat=pin(mpath.parent/m['statistics']['file'],m['statistics']['sha256']);old_stats[release['manifest']['sha256']]=read(stat)
            contract=dict(role=role,manifest=dict(path=str(mpath),sha256=sha(mpath)),old_stats_sha256=sha(stat),
                schema=m['schema'],native_hz=hz,horizon=horizon,dimensions=width,
                label_kind='FUTURE_LOGGED_STATE_REFERENCE_NOT_EXECUTED_GO2_COMMAND',coordinates=m.get('coordinates','SOURCE_ARX5_TCP_SCHEMA'),
                revision=m.get('HF_revision',m.get('revision')),license=m.get('license','REQUIRES_ORIGINAL_RELEASE_LICENSE_RECEIPT'),
                source_camera_mask=m.get('camera_mask',dict(base_0_rgb=True,left_wrist_0_rgb=True,right_wrist_0_rgb=True)))
            versions.append(contract)
            for episode in m['episodes']:
                identity=episode.get('raw_sha256',episode.get('raw_numeric_sha256'))
                if episode['split']!='TRAIN':protected.add(identity);continue
                if role=='robodojo'and not episode['valid']:continue
                assert identity and identity not in seen;seen.add(identity)
                a=episode['arrays'];p=pin(mpath.parent/a['file'],a['sha256'])
                with np.load(p,allow_pickle=False)as z:
                    states=np.asarray(z['state']).copy();actions=np.asarray(z['actions']).copy()
                    assert states.shape==(episode['windows'],width)and actions.shape==(episode['windows'],horizon,width)
                    assert np.isfinite(states).all()and np.isfinite(actions).all()
                    if role=='ville':
                        assert z['mask'].all()and np.allclose(z['future_timestamp']-z['observation_timestamp'][:,None],np.arange(1,horizon+1)/hz,atol=1e-5,rtol=0)
                    fit_state.append(states);fit_action.append(actions.reshape(-1,width))
                ep=dict(role=role,episode=episode.get('id',episode.get('episode')),task=episode.get('task',m.get('task')),
                    version=sha(mpath),identity=identity,windows=episode['windows'],numeric=dict(path=str(p),sha256=a['sha256']))
                rows.append(ep);records.append(ep)
            print('V9_SOURCE_NUMERIC_VERSION',role,len(rows),flush=True)
        assert not seen&protected and len(rows)==(499 if role=='robodojo' else 58)
        stats={}
        for kind,parts in(('state',fit_state),('actions',fit_action)):
            value=np.concatenate(parts);q=np.quantile(value,[.01,.99],axis=0);low,high=q
            assert low.shape==(width,)and np.isfinite(q).all()and(high>=low).all()
            subset=value[np.linspace(0,len(value)-1,min(10000,len(value)),dtype=int)].astype(np.float64)
            normalized=(subset-low)/(high-low+1e-6)*2-1;back=(normalized+1)/2*(high-low+1e-6)+low
            error=float(np.max(np.abs(back-subset)));assert error<1e-8
            stats[kind]=dict(q01=low.tolist(),q99=high.tolist(),samples=len(value),epsilon=1e-6,no_clip=True,
                roundtrip_max_abs=error,fit_split='TRAIN_ONLY',outside_fraction=((value<low)|(value>high)).mean(0).tolist())
            del value;gc.collect()
        write(out/(role.upper()+'_STATISTICS.json'),dict(schema='V9_NATIVE_PROTOCOL_TRAIN_ONLY_UNION_QUANTILES',role=role,
            dimensions=width,native_hz=hz,horizon=horizon,roles=stats,old_version_statistic_hashes={k:hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()for k,v in old_stats.items()},
            label_semantics='FUTURE_RECORDED_SOURCE_REFERENCE_NOT_COMMAND',physical_calibration='PRESERVE_SOURCE_DECLARED_LIMITATIONS'))
        results[role]=dict(episodes=len(rows),windows=sum(r['windows']for r in rows),independent_raw_identities=len(seen),
            protected_metadata_identities=len(protected),TRAIN_protected_overlap=0,stats_sha256=sha(out/(role.upper()+'_STATISTICS.json')),
            native_hz=hz,horizon=horizon,dimensions=width,task_counts=dict(Counter(r['task']for r in rows)))
        del fit_state,fit_action;gc.collect()
    write(out/'EPISODES.json',records);write(out/'PROTOCOLS.json',versions)
    write(out/'ACTUAL.json',dict(status='PREFERRED499_58_CURRENT_TRAIN_NUMERIC_AND_POOLED_STATS_SEALED_RGB_QUALIFICATION_STILL_REQUIRED',
        plan_sha='9df4a3a999890a02ae43fec7292b7f143c1500ef',code_sha256=sha(Path(__file__)),catalogue_sha256=CATALOGUE,
        roles=results,episode_index_sha256=sha(out/'EPISODES.json'),protocols_sha256=sha(out/'PROTOCOLS.json'),SC_VLA_visits=0,
        actual_all_numeric_files_SHA_verified=len(records),all_source_RGB_redecoded=False,all_source_raw_hashes_refreshed=False,
        training_GPU_assembly=False,Hopper_full_crosssite=False,new_model_forwards=0,optimizer_updates=0,wall_seconds=time.monotonic()-start))
    print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
