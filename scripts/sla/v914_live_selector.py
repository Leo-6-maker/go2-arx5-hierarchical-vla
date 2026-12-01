"""C0/C6 causal finite-reference selection before original physical admission."""
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,sha,ref,write
from v914_probe_math import bump,base6,features,forecast


class Selector:
    def __init__(self,model_pin,arm,original):
        assert arm in('P0','P6')and sha(Path(model_pin['path']))==model_pin['sha256']
        with np.load(model_pin['path'])as f:self.models={k:f[k].copy()for k in f.files}
        self.model_pin=model_pin;self.arm=arm;self.original=original

    def __call__(self,adapter,prepared,sample,reference,response):
        from scripts.pi0292.eval_contract import matrix10
        from go2arx5_vla.world_model.mfree_query_diagnostics_v2 import analyze
        from scripts.sla.m38_native_link_v1 import StudentProposalRejected
        action=dict(response['action']);path=Path(action['path']);assert sha(path)==action['sha256']
        with np.load(path)as f:B=f['physical_H40'].copy();normalized=f['normalized'].copy()
        baseline,be,bs=self.original(adapter,prepared,sample,reference,response)
        def summary(program,evidence):
            world=matrix10(np.stack([program.preview(k)[0]for k in range(11)]))
            jaw=np.array([program.preview(k)[0][9]*.044 for k in range(11)])
            index=evidence.get('original_knot_atoms',list(range(40)))
            return world,jaw,float(np.interp(10,index,np.arange(40)))
        world,jaw,advance=summary(baseline,be)
        state=prepared['observation'].values_for(prepared['metadata']['input'])['state_eef10']
        tick=sample['native_step'];current=json.loads((adapter.output/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()[-1])
        six=base6(current,tick)if self.arm=='P6'else np.zeros(6)
        actual=np.asarray(sample['tcp']);frame=np.asarray(adapter.spec['policy_from_world']);previous=prepared['previous_reference']['width_m']
        folder=Path(prepared['metadata']['input']['path']).parent/'V914_REFERENCE_SELECTION';folder.mkdir(mode=0o700)
        active=bool(actual[2,3]<=reference[2,3]-.002 and jaw.min()>=.038 and np.ptp(jaw)<=.001)
        def predictions(w):
            records=[];sq=[]
            for h in [150,500]:
                result=forecast(self.models,self.arm,h,features(actual,float(state[9])*.044,previous,w[h//50],six))
                future=actual[:3,3]+np.asarray(result['predicted_delta_TCP_world_m']);sq.append(float(np.sum((future-world[h//50,:3,3])**2)))
                records.append(dict(horizon_ms=h,**result))
            return records,float(1000*np.sqrt(np.mean(sq)))
        pred,score=predictions(world)
        rows=[dict(d_m=0.,status='PASS',original_pass=True,raw_pass=analyze(B,state,frame,reference)['original_full_H40_pass'],
            score_mm=score,predictions=pred,prediction_support=all(x['in_support']for x in pred),jaw11=True,
            source_progress_preserved=True,raw_jaw_bitwise=True,source_advance_atoms=advance)]
        variants={0.:(baseline,be,bs,action)}
        for d in [.0025,.005]:
            value=B.copy();value[:,:3]+=np.c_[np.zeros(40),np.zeros(40),d*bump()]@frame[:3,:3].T
            assert np.array_equal(value[:,3:],B[:,3:])
            target=folder/f'RAW_{int(d*10000):03d}.npz'
            with target.open('xb')as f:np.savez(f,physical_H40=value,normalized=normalized)
            r=dict(d_m=d,status='REJECT',original_pass=False,raw_pass=analyze(value,state,frame,reference)['original_full_H40_pass'])
            try:
                program,evidence,speed=self.original(adapter,prepared,sample,reference,dict(response,action=ref(target)))
                program.validate_envelope();w,j,a=summary(program,evidence);p,s=predictions(w)
                difference=float(np.abs(j-jaw).max())
                r.update(status='PASS',original_pass=True,predictions=p,score_mm=s,
                    prediction_support=all(x['in_support']for x in p)and rows[0]['prediction_support'],
                    jaw11=difference<=1e-12,jaw_delta_m=difference,raw_jaw_bitwise=np.array_equal(value[:,9],B[:,9]),
                    source_progress_preserved=a>=advance-1e-12,source_advance_atoms=a)
                variants[d]=(program,evidence,speed,ref(target))
            except StudentProposalRejected as error:r['refusal']=str(error)
            rows.append(r)
        legal=[r for r in rows[1:]if active and r['original_pass']and r['raw_pass']and r['prediction_support']and r['jaw11']
               and r['raw_jaw_bitwise']and r['source_progress_preserved']and score-r['score_mm']>=.5]
        chosen=min(legal,key=lambda r:(r['score_mm'],r['d_m']))if legal else rows[0]
        program,evidence,speed,converted=variants[chosen['d_m']]
        write(folder/'SELECTION.private.json',dict(arm=self.arm,models=self.model_pin,active=active,base6=six.tolist(),
            actual_native_step=tick,raw_B0_action=action,converted_action=converted,selected_d_m=chosen['d_m'],
            candidates=rows,selected=chosen,labels_or_GT_phase_read=False,no_future_ACK_read=True,
            raw_to_compiled_conversion_before_original_install=True,source=ref(Path(__file__))))
        # The original neural return remains archived; QUERY_ACTUAL must name
        # the actual converted packet associated with the installed program.
        response['action']=converted
        return program,dict(evidence,v914_arm=self.arm,v914_selected_d_m=chosen['d_m'],v914_raw_B0_action=action),speed
