"""Fixed execution-response selector. No labels, phase, object truth or inference."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from v911_native_cpu import NativeCase
from v913_base6 import from_record
from v914_response import predict


def shape():
    t=np.arange(40)*.05;u=np.where(t<=.5,2*t,2*(1-t));u=np.clip(u,0,1)
    return np.where(t<=1,3*u*u-2*u*u*u,0.)


class ResponseCase(NativeCase):
    def compile(self,value,trace=False):
        original=self.link.compile_link;box={}
        def capture(*a,**kw):
            program,evidence,margin=original(*a,**kw);box['program']=program;return program,evidence,margin
        self.link.compile_link=capture
        try:r=super().compile(value,trace)
        finally:self.link.compile_link=original
        if r['original_pass']:
            r['P11_world']=self.matrix10(np.stack([box['program'].preview(k)[0]for k in range(11)])).tolist()
        return r


def candidate(B,d,frame):
    if d==0:return B.copy()
    result=B.copy();world=np.zeros((40,3));world[:,2]=d*shape()
    result[:,:3]+=world@np.asarray(frame)[:3,:3].T
    assert np.array_equal(result[:,3:],B[:,3:])
    return result


class Models:
    def __init__(self,path):
        with np.load(path)as f:self.a={k:f[k].copy()for k in f.files}
        self.models={};self.tree={}
        for arm in ['P0','P6']:
            for h in [150,500]:
                self.models[arm,h]={k:self.a[f'{arm}_{h}_{k}']for k in ['mean','scale','coef']}
                self.tree[arm,h]=cKDTree(self.a[f'{arm}_{h}_train_z'])
    def forecast(self,arm,h,x):
        m=self.models[arm,h];x=np.asarray(x,float)[None]
        z=(x-m['mean'])/m['scale'];distance=float(self.tree[arm,h].query(z,k=1)[0][0])
        return predict(m,x)[0],distance,bool(distance<=float(self.a[f'{arm}_{h}_NN95']))


def features(c,compiled,base6,h):
    from v98_wme_task_predict import pose_delta
    actual=np.asarray(c['actual_TCP']);current=np.r_[actual[:3,3],Rotation.from_matrix(actual[:3,:3]).as_rotvec()]
    command=np.asarray(compiled['P11_world'])[h//50]
    previous=float(c['previous_reference']['width_m']);measured=float(c['state_eef10'][9])*.044
    return np.r_[current,measured,pose_delta(actual,command),previous,base6]


def select_response(case,B,normalized,c,models,arm):
    from v913_cpu import envelope
    base=case.compile(B);results=[];values={0.:B.copy()}
    if not base['original_pass']:return None,dict(status=base['status'],reason='ORIGINAL_B0_REFUSAL_OR_UNKNOWN',candidates=[],base=base)
    actual=np.asarray(c['actual_TCP']);reference=case.reference;jaw=np.asarray(base['P11_jaw_0_to_500ms_m'])
    active=bool(actual[2,3]<=reference[2,3]-.002 and jaw.min()>=.038 and np.ptp(jaw)<=.001)
    sample=next(s for s in c['two_samples']if s['native_end_step']==c['native_step'])
    six=from_record(sample,c['native_step'])if arm=='P6'else np.zeros(6)
    baseline_predictions={};baseline_support=True;baseline_world=np.asarray(base['P11_world'])
    for h in [150,500]:
        p,dist,support=models.forecast(arm,h,features(c,base,six,h));baseline_predictions[h]=p
        baseline_support&=support
    for d in [0.,.0025,.005]:
        value=candidate(B,d,c['policy_from_world']);values[d]=value
        compiled=base if d==0 else case.compile(value)
        r=dict(d_m=d,original_pass=compiled['original_pass'],status=compiled['status'],prediction_support=False)
        raw=envelope(value,c);r['raw_pass']=raw['original_full_H40_pass'];r['compiled']=compiled
        if compiled['original_pass']:
            jawdiff=float(np.abs(np.asarray(compiled['P11_jaw_0_to_500ms_m'])-jaw).max())
            advance=float(compiled['source_advance_atoms_at_500ms']);r.update(jaw_delta_m=jawdiff,source_advance_atoms=advance,
                jaw11=jawdiff<=1e-12,source_progress_preserved=advance>=base['source_advance_atoms_at_500ms']-1e-12)
            forecasts=[];sq=[];support=baseline_support
            for h in [150,500]:
                p,dist,inside=models.forecast(arm,h,features(c,compiled,six,h));support&=inside
                future=actual[:3,3]+p;target=baseline_world[h//50,:3,3];sq.append(float(np.sum((future-target)**2)))
                forecasts.append(dict(horizon_ms=h,predicted_delta_TCP_world_m=p.tolist(),NN_distance=dist,in_support=inside))
            r.update(predictions=forecasts,prediction_support=bool(support),score_mm=float(1000*np.sqrt(np.mean(sq))))
        results.append(r)
    zero=results[0];legal=[r for r in results[1:]if active and r['original_pass']and r['raw_pass']and r['jaw11']and r['source_progress_preserved']
           and r['prediction_support']and zero['score_mm']-r['score_mm']>=.5]
    chosen=min(legal,key=lambda r:(r['score_mm'],r['d_m']))if legal else zero
    return values[chosen['d_m']],dict(status='PASS',active=active,actual_below_reference_m=float(reference[2,3]-actual[2,3]),
        baseline_jaw_min_m=float(jaw.min()),baseline_jaw_range_m=float(np.ptp(jaw)),selected_d_m=chosen['d_m'],
        selected=chosen,base=base,candidates=results,labels_or_GT_phase_read=False)
