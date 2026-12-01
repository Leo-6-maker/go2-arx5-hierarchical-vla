"""Read-only original native L1 diagnostic adapter; no World or integration."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from v97_f9_dataset_contract import read,sha


def digest_value(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def pose7(p):
    from go2arx5_vla.trajectory.so3 import quat_to_matrix
    T=np.eye(4);T[:3,3]=p[:3];T[:3,:3]=quat_to_matrix(p[3:]);return T


def g02_context(root,anchor):
    case=Path(anchor['case']);native=case/'native-01';q=anchor['query']
    meta=read(native/'g7-queries'/f'{q:04d}'/'INPUT_META.private.json')
    with np.load(meta['input']['path'])as f:v={k:f[k].copy()for k in f.files}
    tick=meta['native_step']
    samples={s['native_end_step']:s for s in map(json.loads,(native/'MOBILE_SAMPLES.private.jsonl').open())}
    # G02 original query0 receipt exports the two accepted knot boundaries.
    previous=read(native/'g7-queries'/f'{q-1:04d}'/'QUERY_ACTUAL.private.json')
    intervals=previous['confirmed_intervals'][-2:]
    assert [s['native_end_step']for s in intervals]==[tick-25,tick]
    bounds=[]
    for s in intervals:
        b=dict(s['accepted_boundary']);b['native_step']=s['native_end_step'];bounds.append(b)
        assert b['accepted_wire_sha256']==samples[s['native_end_step']]['installed_reference_sha256']
    commands=map(json.loads,(native/'COMMANDS.private.jsonl').open())
    hold=next(e['poses'][0][7:]for c in commands if c.get('phase')=='installed'for e in c['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
    return dict(case=str(case),spec_path=str(case/'EXECUTION_SPEC.json'),native_step=tick,
        state_eef10=v['state_eef10'].tolist(),policy_from_world=v['policy_from_world'].tolist(),
        actual_TCP=samples[tick]['actual_TCP'],accepted_reference_TCP=v['accepted_reference_TCP'].tolist(),
        previous_reference=meta['previous_reference'],base_hold=hold,
        two_samples=[samples[t]for t in [tick-25,tick]],two_boundaries=bounds,context_status='COMPLETE',context_missing=[])


class NativeCase:
    def __init__(self,context,normalized,work):
        from scripts.sla import m38_native_link_v1 as l
        from scripts.pi0292.eval_contract import matrix10
        self.c=context;self.normalized=normalized;self.work=Path(work);self.work.mkdir(mode=0o700)
        self.counter=0;self.matrix10=matrix10;self.link=l
        self.actual=np.asarray(context['actual_TCP'],float)
        self.reference=np.asarray(context['accepted_reference_TCP'],float)if'accepted_reference_TCP'in context else pose7(context['accepted_pose7'])
        original=read(context['spec_path']);self.spec=dict(original)
        # Evaluate every archived state against the CURRENT original L1 contract.
        # Old Teacher specs predate this Student transport flag; no old run is relabelled.
        self.spec['interface_comparison_link']='L1'
        self.spec['policy_from_world']=context['policy_from_world']
        if context['context_status']=='COMPLETE':
            assert len(context['two_samples'])==len(context['two_boundaries'])==2
            ticks=[context['native_step']-25,context['native_step']]
            assert [s['native_end_step']for s in context['two_samples']]==ticks
            assert [b['native_step']for b in context['two_boundaries']]==ticks
            with(self.work/'MOBILE_SAMPLES.private.jsonl').open('x')as f:
                for s in context['two_samples']:f.write(json.dumps(s)+'\n')
        self.adapter=SimpleNamespace(spec=self.spec,output=self.work,base_pose_hold=np.asarray(context['base_hold']),
            reference_history=[dict(end_native_step=b['native_step'],pose=pose7(b['accepted_pose7']))for b in context['two_boundaries']])
        v=dict(state_eef10=np.asarray(context['state_eef10']))
        self.prepared=dict(observation=SimpleNamespace(values_for=lambda pin:v),
            metadata=dict(native_step=context['native_step'],input={}),previous_reference=context['previous_reference'])

    def raw_report(self,value):
        from go2arx5_vla.world_model import fusion_trajectory_adapter as e
        value=np.asarray(value,float)
        report=dict(shape=list(value.shape),finite=bool(np.isfinite(value).all()),
            working_fraction_min=float(np.min(value[:,9])),working_fraction_max=float(np.max(value[:,9])))
        violations=[]
        for k in range(40):
            a=float(value[k,9]);limit=0. if a<0 else 1.
            if a<0 or a>1:violations.append(dict(knot=k,time_s=k*.05,part='P10'if k<10 else'SUFFIX',
                channel='RAW_JAW_WORKING_FRACTION',observed=a,threshold=limit,excess=abs(a-limit),
                physical_width_m=.002+.040*a,threshold_physical_m=.002+.040*limit))
        report['stroke_violations']=violations
        report['first_stroke_violation']=violations[0]if violations else None
        report['worst_stroke_violation']=max(violations,key=lambda v:v['excess'])if violations else None
        if report['finite']:
            command=self.link.declared_command(value,self.normalized,self.c['policy_from_world'],self.c['state_eef10'],self.reference)if not violations else None
            if command is not None:report['reanchored_original_geometry']=e._geometry(command,self.reference)
        return report

    def compile(self,value,trace=False):
        from go2arx5_vla.world_model import fusion_trajectory_adapter as e
        from go2arx5_vla.world_model import mobile_wbc_reference_v1 as m
        from scripts.sla import m38_command_continuity_v1 as c
        row=dict(status='UNKNOWN',original_pass=False)
        if self.c['context_status']!='COMPLETE':
            row['missing']=self.c['context_missing'];return row
        self.counter+=1;path=self.work/f'CANDIDATE_{self.counter:05d}.npz'
        with path.open('xb')as f:np.savez(f,physical_H40=value,normalized=self.normalized)
        trace_events=[];counts=Counter();phase=['ORIGINAL_PROPOSAL']
        old_geometry=e._geometry;gate_globals=c.full_eef_gate.__globals__
        old_gate_geometry=gate_globals['_geometry'];old_retime=self.link.compile_rejected_reference
        limits=dict(maximum_translation_speed_m_s=e.MAX_TRANSLATION_SPEED_M_S,
            maximum_angular_speed_rad_s=e.MAX_ANGULAR_SPEED_RAD_S,maximum_finger_speed_m_s=e.MAX_FINGER_SPEED_M_S,
            maximum_discrete_translation_acceleration_m_s2=e.MAX_TRANSLATION_ACCELERATION_M_S2,
            maximum_discrete_angular_acceleration_rad_s2=e.MAX_ANGULAR_ACCELERATION_RAD_S2)
        def geometry(a,anchor):
            result=old_geometry(a,anchor);counts[phase[0]]+=1
            if trace:
                for name,threshold in limits.items():
                    if result[name]>threshold*(1+1e-10):
                        measures=self.measurements(np.asarray(a),name)
                        bad=np.flatnonzero(measures>threshold*(1+1e-10))
                        first=int(bad[0]);worst=int(np.argmax(measures))
                        offset=0 if 'acceleration'in name else 1
                        ev=dict(stage=phase[0],channel=name,observed=result[name],threshold=threshold,
                            excess=result[name]-threshold,first_knot=first,worst_knot=worst,
                            first_time_s=(first+offset)*.05,worst_time_s=(worst+offset)*.05,
                            first_observed=float(measures[first]),worst_observed=float(measures[worst]),
                            coordinate='CURRENT_CHECKED_ORIGINAL_GATE_WINDOW',boundary_rest_acceleration_included='acceleration'in name)
                        trace_events.append(ev)
            return result
        def retime(*a,**k):
            phase[0]='ORIGINAL_L1_RETIMING_CANDIDATE'
            try:return old_retime(*a,**k)
            finally:phase[0]='FINAL_ROLLING_ENVELOPE'
        e._geometry=geometry;gate_globals['_geometry']=geometry;self.link.compile_rejected_reference=retime
        try:
            program,evidence,margin=self.link.compile_link(self.adapter,self.prepared,dict(tcp=self.actual),self.reference,
                dict(action=dict(path=str(path),sha256=sha(path))))
            program.validate_envelope()
            wires=[]
            for cursor in [0,7]:
                view=SimpleNamespace(spec={'mobile_stage':'L1'},mobile_program=program,
                    mobile_program_start_step=self.c['native_step'],observe=lambda:dict(step=self.c['native_step']+25*cursor))
                m.validate_preview(view,program.preview(cursor),self.actual)
                wires.append(digest_value(m.document(program.preview(cursor),mode='M_FREE',base_poses=None)))
            p10=np.stack([program.preview(k)[0]for k in range(10)])
            p11=np.stack([program.preview(k)[0]for k in range(11)])
            world=self.matrix10(p10);intent=world.copy()
            intent[:,:3,3]+=self.actual[:3,3]-self.reference[:3,3]
            intent[:,:3,:3]=self.actual[:3,:3]@self.reference[:3,:3].T@world[:,:3,:3]
            intent=np.asarray(self.c['policy_from_world'])@intent
            pos=p11[:,:3];indices=evidence.get('original_knot_atoms',list(range(40)))
            advance=float(np.interp(10,indices,np.arange(40)))
            row.update(status='PASS',original_pass=True,retimed=bool(evidence.get('link_retiming_qualified')),
                bridge_s=evidence.get('bridge_s',0.),source_time_stretch=evidence.get('source_time_stretch',1),
                source_advance_atoms_at_500ms=advance,wire_SHA256=wires,
                P10_command=p10.tolist(),P10_policy_intent=intent.tolist(),P10_jaw_m=(p10[:,9]*.044).tolist(),
                P11_jaw_0_to_500ms_m=(p11[:,9]*.044).tolist(),
                P10_path_0_to_500ms_m=float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()),
                P10_net_0_to_500ms_m=float(np.linalg.norm(pos[-1]-pos[0])),
                final_reference_full_SHA256=hashlib.sha256(program.preview(0).tobytes()+program.preview(7).tobytes()).hexdigest())
        except (ValueError,RuntimeError)as error:row.update(status='REJECT',rejection=str(error))
        finally:e._geometry=old_geometry;gate_globals['_geometry']=old_gate_geometry;self.link.compile_rejected_reference=old_retime
        if trace:
            first=trace_events[0]if trace_events else None
            worst={name:max((v for v in trace_events if v['channel']==name),key=lambda v:v['excess'],default=None)for name in limits}
            row['gate_trace']=dict(actual_geometry_calls=dict(counts),first_failure=first,worst_by_channel=worst,
                no_gate_result_changed=True,actual_two_past_reference_ticks=[b['native_step']for b in self.c['two_boundaries']],
                actual_two_past_jaw_m=[s['installed_EEF10'][9]*.044 for s in self.c['two_samples']])
        return row

    def measurements(self,a,name):
        from go2arx5_vla.trajectory.so3 import matrix_to_quat,geodesic_angle
        dt=.05;poses=self.matrix10(a)
        if name=='maximum_translation_speed_m_s':return np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1)/dt
        if name=='maximum_finger_speed_m_s':return .044*np.abs(np.diff(a[:,9]))/dt
        if name=='maximum_discrete_translation_acceleration_m_s2':
            v=np.diff(a[:,:3],axis=0)/dt
            return np.linalg.norm(np.diff(np.vstack((np.zeros(3),v,np.zeros(3))),axis=0),axis=1)/dt
        if name=='maximum_angular_speed_rad_s':return geodesic_angle(poses[:-1,:3,:3],poses[1:,:3,:3])/dt
        relative=poses[1:,:3,:3]@np.swapaxes(poses[:-1,:3,:3],-1,-2)
        q=matrix_to_quat(relative);q=np.where(q[:,3:]<0,-q,q);s=np.linalg.norm(q[:,:3],axis=1,keepdims=True)
        w=q[:,:3]*(2*np.arctan2(s,q[:,3:]))/np.where(s>0,s,1)/dt
        return np.linalg.norm(np.diff(np.vstack((np.zeros(3),w,np.zeros(3))),axis=0),axis=1)/dt
