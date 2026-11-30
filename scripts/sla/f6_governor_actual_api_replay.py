"""Bind Governor input and ideal slew law to N1 direct API; zero new integrations."""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
from gq_reference_governor import generate


def run(root):
    case=root/'F6_GQ_N1_NATIVE_03/cases/GQ-F6-G40-READAPI-STOP-01/native-01'
    api=case/'GQ_REFERENCE.private.bin';fmt=struct.Struct('<8sIIQdQ4d2QII')
    records=list(fmt.iter_unpack(api.read_bytes()));pre={r[3]:r for r in records if r[1]==0};post={r[3]:r for r in records if r[1]==1}
    samples=[json.loads(x)for x in(case/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()]
    assert len(pre)==len(post)==6204 and len(samples)==148
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    rows=[];maximum_replay_error=0.;maximum_measured_substitution_error=0.;synthetic=[]
    for i,sample in enumerate(samples[128:]):
        start=sample['native_start_step'];end=sample['native_end_step'];seq=sample['gripper_command']['sequence']
        assert start==5703+25*i and end==start+25 and seq==128+i
        prior=samples[127+i];previous=.044*prior['installed_EEF10'][9]
        anchor=post[start];state=np.array(anchor[6:8]);assert anchor[10]==seq-1
        assert abs(anchor[4]-.002*start)<1e-8 and anchor[12]==3
        target=.044*sample['installed_EEF10'][9]
        raw=np.repeat(np.asarray(sample['installed_EEF10'])[None],40,axis=0)
        raw[:,9]=(target-.002)/.040
        # Registered canonical endpoint is slightly below .042; no clipping.
        assert 0<=raw[0,9]<=1
        got=generate(raw,previous,state,speed_m_s=.04)
        assert np.array_equal(got['emitted_H40'],raw)
        replay=state.copy();errors=[]
        for step in range(start+1,end+1):
            before,after=pre[step],post[step]
            assert before[12]==3 and after[12]==3 and after[10]==seq
            assert abs(after[8]-target/.044)<1e-12
            assert abs(after[9]-(sample['gripper_command']['source_native_s']+.4))<1e-8
            replay+=np.clip(target-replay,-.04*.002,.04*.002)
            errors.append(float(np.max(abs(replay-np.array(after[6:8])))))
        peak=max(errors);maximum_replay_error=max(maximum_replay_error,peak);assert peak<1e-12
        for width,label in [(.002,'HYPOTHETICAL_CLOSE'),(.044-.002,'HYPOTHETICAL_OPEN')]:
            hypothetical=raw.copy();hypothetical[:,9]=(width-.002)/.040
            generated=generate(hypothetical,previous,state,speed_m_s=.04)
            rates=np.abs(np.diff(np.r_[previous,generated['emitted_width_m']]))/.05
            assert rates.max()<=.04+1e-12
            synthetic.append(dict(sequence=seq,kind=label,CPU_only_not_executed=True,
                actual_API_anchor_m=state.tolist(),first_emitted_m=float(generated['emitted_width_m'][0]),
                raw_to_emitted_peak_mm=float(1000*np.max(abs(generated['emitted_width_m']-width))),
                P10_target_error_mm=float(1000*abs(generated['emitted_width_m'][9]-width))))
        rows.append(dict(sequence=seq,start=start,end=end,previous_consumed_width_m=previous,
            actual_internal_reference_m=state.tolist(),actual_target_m=target,Governor_identity_on_actual_valid_target=True,
            ideal_slew_vs_direct_API_peak_m=peak))
    value=dict(status='G40_GOVERNOR_CAUSAL_INPUT_AND_SLEW_LAW_BOUND_TO_N1_REAL_API_CPU_ONLY',
        actual_command_intervals=20,actual_2ms_step_records_replayed=500,actual_reference_law_peak_error_m=maximum_replay_error,
        all_actual_valid20mm_s_inputs_identity=True,hypothetical_target_stress_cases=40,rows=rows,synthetic=synthetic,
        direct_API_SHA256=sha(api),real_consumed_sample_ledger_SHA256=sha(case/'MOBILE_SAMPLES.private.jsonl'),
        Governor_source_SHA256=sha(Path(__import__('gq_reference_governor').__file__)),
        prior_synthetic_anchor_missing_condition_closed_for_this_N1_archive_only=True,
        model_task_inputs_not_matched_to_N1_scene_and_not_replayed=True,
        no_native_Governor_TTL_replanning_contact_qualification=True,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0)
    p=root/'GQ/F6_GOVERNOR_ACTUAL_API_REPLAY_ACTUAL.json';p.open('x').write(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items()if k not in ['rows','synthetic']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
