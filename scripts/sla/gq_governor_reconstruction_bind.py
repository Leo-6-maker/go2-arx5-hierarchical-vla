"""Bind existing Governor results to a causal source-reconstruction witness."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from gq_reference_governor import generate


def run(root):
    reconstruction_path=root/'GQ/GQ_INTERNAL_REFERENCE_RECONSTRUCTION_ACTUAL.json'
    reconstruction=json.loads(reconstruction_path.read_bytes());assert reconstruction['all_case_control_replays_match']
    assert reconstruction['maximum_anchor_difference_from_previous_command_mm']==0
    anchors={x['id']:x for x in reconstruction['anchors']};assert len(anchors)==24
    folder=root/'GQ/GOVERNOR_CPU_01';source=folder/'ACTUAL.json';cpu=json.loads(source.read_bytes())
    actors={x['id']:x for x in json.loads((root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json').read_bytes())['packets']}
    rows=[]
    for name,model in cpu['models'].items():
        for row in model['rows']:
            anchor=anchors[row['id']];actor=actors[row['id']]
            assert anchor['no_future_command_after_anchor_used']and anchor['earliest_ctrl_disagreement']is None
            previous=actor['previous_reference']['width_m'];assert previous==anchor['last_actual_consumed_external_width_m']
            for speed in('40','60'):
                prior=row['analyses'][speed]['SYNTHETIC_INTERNAL_EQUALS_PREVIOUS_COMMAND']
                path=folder/prior['generated_file'];assert sha(path)==prior['generated_SHA256']
                with np.load(path,allow_pickle=False)as f:raw=f['raw_H40'];emitted=f['generated_H40']
                replay=generate(raw,previous,anchor['source_reconstructed_internal_reference_m'],speed_m_s=int(speed)/1000)
                assert np.array_equal(replay['emitted_H40'],emitted)
                rows.append(dict(model=name,id=row['id'],speed_mm_s=int(speed),
                    exact_emitted_output_matches_source_reconstructed_initial_references=True))
    write(folder/'SOURCE_RECONSTRUCTION_BINDING_ACTUAL.json',dict(
        status='ALL192_COMMAND_EQUAL_GOVERNOR_OUTPUTS_EXACT_UNDER_CAUSAL_CONTROL_VALIDATED_SOURCE_RECONSTRUCTION',
        reconstruction_SHA256=sha(reconstruction_path),original_CPU_ACTUAL_SHA256=sha(source),
        source_reference_reconstruction_archived_ticks=sum(x['actual_native_ticks_audited']for x in reconstruction['cases']),
        maximum_expected_actual_motor_ctrl_error_N=max(x['maximum_expected_actual_motor_ctrl_error_N']for x in reconstruction['cases']),
        all24_anchors_equal_previous_command_exact=True,rows=rows,
        provenance='CAUSAL_SOURCE_RECONSTRUCTION_VALIDATED_AGAINST_ACTUAL_MOTOR_CONTROLS; NOT_DIRECT_INTERNAL_TELEMETRY',
        original_hypothetical_run_not_rewritten=True,asymmetry_hypothesis_still_synthetic=True,
        future_native_internal_reference_direct_readout_still_required=True,
        no_task_intent_or_distortion_acceptance_granted=True,no_native_admission=True,
        new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(outputs=len(rows),exact=True,reconstructed_archived_ticks=sum(x['actual_native_ticks_audited']for x in reconstruction['cases']),native_admitted=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
