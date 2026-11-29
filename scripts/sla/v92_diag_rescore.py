"""Correct derived jaw-delta units on sealed outputs; original gates unchanged."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_diag_eval import score

def run(root):
    out=root/'F3_DIAG_RESCORING_V2';out.mkdir(mode=0o700)
    packets=root/'F3_DIAG24_PACKETS';actors=json.loads((packets/'ACTOR_MANIFEST.json').read_bytes())['packets']
    contexts=json.loads((packets/'SCORING_CONTEXT.private.json').read_bytes())['rows'];models={}
    for label,name in [('SLA100','F3_DIAG_STEP0100_01'),('R4','F3_DIAG_R4_01')]:
        folder=root/name;original=folder/'ACTUAL.json';old=json.loads(original.read_bytes());rows=[]
        for actor,ctx,record in zip(actors,contexts,old['rows'],strict=True):
            assert actor['id']==ctx['id']==record['id']and sha(folder/(actor['id']+'.npz'))==record['output_sha256']
            with np.load(folder/(actor['id']+'.npz'),allow_pickle=False)as f:action=f['physical_H40']
            with np.load(packets/actor['file'],allow_pickle=False)as f:packet={k:f[k]for k in f.files}
            revised=score(action,packet,ctx,actor['previous_reference'])
            assert revised['original_envelope']==record['metrics']['original_envelope']and revised['jaw']==record['metrics']['jaw']
            rows.append(dict(record,metrics=revised))
        models[label]=dict(source_actual_sha256=sha(original),rows=rows,
            all_original_gate_values_and_decisions_exact=True)
    write(out/'ACTUAL.json',dict(status='SEALED100_R4_DERIVED_JAW_UNITS_CORRECTED_ORIGINAL_GATES_ALL_EXACT',models=models,
        reason='STATE9_MEASURED_MECHANICAL_TRAVEL_FRACTION_DIFFERS_FROM_ACTION9_WORKING_COMMAND_FRACTION',
        previous_derived_deltas_preserved_not_physical_width_differences=True,
        correct='command_width=.002+.040*action9; measured_width=.044*state9; delta=command-measured',
        new_model_calls=0,new_optimizer_updates=0,new_physics_ticks=0,original_legal_counts_unchanged=True,
        scoring_source_sha256=sha(Path(__file__).with_name('v92_diag_eval.py'))))
    print(out/'ACTUAL.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
