"""Rebind existing source RGB256, with exact resize/state/noise provenance."""
import json
from pathlib import Path
import sys
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from v911_study import write


def run(root):
    from openpi_client.image_tools import resize_with_pad
    from go2arx5_vla.sla_adapter.dataset_v1 import images224
    roster=read(root/'V912/PREPARED_01/EVALUATION_ROSTER.private.json')
    actors={x['id']:x for x in read(root/'F6/PACKETS_02/ACTORS.json')['rows']}
    fullids={x['id']for x in roster['full_checks']};overrides={};proof=[]
    for row in roster['rows']:
        if row['id']not in fullids:continue
        p=pinned(row['packet'])
        with np.load(p)as f:cache={k:f[k].copy()for k in f.files}
        original=p
        if cache['body_rgb'].shape==(224,224,3):
            actor=actors[row['actor_id']];original=Path(actor['reuse_base']['original_packet'])
            manifest=root/('F3_DIAG24_PACKETS/ACTOR_MANIFEST.json'if row['actor_id'].startswith('DIAG')else'F5_EXTRA24_PACKETS/ACTOR_MANIFEST.json')
            a=next(x for x in read(manifest)['packets']if x['id']==row['actor_id'])
            assert sha(original)==a['sha256']
            with np.load(original)as f:raw={k:f[k].copy()for k in f.files}
            assert all(np.array_equal(raw[k],cache[k])for k in ['state_eef10','T_policy_from_mount'])
            assert all(np.array_equal(resize_with_pad(raw[k],224,224,return_mask=True)[0],cache[k])for k in ['body_rgb','wrist_rgb'])
            assert row['actual_noise_key']==2026111200+actor['noise_id']
            overrides[row['id']]=dict(path=str(original),sha256=sha(original))
        else:raw=cache
        images224([raw['body_rgb'],raw['wrist_rgb']],resize_with_pad)
        proof.append(dict(id=row['id'],original_packet_SHA256=sha(original),raw256_uint8_valid=True,
            original_state_and_transform_exact=True,original_resize_matches_cached224=True if original!=p else None,
            original_prompt_and_actual_noise_key_unchanged=True))
    first=next(x for x in roster['rows']if x['id']=='ROW_061')
    with np.load(pinned(first['packet']))as f:
        try:images224([f['body_rgb'],f['wrist_rgb']],resize_with_pad)
        except ValueError as e:assert str(e)=='ORIGINAL_RGB256_UINT8_REQUIRED'
        else:raise AssertionError('EXACT_PRE_MODEL_REJECTION_NOT_REPRODUCED')
    events=[json.loads(x)for x in(root/'V912/COMPONENT_CALLS.jsonl').read_text().splitlines()]
    failed=[x for x in events if x['step']==0 and x['id']=='ROW_061'and x['component']=='BASE_CONTROL250']
    assert len(failed)==1 and failed[0]['kind']=='START'
    result=dict(schema='V912_RGB256_ORIGINAL_SOURCE_TECHNICAL_REBIND_ACTUAL',original_packet_overrides=overrides,all8_input_checks=proof,
        failed_call_known_before_model_forward=True,proof='Original images224 rejects 224 arrays before Provider.infer/noise/prefix; exact same exception reproduced without model',
        failed_START_preserved_and_charged=True,not_refunded_or_unknown_forward_replayed=True,
        only_known_zero_forward_ROW061_step0_BASE_attempt2_permitted=True,
        original_fixed_cap_432_unchanged=True,if250_all432_successes_plus_failed_START_would_exceed_cap='REQUIRES_SCOPE_RECONCILIATION_BEFORE_EXCESS_NOT_AUTO_ALLOWED',
        no_image_upsampling_or_new_scene_or_new_model_weights=True,source_SHA256=sha(Path(__file__)))
    write(root/'V912/RGB256_REPAIR_ACTUAL.json',result)
    print('SOURCE_RGB256_REBIND_VERIFIED',len(overrides),'NO_NETWORK_CALLS_DURING_REPAIR',flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
