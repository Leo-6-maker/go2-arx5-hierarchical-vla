"""Exact one-shot natural-expiry fault geometry, separate from normal clock admission."""
import hashlib,json,math,struct
from pathlib import Path


def geometry(*, current_step, target_step, maximum_step, native_time_s, source_native_s, expiry_native_s):
    if (current_step,target_step,maximum_step)!=(5878,5904,5904):
        raise ValueError('ONLY_REGISTERED_26TICK_EXPIRY_FAULT_WINDOW')
    if not all(math.isfinite(x)for x in [native_time_s,source_native_s,expiry_native_s]):
        raise ValueError('FINITE_REAL_REFERENCE_CLOCK_REQUIRED')
    if abs(native_time_s-current_step*.002)>1e-8 or abs(source_native_s-5703*.002)>1e-8:
        raise ValueError('EXACT_SOURCE_AND_PAUSED_NATIVE_BOUNDARY_REQUIRED')
    if abs(expiry_native_s-source_native_s-.4)>1e-10:
        raise ValueError('ORIGINAL_400MS_REFERENCE_EXPIRY_REQUIRED')
    if abs(native_time_s+.050-expiry_native_s)>1e-8 or not native_time_s<expiry_native_s:
        raise ValueError('EXACT_FIRST_EXPIRED_STEP_MUST_BE_LAST_ATTEMPT')
    return dict(registered_attempted_ticks=26,expected_prior_to_expiry_integrations=25,
        expected_stop_before_attempt=5904,expected_actual_integrations_after_stop=5903)


def permitted(adapter,ticks):
    if adapter.spec.get('scope')!='SLA_G40_EEF_DEADLINE_NATIVE_V1' or adapter.spec.get('gq_card_id')!='GQ-G40-EEF-TTL-01':
        return False
    if ticks!=5904:return False
    spec=adapter.spec;grant_pin=spec['gq_eef_authority'];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha(grant_pin['path'])==grant_pin['sha256']
    grant=json.loads(Path(grant_pin['path']).read_bytes());assert grant['actual_grant']
    assert grant['native_starts_max']==2 and grant['total_physics_cap']==12108
    intent=json.loads((adapter.output/'EEF_EXPIRY_FAULT_INTENT.json').read_bytes())
    actual=adapter.observe();active=adapter.active_reference
    geometry(current_step=actual['step'],target_step=ticks,maximum_step=spec['max_ticks'],
        native_time_s=actual['time_s'],source_native_s=active['source_mpc_s'],expiry_native_s=intent['expiry_native_s'])
    assert active['wire_sha256']==intent['installed_wire_sha256']
    packet=Path(spec['native_environment']['GQ_EEF_EXPIRY_PACKET'])
    assert sha(packet)==intent['deadline_packet_SHA256']
    values=struct.unpack('<8sQQdd',packet.read_bytes())
    assert values[0]==b'GQEEF001' and values[3]==active['source_mpc_s'] and values[4]==intent['expiry_native_s']
    from go2arx5_vla.world_model.native_live_control_v3 import live_path
    assert sha(live_path(adapter,'gripper.bin'))==intent['fresh_jaw_packet_SHA256']
    assert not Path(spec['native_environment']['GQ_EEF_EXPIRY_ERROR']).exists()
    log=adapter.output/'CLOCK_RESUME_REQUESTS.jsonl'
    if log.exists()and any(json.loads(x)['requested_step']==ticks for x in log.read_text().splitlines()):return False
    return True
