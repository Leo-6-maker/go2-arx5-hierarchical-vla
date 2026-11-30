"""Bind the fixed24 TRAIN diagnostics to real past commands and query clocks.

No physics/render/network inference or optimizer. Object/phase/teacher values
are scoring-only. The actual actor has RGB+state+instruction and past reference.
"""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import WORK,sha,write

def run(root):
    from go2arx5_vla.sla_adapter.dense_g7_v6 import previous_command_context,label_margin_report
    from go2arx5_vla.sla_adapter.gripper_v2 import GripLogitCodec
    from go2arx5_vla.sla_adapter.codec_v1 import pad32
    out=root/'F3_DIAG24_CONTEXT_R2';out.mkdir(mode=0o700)
    f0=root/'F0/PACKAGE';diag=json.loads((f0/'DIAG24.json').read_bytes());a3=root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20'
    episodes={e['episode']:e for e in json.loads((a3/'MANIFEST.json').read_bytes())['selected']}
    numeric=np.load(a3/'NUMERIC.npz',allow_pickle=False);cache={};rows=[]
    for r in diag['rows']:
        ep=episodes[r['episode']];case=Path(ep['case'])
        if r['episode']not in cache:
            result=json.loads((case/'RESULT.private.json').read_bytes());assert sha(case/'RESULT.private.json')==ep['result_sha256']
            capture_path=Path(result['detail']['capture']['path']);assert sha(capture_path)==result['detail']['capture']['sha256']
            capture=json.loads(capture_path.read_bytes());label=Path(capture['labels']['path']);assert sha(label)==capture['labels']['sha256']
            queries=json.loads(label.read_bytes());cache[r['episode']]=(queries,label,capture_path)
        queries,label,capture_path=cache[r['episode']];q=queries[r['anchor']];assert q['phase']==r['phase']
        previous_command_context(q['previous_confirmed_command']);assert abs(q['native_time_s']-.002*q['native_step'])<1e-7
        state=np.asarray(q['state_eef10']);T=np.asarray(q['episode_fixed_T_policy_from_mount']);codec=GripLogitCodec(T)
        dummy=np.broadcast_to(state,(40,10)).copy();dummy[:,9]=.5;s,_=codec.encode(state,dummy)
        assert np.max(np.abs(s-numeric['state7'][r['local_row']]))<1e-5
        nominal=codec.decode(state,pad32(numeric['actions7'][r['local_row']]))
        valid=numeric['support'][r['local_row']];assert valid[:10].all()
        # Partial suffix is NOT turned into40 supported target knots. Always
        # score complete raw candidate safety independently on its fullH40.
        noise_seed=int.from_bytes(__import__('hashlib').sha256(f'V92_DIAG24|529910|{r["episode"]}|{r["anchor"]}'.encode()).digest()[:4],'little')%2**31
        rows.append(dict(**r,actual_native_step=q['native_step'],actual_native_time_s=q['native_time_s'],
            state_eef10=state.tolist(),T_policy_from_mount=T.tolist(),previous_confirmed_command=q['previous_confirmed_command'],
            language=ep['language'],fixed_noise_id=noise_seed,support_mask=valid.tolist(),
            label_source=dict(path=str(label),sha256=sha(label)),capture_sha256=sha(capture_path),original_RESULT_sha256=ep['result_sha256'],
            teacher_nominal_corrected_G7=nominal.tolist(),teacher_state_and_objects_scoring_only=True,
            actor_forbidden_fields=['phase','objects','teacher_nominal_corrected_G7','future_state','privileged_task_memory']))
    write(out/'CONTEXT.private.json',dict(schema='V92_FIXED24_REAL_QUERY_PAST_COMMAND_CONTEXT',rows=rows,
        DIAG24_sha256=sha(f0/'DIAG24.json'),mode='M_FREE',all_actor_images_from_original_F0_rows=True,
        no_future_actual_command_as_condition=True,teacher_nominal_corrected_is_not_new_executed_data=True,
        new_model_calls=0,new_optimizer_updates=0,new_physics_ticks=0))
    write(out/'ACTUAL.json',dict(status='FIXED24_REAL_STATE_PREVIOUS_COMMAND_50MS_CLOCK_AND_CORRECTED_LABEL_CONTEXT_PASS',
        count=len(rows),different_episodes=len(cache),phase_counts=dict(__import__('collections').Counter(r['phase']for r in rows)),
        context_sha256=sha(out/'CONTEXT.private.json'),code_sha256=sha(Path(__file__)),
        fixed_actual_noise_tensor_sha='PENDING_REAL_GPU_DRAW; SEEDS_PREREGISTERED',native_admission=False,
        actor_GT_fields=0,model_calls=0,optimizer_updates=0,physics_ticks=0))
    print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
