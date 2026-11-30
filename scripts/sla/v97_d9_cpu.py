"""Exact archived packet -> original Teacher candidate; never execute or label as consumed."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import types
import numpy as np
import mujoco
from go2arx5_vla.world_model.multitask_state_v6 import parse_state,TwoObjectState
from go2arx5_vla.world_model.native_replay import forbid_integration
from scripts.pi0292.eval_contract import matrix10
from v94_r4_experience_prepare import read,ref,sha,write
from v97_d9_boundary import complete_boundary,fixtures


def load_teacher():
    base=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V7-D1-NATIVE-PREP-01/overlay')
    path=base/'scripts/sla/v64_recovery_early_teacher.py'
    assert sha(path)=='6396fad5ca8732f101a464a1c34c51bc4f7cf24317b0a11e41a3b51294365695'
    pkg=types.ModuleType('v97_original_teacher');pkg.__path__=[str(path.parent),str(base)];sys.modules[pkg.__name__]=pkg
    name=pkg.__name__+'.early';spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def packets_for(path,hashes):
    found={}
    with path.open('rb')as stream:
        while True:
            header=stream.read(4)
            if not header:break
            assert len(header)==4;size,=struct.unpack('<I',header);assert 40<=size<=2*1024**2
            raw=stream.read(size);assert len(raw)==size
            digest=hashlib.sha256(raw).hexdigest()
            if digest in hashes:found[digest]=parse_state(raw)
            if len(found)==len(hashes):break
    assert set(found)==hashes
    return found


def run(root):
    output=root/'V97/D9_CPU_01';assert not output.exists();output.mkdir(mode=0o700)
    teacher_module=load_teacher();rows=[];boundaries=[]
    with forbid_integration(mujoco)as effects:
        for cid in ['V95X_F7B_DATA_01','V95X_F7B_DATA_11']:
            case=root/'V96/ENTRY_02'/cid;spec=read(case/'EXECUTION_SPEC.json');native=case/'native-01'
            assert read(case/'control/LEASE.json')['status']=='CLOSED'
            model=mujoco.MjModel.from_binary_path(spec['model_path']);state=TwoObjectState(model,'blue')
            queries={i:native/'g7-queries'/f'{i:04d}'for i in [0,16,24,40]}
            metadata={i:read(q/'INPUT_META.private.json')for i,q in queries.items()}
            packets=packets_for(native/'state.bin.journal',{m['native_state_sha256']for m in metadata.values()})
            initial=state.update(packets[metadata[0]['native_state_sha256']])
            commands=[json.loads(x)for x in(native/'COMMANDS.private.jsonl').read_text().splitlines()]
            base=next(np.asarray(e['poses'][0][7:])for x in commands if x.get('phase')=='installed'
                       for e in x['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
            for i in [16,24,40]:
                q=queries[i];meta=metadata[i];consumed=read(q.parent/f'{i-1:04d}'/'QUERY_ACTUAL.private.json')
                boundary=complete_boundary(meta,consumed);boundaries.append(boundary)
                sample=state.update(packets[meta['native_state_sha256']])
                assert sample['native_step']==meta['native_step']and sample['safety_valid']and not sample['native_abort']
                with np.load(q/'INPUT.npz')as f:
                    actual=np.linalg.inv(f['policy_from_world'])@matrix10(f['state_eef10'])
                assert abs(actual-sample['tcp']).max()<1e-8
                previous=meta['previous_reference'];row=dict(source_episode=cid,query=i,native_step=sample['native_step'],
                    exact_packet_SHA256=meta['native_state_sha256'],current_actual_observation_matches_packet=True,
                    boundary_structural_pass=True,controller_restoration_proven=False,
                    candidate_executed=False,Actor_label_admitted=False,source_input=ref(q/'INPUT.npz'))
                try:
                    reference=teacher_module.accepted_pose(sample,consumed,previous)
                    planner=teacher_module.EarlyTeacher(initial,sample,spec['mobile_condition'],spec['multitask_geometry'],
                        spec['task_instruction_id'],previous['width_m'])
                    planner,program,evidence,margin=teacher_module.checked_plan(planner,sample,reference,previous,base)
                    row.update(candidate_full_H40_original_gate_pass=True,original_margin=margin,
                        candidate_first_P10=np.asarray(program.decoded_H40)[:10].tolist())
                except (ValueError,RuntimeError)as error:
                    row.update(candidate_full_H40_original_gate_pass=False,original_rejection_type=type(error).__name__,original_rejection=str(error))
                rows.append(row)
    assert not effects and len(rows)==6
    write(output/'UNEXECUTED_TEACHER_CANDIDATES.private.json',rows)
    # Structural negative fixtures only; they cannot emit any native effect.
    tampered=copy.deepcopy(consumed);tampered['confirmed_atoms']=9
    try:complete_boundary(meta,tampered)
    except ValueError:pass
    else:raise AssertionError('PARTIAL_BOUNDARY_ACCEPTED')
    public=dict(schema='V97_D9_EXACT_ARCHIVE_TEACHER_CANDIDATE_CPU_NOT_EXECUTION',client_date_sgt='2026-12-01',
        source_SHA256=sha(Path(__file__)),original_teacher_source_SHA256=sha(Path(teacher_module.__file__)),
        structural_boundaries=6,exact_native_packets_and_EEF_observations=6,
        full_H40_candidates_pass=sum(x['candidate_full_H40_original_gate_pass']for x in rows),
        rows=[{k:v for k,v in x.items()if k not in ['source_input','candidate_first_P10']}for x in rows],
        synthetic_state_machine_fixtures=fixtures(),partial_boundary_fixture_rejected=True,
        qpos_qvel_ctrl_contacts_recorded=True,full_WBC_MPC_policy_and_gait_history_restore_proven=False,
        new_live_single_World_handoff_qualification='NOT_RUN_REQUIRES_NEW_SCIENTIFIC_SCOPE',
        candidate_executed=0,real_supervised_P10_labels=0,genuine_new_student_corrections=0,
        never_time_align_other_Teacher_episode=True,never_reopen_stopped_World=True,
        model_calls=0,optimizer_updates=0,physics_ticks=0,command_writes=0)
    write(output/'PUBLIC_ACTUAL.json',public)
    print(json.dumps(dict(boundaries=6,matching_native_packets=6,candidate_pass=public['full_H40_candidates_pass'],
                         rejections=[dict(case=x['source_episode'],query=x['query'],reason=x.get('original_rejection'))for x in rows if not x['candidate_full_H40_original_gate_pass']],actual_consumed_labels=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
