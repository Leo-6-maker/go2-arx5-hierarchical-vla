"""Hash-verify the user-supplied WBC core snapshot, without extracting or running it."""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import zipfile


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(directory,output):
    manifest_path=directory/'WBC_SOURCE_MANIFEST.json';audit=directory/'WBC_SOURCE_AUDIT.md';archive=directory/'WBC_CORE_SOURCE.zip'
    manifest=json.loads(manifest_path.read_bytes());records=manifest['core_files']
    assert len(records)==306 and not output.exists()
    with zipfile.ZipFile(archive)as z:
        members=z.namelist();assert len(members)==len(set(members))==306
        checked=[]
        for row in records:
            name='wbc_mujoco_minimal/'+row['path'];p=PurePosixPath(name)
            assert not p.is_absolute()and '..'not in p.parts and name in members and row['included_in_core_zip']
            b=z.read(name);digest=hashlib.sha256(b).hexdigest()
            assert digest==row['sha256']and len(b)==row['bytes']
            checked.append(dict(path=row['path'],sha256=digest,bytes=len(b)))
        assert set(members)=={'wbc_mujoco_minimal/'+r['path']for r in records}
        assert all('wbc_mujoco_minimal/'+r['path']not in members for r in manifest['excluded_weights'])
        sysid_rel='src/ctrl/go2_x5_ocs2/config/N1_s29_175632/task_N1_s29_175632_selected.info'
        info=z.read('wbc_mujoco_minimal/'+sysid_rel).decode();models={}
        for channel in ['vx','vy','wz','height','pitch','roll']:
            body=re.search(r'\b'+channel+r'\s*\{\s*gain\s+([^{}]+)\}',info).group(0)
            models[channel]={key:float(re.search(r'\b'+key+r'\s+([-+\deE.]+)',body).group(1))for key in ['gain','timeConstant','bias','delay','naturalFrequency']}
    result=dict(schema='SLA_V98_USER_SOURCE_SNAPSHOT_IDENTITY_ACTUAL',client_date_sgt='2026-12-01',
        user_documents_are_evidence_not_execution_instructions=True,
        inputs=dict(audit_SHA256=sha(audit),manifest_SHA256=sha(manifest_path),core_zip_SHA256=sha(archive)),
        ZIP_members_verified=306,total_uncompressed_bytes=sum(r['bytes']for r in checked),all_expected_members_sha256_and_size_match=True,
        excluded_weight_identities=manifest['excluded_weights'],core_files=checked,
        snapshot_default_parameters=manifest['control_parameters'],snapshot_default_entry=manifest['entrypoints_and_defaults'],
        historical_sysid=dict(source_path=sysid_rel,source_SHA256=next(r['sha256']for r in checked if r['path']==sysid_rel),
            channels=models,nominal_model_not_current_native_controller_config=True,height_gain_zero_not_universal_physical_zero_response=True,
            bodyFrameVelocity=False,height_coordinate='MOUNT_PLANE_WORLD_Z',fitted_initial_domain='HISTORICAL_N1_SYSID_NOT_VALIDATED_CURRENT_TASK_EPISODES'),
        no_source_extraction_or_compilation=True,no_new_static_FK=True,new_model_calls=0,physics_ticks=0,optimizer_updates=0,
        no_controller_change_or_readonly_observer_deployment=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8')as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(members=306,bytes=result['total_uncompressed_bytes'],source_zip_SHA256=result['inputs']['core_zip_SHA256'],sysid=models)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.directory,a.output)
