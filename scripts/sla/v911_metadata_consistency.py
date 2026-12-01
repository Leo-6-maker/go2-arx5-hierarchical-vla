"""Align one summary index with already-qualified right-endpoint results."""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def run(root):
    src=root/'V911/FINAL_DELIVERY_02';out=root/'V911/FINAL_DELIVERY_04'
    assert not out.exists();out.mkdir(mode=0o700)
    m=read(src/'PUBLICATION_MANIFEST_ACTUAL.json')
    for n,h in m['reports'].items():assert sha(src/n)==h,n
    for p in src.iterdir():
        assert p.is_file()
        if p.suffix not in ('.json','.md'):continue # Transfer buffers are not report artifacts.
        shutil.copyfile(p,out/p.name)
    cp=out/'CAPABILITY_RETENTION_REGRESSION_ACTUAL.json';c=read(cp)
    frontier={r['id']:r for r in read(out/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json')['rows']}
    changes=[]
    for row in c['rows']:
        selected=frontier[row['id']]['selected_alpha']
        if row['selected_alpha']!=selected:
            changes.append(dict(id=row['id'],old_alpha=row['selected_alpha'],final_alpha=selected))
            row['initial_omitted_endpoint_alpha']=row['selected_alpha'];row['selected_alpha']=selected
            row['full_500ms_technical_requalification_applied']=True
    assert changes==[dict(id='ROW_094',old_alpha=1.,final_alpha=.5)]
    c['all_selected_alpha_indices_match_final_frontier']=True;write(cp,c)
    ep=out/'ENGINEERING_SETTLEMENT_ACTUAL.json';e=read(ep)
    e['files'][cp.name]=sha(cp);e['final_summary_index_correction_source_SHA256']=sha(Path(__file__))
    e['no_model_or_physics_or_numerical_score_changed_by_metadata_correction']=True;write(ep,e)
    m['sources']['scripts/sla/v911_metadata_consistency.py']=sha(Path(__file__))
    m['reports']={p.name:sha(p)for p in out.iterdir()if p.name!='PUBLICATION_MANIFEST_ACTUAL.json'}
    m['initial_immutable_public_archive']='FINAL_DELIVERY_02; Git0ac485d95e3a16cd43f5977690d458ff38d30c51'
    write(out/'PUBLICATION_MANIFEST_ACTUAL.json',m)
    for n,h in m['reports'].items():assert sha(out/n)==h,n
    write(out/'FINAL_METADATA_CONSISTENCY_ACTUAL.json',dict(schema='V911_FINAL_SUMMARY_METADATA_ALIGNMENT_ACTUAL',
        corrections=changes,all90_regression_alpha_indices_match_final_frontier=True,
        report_files_verified=len(m['reports']),source_files_in_manifest=len(m['sources']),
        transfer_buffers_excluded_without_deletion=True,
        initial_archive_unchanged=True,numerical_scores_changed=False,model_calls=0,optimizer_updates=0,physics_ticks=0,
        manifest_SHA256=sha(out/'PUBLICATION_MANIFEST_ACTUAL.json')))
    print('FINAL_METADATA_ALIGNMENT',changes,'REPORTS',len(m['reports']),'SOURCES',len(m['sources']),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
