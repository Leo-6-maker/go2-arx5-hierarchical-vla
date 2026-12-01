"""Qualify cold metadata refresh using the real native entry, without execution."""
import argparse
from pathlib import Path
from v94_r4_experience_prepare import read,ref,write
from v914_resource_rebind import fresh
import v914_f1_run as runner


def run(root):
    original=root/'V914/F1_ONLY_TECH02'
    target=fresh(root,original,'F1_ONLY_TECH02_RESOURCE_CPU_01',Path(runner.__file__),complete_site=False)
    old=read(original/'PREPARED_ENTRY.json');new=read(target/'PREPARED_ENTRY.json')
    assert [x['id']for x in old['cases']]==[x['id']for x in new['cases']]
    same=['frozen_files','model_path','mobile_condition','multitask_geometry','language',
          'comparison_policy_seed','new_model_generations_budget','v914_scientific_condition','v914_roster']
    for a,b in zip(old['cases'],new['cases']):
        before=read(Path(a['spec']['path']));after=read(Path(b['spec']['path']))
        assert all(before[k]==after[k]for k in same)
    for row in [new['parent'],new['worker']]+[x['spec']for x in new['cases']]:
        assert ref(Path(row['path']))==row
    assert not(target/'NATIVE_CPU_QUALIFICATION_ACTUAL.json').exists()
    assert not any(target.glob('**/EXECUTION_SPEC.json'))
    assert not any(target.glob('**/NATIVE_REQUEST.json'))
    assert not any(target.glob('**/LEASE.json'))
    assert not(target/'COMPONENT_CALLS.jsonl').exists()
    _,source=runner.bound_run(target.name)
    assert "root/'V914/"+target.name+"'"in source
    write(target/'COLD_REBIND_CPU_ACTUAL.json',dict(passed=True,
        real_native_preflights=2,prepared=ref(target/'PREPARED_ENTRY.json'),
        original_approved_card_ids_and_pins_preserved=True,unchanged_case_fields=same,
        existing_dispatcher_binding_passed=True,incomplete_site_not_native_admitted=True,
        physics_starts=0,physics_ticks=0,model_calls=0,optimizer_updates=0,
        actual_site_resource_gate_still_required=True,source=ref(Path(__file__))))
    print('V914_COLD_RESOURCE_REBIND_REAL_NATIVE_CPU_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
