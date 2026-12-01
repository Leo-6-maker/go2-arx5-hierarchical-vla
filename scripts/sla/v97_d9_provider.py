"""Keep frozen V96 prediction AST; bind new actually approved D9 scope only."""
import inspect
from pathlib import Path
import v96_f7b_provider as prior

source=inspect.getsource(prior.Provider.__init__)
before="assert grant['actual_grant']and grant['plan_SHA']=='1b8072ae8484c16a6801aa449219ae0056f784f8'"
after="assert grant['actual_grant']and ((grant.get('V910_actual_task_grant') and grant['approved_proposal_SHA']=='c74b489d9057ae519a71d0b4231a2fd3b0894cbc') or (grant.get('V99_A2_actual_scientific_grant') and grant['approved_proposal_SHA']=='b1705aa452662f331a28ccfd8487cca32cc77c3c') or (grant.get('V99_actual_scientific_grant') and grant['approved_proposal_SHA']=='0c9dcca668320a3dfdbc4655c1cbb61d5e934ca5') or (grant.get('approved_plan_SHA')=='f4d3d07643cc294998020aa0e42701ccb366f671' and grant['V97_actual_scientific_grant']))"
assert source.count(before)==1;source=source.replace(before,after)
before="assert role['caps']==grant['callable_caps']and role['caps']['requests']<=1920 and role['caps']['components']<=5760"
after="assert (grant.get('V910_actual_task_grant') and role['caps']==grant['finite_callable_caps'] and role['caps']['requests']==40 and role['caps']['components']==120) or (grant.get('V99_A2_actual_scientific_grant') and role['caps']==dict(requests=120,components=360,GPU_seconds=5400)) or (grant.get('V99_actual_scientific_grant') and role['caps']==dict(requests=40,components=120,GPU_seconds=1800)) or (role['caps']==dict(requests=120,components=360,GPU_seconds=6000) and ((grant['D9_combo_queries']==120 and grant['D9_components']==360) or (grant.get('clock_successor_explicitly_approved') and grant['D9_combo_queries']==160 and grant['D9_components']==480)))"
assert source.count(before)==1;source=source.replace(before,after)
import textwrap
namespace=dict(prior.__dict__);exec(compile(textwrap.dedent(source),'<V97-provider-initializer-scope-only>','exec'),namespace)


class Provider(prior.Provider):
    __init__=namespace['__init__']


assert Provider.predict is prior.Provider.predict
