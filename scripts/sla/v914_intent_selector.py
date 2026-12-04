"""Versioned one-factor score-target correction of the frozen live selector.

The legacy selector stays immutable. CONTROL_REFERENCE is an equivalence mode,
not a new deployment. PHYSICAL_INTENT changes only the translation error target.
Additional private snapshots only record existing link inputs and program poses.
"""
import inspect
from pathlib import Path
import textwrap
import numpy as np
import v914_live_selector as legacy

LEGACY_SHA256='716d2014aafa894db8433d8ce685322746b62143667d30ecd0bf14ccfe197bc6'
assert legacy.sha(Path(legacy.__file__))==LEGACY_SHA256


class IntentSelector(legacy.Selector):
    def __init__(self,model_pin,arm,original,*,goal_space='PHYSICAL_INTENT'):
        assert goal_space in ('PHYSICAL_INTENT','CONTROL_REFERENCE')
        super().__init__(model_pin,arm,original)
        self.goal_space=goal_space

    def score_goal(self,actual,reference,baseline_control_goal):
        if self.goal_space=='CONTROL_REFERENCE':return baseline_control_goal
        return baseline_control_goal+(actual[:3,3]-reference[:3,3])


source=textwrap.dedent(inspect.getsource(legacy.Selector.__call__))
replacements=[
    ('future-world[h//50,:3,3]','future-self.score_goal(actual,reference,world[h//50,:3,3])'),
    ('baseline,be,bs=self.original(adapter,prepared,sample,reference,response)',
     "history_snapshot=[dict(end_native_step=x.get('end_native_step'),pose=np.asarray(x.get('pose')).tolist())for x in getattr(adapter,'reference_history',[])[-2:]]\n    baseline,be,bs=self.original(adapter,prepared,sample,reference,response)"),
    ('actual_native_step=tick,raw_B0_action=action,converted_action=converted,selected_d_m=chosen[\'d_m\'],',
     "actual_native_step=tick,raw_B0_action=action,converted_action=converted,selected_d_m=chosen['d_m'],\n        score_goal_space=self.goal_space,baseline_control_P11_world=world.tolist(),\n        actual_TCP_world=actual.tolist(),accepted_reference_TCP_world=reference.tolist(),\n        original_link_reference_history_last2=history_snapshot,\n        original_selector_source_SHA256=LEGACY_SHA256,")]
for before,after in replacements:
    assert source.count(before)==1,(before,source.count(before));source=source.replace(before,after)
namespace=dict(legacy.__dict__,__file__=__file__,LEGACY_SHA256=LEGACY_SHA256)
exec(compile(source,'<immutable-legacy-selector-one-score-target-and-private-observability>','exec'),namespace)
IntentSelector.__call__=namespace['__call__']
