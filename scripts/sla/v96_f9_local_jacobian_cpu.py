"""Finite-difference the CPU action map at zero; no network/autodiff/optimizer."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.pi0292.eval_contract import matrix10
from v94_r4_experience_prepare import ref,write
import v96_f9_full_action_cpu as action


def run(root):
    baseline=np.zeros((40,10));baseline[:,3]=baseline[:,7]=1.;baseline[:,9]=.5
    results=[];eps=1e-6
    for label,rotvec in [('IDENTITY',[0.,0.,0.]),('TILTED',[.3,-.2,.4])]:
        b=baseline.copy();R=Rotation.from_rotvec(rotvec).as_matrix();b[:,3:9]=R[:2].reshape(6)
        b[:,:3]=[.35,.02,.74]
        J=np.zeros((7,7))
        for i in range(7):
            plus=np.zeros((40,7));minus=plus.copy();plus[0,i]=eps;minus[0,i]=-eps
            p=action.decode(b,plus)[0];m=action.decode(b,minus)[0]
            J[:3,i]=(p[:3]-m[:3])/(2*eps)
            dp=Rotation.from_matrix(R.T@matrix10(p)[:3,:3]).as_rotvec()
            dm=Rotation.from_matrix(R.T@matrix10(m)[:3,:3]).as_rotvec()
            J[3:6,i]=(dp-dm)/(2*eps)
            J[6,i]=.040*(p[9]-m[9])/(2*eps)
        expected=np.zeros((7,7));expected[:3,:3]=action.POSITION_BOUND_M*R
        expected[3:6,3:6]=action.ROTATION_BOUND_RAD*np.eye(3);expected[6,6]=action.JAW_BOUND_M
        error=float(np.max(np.abs(J-expected)))
        assert error<1e-8 and np.linalg.matrix_rank(J)==7
        results.append(dict(frame=label,jacobian=J.tolist(),expected=expected.tolist(),maximum_absolute_error=error,rank=7))
    p=root/'V96/F9_ZERO_JACOBIAN_CPU_ACTUAL.json';assert not p.exists()
    d=dict(schema='V96_F9_CPU_ACTION_ZERO_JACOBIAN',source=ref(Path(__file__)),
           action_map=ref(Path(action.__file__)),epsilon=eps,fixtures=results,
           no_dead_action_directions_in_mathematical_CPU_map=True,
           future_JAX_implementation_must_independently_verify_gradients_and_restore=True,
           not_real_head_gradient_or_training_qualification=True,
           candidate_bounds_not_physical_limits=True,model_calls=0,optimizer_updates=0,physics_ticks=0)
    write(p,d);print(json.dumps(dict(rank=[x['rank']for x in results],error=[x['maximum_absolute_error']for x in results])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
