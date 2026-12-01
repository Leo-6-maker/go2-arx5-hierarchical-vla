"""Fixed NumPy local motion residual and one cubic-eight basis; no models."""
import hashlib
import numpy as np

ALPHAS=(1.,.5,.25,.125,.0625,0.)
POSITION_BOUND=.020
ROTATION_BOUND=np.deg2rad(5.)
JAW_ATOL_M=1e-12
RIDGE=1e-8


def exp(w):
    w=np.asarray(w,float);theta=np.linalg.norm(w)
    x,y,z=w;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    a=1-theta**2/6+theta**4/120 if theta<1e-6 else np.sin(theta)/theta
    b=.5-theta**2/24+theta**4/720 if theta<1e-6 else (1-np.cos(theta))/theta**2
    return np.eye(3)+a*K+b*K@K


def log(R):
    # All evaluated motion corrections are small; robust near-pi handling
    # remains explicit for diagnosis, rather than clipping action vectors.
    R=np.asarray(R,float);c=float(np.clip((np.trace(R)-1)/2,-1,1));t=float(np.arccos(c))
    v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
    if t<1e-7:return v*(.5+t*t/12)
    if np.pi-t<1e-6:
        vals,vec=np.linalg.eigh((R+R.T)/2);axis=vec[:,np.argmax(vals)]
        if np.dot(axis,v)<0:axis=-axis
        return axis*t
    return v*t/(2*np.sin(t))


def basis():
    knots=np.array([0,0,0,0,.2,.4,.6,.8,1,1,1,1],float);times=np.arange(40)/39
    B=np.zeros((40,11))
    for k,t in enumerate(times):
        for i in range(11):B[k,i]=float(knots[i]<=t<knots[i+1])
    for d in range(1,4):
        C=np.zeros((40,11-d))
        for i in range(11-d):
            a=knots[i+d]-knots[i];b=knots[i+d+1]-knots[i+1]
            if a:C[:,i]+=(times-knots[i])/a*B[:,i]
            if b:C[:,i]+=(knots[i+d+1]-times)/b*B[:,i+1]
        B=C
    B[-1]=0;B[-1,-1]=1
    # c0=c1=c6=c7=0 enforces endpoint value and analytic derivative zero.
    A=B[:,2:6];P=A@np.linalg.pinv(A,rcond=1e-12)
    assert np.array_equal(A[[0,-1]],np.zeros((2,4)))
    assert np.allclose(P@P,P,atol=1e-12,rtol=0)
    return B,A,P


def residual(base,value,matrix10):
    B=matrix10(base);V=matrix10(value);z=np.zeros((40,6))
    for k in range(40):
        z[k,:3]=B[k,:3,:3].T@(V[k,:3,3]-B[k,:3,3])
        z[k,3:]=log(B[k,:3,:3].T@V[k,:3,:3])
    return z


def apply(base,z,alpha,matrix10):
    if alpha==0 or not np.any(z):return base.copy() # exact bypass, no SO(3) normalization
    q=np.asarray(z,float)*alpha
    if not np.isfinite(q).all():raise ValueError('NONFINITE_MOTION_RESIDUAL')
    if np.any(np.linalg.norm(q[:,:3],axis=1)>POSITION_BOUND*(1+1e-12)):raise ValueError('MOTION_POSITION_SUPPORT_20MM')
    if np.any(np.linalg.norm(q[:,3:],axis=1)>ROTATION_BOUND*(1+1e-12)):raise ValueError('MOTION_ROTATION_SUPPORT_5DEG')
    output=base.copy();B=matrix10(base)
    for k in range(40):
        if not np.any(q[k]):continue
        output[k,:3]+=B[k,:3,:3]@q[k,:3]
        output[k,3:9]=(B[k,:3,:3]@exp(q[k,3:]))[:2,:3].reshape(6)
    assert np.array_equal(output[:,9],base[:,9])
    return output


def fit(z,mask,representation):
    # Unsupported suffix has a structural zero residual, never a Teacher label.
    if representation=='POINTWISE':
        return np.where(mask[:,None],z,0.)
    _,A,_=basis();S=A[mask];target=z[mask]
    return A@np.linalg.solve(S.T@S+RIDGE*np.eye(4),S.T@target)


def select(grid):
    """Only gate/jaw results enter this deployable selector, never labels/errors."""
    passed=[r for r in grid if r['original_pass']and r['jaw_isolated']]
    return max(passed,key=lambda r:r['alpha'])if passed else None


def contract():
    B,A,P=basis()
    return dict(schema='V911_FIXED_MOTION_METHOD_BEFORE_CANDIDATE_SCORING',
        alphas=list(ALPHAS),alpha_zero_direct_bitwise_bypass=True,
        jaw_compiled_numeric_atol_m=JAW_ATOL_M,jaw_compiled_bitwise_also_reported=True,
        position_bound_m=POSITION_BOUND,rotation_bound_rad=float(ROTATION_BOUND),
        basis_order=3,coefficients_per_channel=8,free_coefficients=[2,3,4,5],
        knots=[0,0,0,0,.2,.4,.6,.8,1,1,1,1],time_s=(np.arange(40)*.05).tolist(),
        basis_matrix=B.tolist(),free_matrix=A.tolist(),projection=P.tolist(),
        matrix_SHA256=hashlib.sha256(B.tobytes()+A.tobytes()+P.tobytes()).hexdigest(),
        svd_rcond=1e-12,oracle_coefficient_ridge=RIDGE,
        oracle_fits_per_representation=2,oracle_recipes=['NOMINAL_INTERVAL_START_TARGET','ONE_COMPILED_BASELINE_ERROR_CORRECTION'],
        oracle_max_nonzero_candidates_per_representation=10,
        per_state_fitting_not_model_training=True,
        selector_reads_labels=False,score='ALL_ORIGINAL_VALID_P10_INTERVAL_START_POSITION_RMS_FALLBACK_INCLUDED',
        split='DEVELOP42_G02_THEN_ONCE_EXPOSED_G01_12_OLD78_NO_FIT',
        unknown_history_never_filled=True,compiled_error_population_always_explicit=True,
        source_progress='INVERT_EXPORTED_ORIGINAL_KNOT_ATOMS_AT_REAL_P10_TIMES_OR_NATIVE_EXACT_IDENTITY',
        unchanged_execution='ORIGINAL_LINEAR_SLerp_NO_C2_EXECUTION_CLAIM')
