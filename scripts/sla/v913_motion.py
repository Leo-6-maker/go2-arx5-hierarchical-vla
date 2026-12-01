"""V9.13 fixed full/local motion operators. No model calls on import."""
import hashlib
import numpy as np
import v911_motion as old

PLAN = 'b4a4e515f5ec1c3333bd1808a47836c5afd5f5da'
REPRESENTATIONS = ('POINTWISE', 'FULL_CUBIC8', 'LOCAL_CUBIC8')
ALPHAS = old.ALPHAS


def basis(local=False):
    knots = np.array([0, 0, 0, 0, .2, .4, .6, .8, 1, 1, 1, 1], float)
    times = np.arange(40) * .05 / (.5 if local else 1.95)
    B = ((times[:, None] >= knots[:-1]) & (times[:, None] < knots[1:])).astype(float)
    for d in range(1, 4):
        C = np.zeros((40, 11-d))
        for i in range(11-d):
            a, b = knots[i+d]-knots[i], knots[i+d+1]-knots[i+1]
            if a: C[:, i] += (times-knots[i])/a * B[:, i]
            if b: C[:, i] += (knots[i+d+1]-times)/b * B[:, i+1]
        B = C
    B[np.isclose(times, 1, atol=1e-14, rtol=0)] = 0
    B[np.isclose(times, 1, atol=1e-14, rtol=0), -1] = 1
    B[times > 1] = 0
    A = B[:, 2:6]
    P = A @ np.linalg.pinv(A, rcond=1e-12)
    if local:
        assert not np.any(A[10:]) and not np.any(P[10:])
    assert np.allclose(P@P, P, atol=1e-12, rtol=0)
    return B, A, P


def project(z, representation):
    if representation == 'POINTWISE': return np.asarray(z).copy()
    return basis(representation == 'LOCAL_CUBIC8')[2] @ z


def fit(z, mask, representation):
    if representation == 'POINTWISE': return np.where(mask[:, None], z, 0.)
    A = basis(representation == 'LOCAL_CUBIC8')[1]
    S = A[mask]
    return A @ np.linalg.solve(S.T@S + 1e-8*np.eye(4), S.T@z[mask])


def contract():
    result = dict(plan_SHA=PLAN, representations=list(REPRESENTATIONS),
                  alphas=list(ALPHAS), first_comparison_changes_only_time_support=True,
                  degree=3, free_coefficients=[2, 3, 4, 5], rcond=1e-12, ridge=1e-8,
                  runtime_selector='ORIGINAL_FULL_L1_AND_JAW11_MAX_ALPHA_NO_LABELS_NO_RAW_FILTER',
                  projection_solver='scipy.optimize.SLSQP', maxiter=500, ftol=1e-9,
                  projection_start='B0_ZERO', projection_position_frame='policy SI metres',
                  projection_objective='actual supported interval-start P10 position target at nominal grid plus1e-8 full residual square; compiled target error decides W*',
                  projection_constraints='original raw speed and zero-velocity endpoint acceleration;20mm support; true past seam/fullL1 checked by actual compiler, not assumed convex',
                  projection_rotation_jaw='B0', candidate_count_per_new_row=41,
                  candidate_order='representation order;recipe0/1;alpha descending;translation LOCAL/FREE;alpha descending;B0',
                  W_star_tie_break='exact score then presealed candidate ID',
                  zero_new_models=True, zero_training=True, zero_integration=True)
    for name, local in [('full', False), ('local', True)]:
        B, A, P = basis(local)
        result[name] = dict(B=B.tolist(), A=A.tolist(), P=P.tolist(),
                            matrix_SHA256=hashlib.sha256(B.tobytes()+A.tobytes()+P.tobytes()).hexdigest())
    return result
