"""NumPy-only fixed D1 intervention and causal response port; no fitting."""
import numpy as np
from v911_motion import log


def bump():
    t=np.arange(40)*.05;u=np.clip(np.where(t<=.5,2*t,2*(1-t)),0,1)
    return np.where(t<=1,3*u*u-2*u*u*u,0.)


def base6(row,tick):
    if row['native_end_step']!=tick:raise ValueError('CURRENT_BASE6_TICK_REQUIRED')
    M=np.asarray(row['measured_MPC_mount'],float);v=np.asarray(row['qvel'],float)
    R=M[:3,:3];yaw=np.arctan2(R[1,0],R[0,0]);pitch=np.arctan2(-R[2,0],np.hypot(R[0,0],R[1,0]))
    roll=np.arctan2(R[2,1],R[2,2]);velocity=v[:3]+R@np.cross(v[3:6],[-.02557,0,.04232])
    c,s=np.cos(yaw),np.sin(yaw);xy=np.array([[c,s],[-s,c]])@velocity[:2]
    return np.r_[M[2,3],pitch,roll,xy,v[5]]


def features(actual,measured_jaw,previous,command,six):
    return np.r_[actual[:3,3],log(actual[:3,:3]),measured_jaw,
                 command[:3,3]-actual[:3,3],log(command[:3,:3]@actual[:3,:3].T),previous,six]


def forecast(arrays,arm,h,x):
    prefix=f'{arm}_{h}_';z=(x-arrays[prefix+'mean'])/arrays[prefix+'scale']
    p=np.r_[1.,z]@arrays[prefix+'coef'];d=float(np.min(np.linalg.norm(arrays[prefix+'train_z']-z,axis=1)))
    return dict(predicted_delta_TCP_world_m=p.tolist(),NN_distance=d,
                in_support=bool(d<=float(arrays[prefix+'NN95'])))
