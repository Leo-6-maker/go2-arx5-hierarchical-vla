"""Causal base6 from the already-written current native boundary sample only."""
import json
from pathlib import Path
import numpy as np


ORDER=('mount_height','pitch','roll','vx_yaw_world','vy_yaw_world','wz_body')


def from_record(record,native_step):
    if record['native_end_step']!=native_step:raise ValueError('BASE6_CURRENT_OBSERVATION_TICK_MISMATCH')
    M=np.asarray(record['measured_MPC_mount'],float);v=np.asarray(record['qvel'],float)
    if M.shape!=(4,4)or v.ndim!=1 or len(v)<6 or not np.isfinite(M).all()or not np.isfinite(v).all():
        raise ValueError('BASE6_CURRENT_MEASUREMENT_INVALID')
    # Same archived V98 definition; no target, phase, future ACK, or finite
    # difference. The ROS mount observation can be delayed but is already known.
    from scipy.spatial.transform import Rotation
    yaw,pitch,roll=Rotation.from_matrix(M[:3,:3]).as_euler('ZYX')
    imu=np.array([-.02557,0.,.04232]);velocity=v[:3]+M[:3,:3]@np.cross(v[3:6],imu)
    c,s=np.cos(yaw),np.sin(yaw);xy=np.array([[c,s],[-s,c]])@velocity[:2]
    return np.array([M[2,3],pitch,roll,xy[0],xy[1],v[5]],np.float64)


def from_current_history(path,native_step):
    """Call before sending the current query, with physics paused at that tick."""
    lines=Path(path).read_text().splitlines()
    if not lines:raise ValueError('BASE6_CURRENT_MEASUREMENT_MISSING')
    return from_record(json.loads(lines[-1]),native_step)


def normalize(value,mean,std):
    a=(np.asarray(value,np.float64)-mean)/std
    if a.shape[-1]!=6 or not np.isfinite(a).all():raise ValueError('BASE6_NORMALIZATION')
    return a.astype(np.float32)
