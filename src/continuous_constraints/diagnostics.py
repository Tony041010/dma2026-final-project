"""Privileged exact population moments for the selected affine Gaussian oracle.

These are diagnostic recurrences for implemented discrete updates, not samplers.
They use true covariance and incur additional reference algebra outside sampler cost.
"""
import math
import numpy as np


def gaussian_w1(mean: float, variance: float, target_mean: float, target_variance: float) -> float:
    delta_mean = abs(mean-target_mean)
    delta_std = abs(math.sqrt(max(0.,variance))-math.sqrt(target_variance))
    if delta_std < 1e-14:
        return delta_mean
    ratio = delta_mean/delta_std
    return delta_std*math.sqrt(2/math.pi)*math.exp(-ratio*ratio/2)+delta_mean*math.erf(ratio/math.sqrt(2))


def oracle_moments(rho: float, b: float, steps: int) -> dict:
    sigma = np.array([[1.,rho],[rho,1.]])
    eye = np.eye(2)
    p = np.diag([0.,1.])
    anchor = np.array([b,0.])
    ode_map = eye.copy()
    fixed_map, fixed_mean = eye.copy(),np.zeros(2)
    identity_map = eye.copy()
    flower_cov,flower_mean = eye.copy(),np.zeros(2)
    for i in range(steps):
        t,s = i/steps,(i+1)/steps
        var = (1-t)**2*eye+t*t*sigma
        h = np.linalg.solve(var,t*sigma-(1-t)*eye).T
        d = np.linalg.solve(var,t*sigma).T
        ode_map = (eye+(s-t)*h)@ode_map
        fixed_map = (1-s)*eye+s*p@d@fixed_map
        fixed_mean = s*(p@d@fixed_mean+anchor)
        identity_map = (1-s)*eye+s*d@identity_map
        nu2 = (1-t)**2/(t*t+(1-t)**2)
        flower_mean = s*(p@d@flower_mean+anchor)
        flower_cov = (1-s)**2*eye+s*s*(p@d@flower_cov@d.T@p+nu2*p)
    raw = {'M0':(np.zeros(2),ode_map@ode_map.T),
           'M1':(anchor,p@ode_map@ode_map.T@p),
           'M3-base':(fixed_mean,fixed_map@fixed_map.T),
           'M3-unsteered':(np.zeros(2),identity_map@identity_map.T),
           'F0':(flower_mean,flower_cov),
           'R0':(np.array([b,rho*b]),np.diag([0.,1-rho*rho])),
           'R1':(np.array([b,rho*b]),np.diag([0.,1-rho*rho]))}
    return {key:{'mean':mean.tolist(),'covariance':cov.tolist(),
                 'free_W1_population':gaussian_w1(mean[1],cov[1,1],rho*b,1-rho*rho),
                 'free_W2_population':float(np.hypot(mean[1]-rho*b,np.sqrt(cov[1,1])-np.sqrt(1-rho*rho)))}
            for key,(mean,cov) in raw.items()}
