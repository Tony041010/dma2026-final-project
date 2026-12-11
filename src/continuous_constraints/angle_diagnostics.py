"""Privileged analytic affine-Gaussian discrete population recurrences (zero mean)."""
import numpy as np
from .constraints import Affine
from .gaussian import Gaussian
from .angle_metrics import moment_w2


def projection_map(c: Affine) -> tuple[np.ndarray, np.ndarray]:
    return c.null_projector, c.origin


def split_map(families: tuple[Affine, ...], sweeps: int) -> tuple[np.ndarray, np.ndarray]:
    p, q = np.eye(4), np.zeros(4)
    for _ in range(sweeps):
        for c in families:
            f,g = projection_map(c)
            p,q = f@p, f@q+g
    return p,q


def population(data: Gaussian, canonical: Affine, supplied: Affine,
               families: tuple[Affine, ...], steps: int, sweeps: tuple[int, ...]) -> dict:
    eye = np.eye(4)
    maps = {'M3-base':projection_map(supplied),'M3-unsteered':(eye,np.zeros(4))}
    maps.update({f'M5-S{s}':split_map(families,s) for s in sweeps})
    states = {k:(eye.copy(),np.zeros(4)) for k in maps}
    ode = eye.copy()
    fm,fc = np.zeros(4),eye.copy()
    p,q = projection_map(supplied)
    for i in range(steps):
        t,s = i/steps,(i+1)/steps
        variance = (1-t)**2*eye+t*t*data.covariance
        h = np.linalg.solve(variance,t*data.covariance-(1-t)*eye).T
        d = np.linalg.solve(variance,t*data.covariance).T
        ode = (eye+(s-t)*h)@ode
        for key,(f,g) in maps.items():
            a,b = states[key]
            states[key] = ((1-s)*eye+s*f@d@a,s*(f@d@b+g))
        fm = s*(p@d@fm+q)
        nu2 = (1-t)**2/(t*t+(1-t)**2)
        fc = (1-s)**2*eye+s*s*(p@d@fc@d.T@p.T+nu2*p)
    raw = {k:(b,a@a.T) for k,(a,b) in states.items()}
    raw.update(M0=(np.zeros(4),ode@ode.T),M1=(q,p@ode@ode.T@p.T),F0=(fm,fc))
    tm,tc = data.conditional(canonical)
    raw.update(R0=(tm,tc),R1=(tm,tc))
    return {k:{'mean':m,'covariance':v,
               'free_W2_population':moment_w2(m[2:],v[2:,2:],tm[2:],tc[2:,2:]),
               'normal_rms_population':float(np.sqrt(max(0.,np.sum((m[:2]-canonical.b)**2)+np.trace(v[:2,:2]))))}
            for k,(m,v) in raw.items()}
