"""Exact ideal-gas Riemann solution, Toro chapter 4. Arrays are face states."""
import numpy as np

def check_gamma(g):
    if not np.isscalar(g) or not np.isfinite(g) or g<=1:
        raise ValueError('Gamma must be finite and > 1')

def finite(value, message):
    if not np.all(np.isfinite(value)):
        raise ValueError(message)
    return value

def checked_state(w,g):
    check_gamma(g)
    w=np.asarray(w,dtype=float)
    if w.ndim not in (1,2) or w.shape[-1]!=3 or w.size==0:
        raise ValueError('Expected primitive shape (3,) or (N,3)')
    finite(w,'Nonfinite primitive state')
    if np.any(w[...,0]<=0) or np.any(w[...,2]<=0):
        raise ValueError('Density and pressure must be positive')
    return w

def pressure_function(p, w, g):
    w=checked_state(w,g)
    p=np.asarray(p,dtype=float)
    if np.any(p<0) or not np.all(np.isfinite(p)):
        raise ValueError('Invalid trial pressure')
    if p.shape!=w.shape[:-1] and p.ndim!=0:
        raise ValueError('Mismatched trial pressure shape')
    return _pressure_function(p,w,g)

def _pressure_function(p,w,g):
    rho,u,q = w.T
    a = np.sqrt(g*q/rho)
    A = 2/((g+1)*rho)
    B = (g-1)/(g+1)*q
    shock = (p-q)*np.sqrt(A/(p+B))
    rare = 2*a/(g-1)*((p/q)**((g-1)/(2*g))-1)
    return finite(np.where(p>q, shock, rare),'Pressure function overflow')

def star(left,right,g):
    """Bracket and bisect the positive pressure root for all faces."""
    left=checked_state(left,g)
    right=checked_state(right,g)
    if left.ndim!=2 or left.shape!=right.shape:
        raise ValueError('Matching Riemann batches required')
    al = np.sqrt(g*left[:,2]/left[:,0])
    ar = np.sqrt(g*right[:,2]/right[:,0])
    finite(al,'Left sound speed overflow')
    finite(ar,'Right sound speed overflow')
    jump = finite(right[:,1]-left[:,1],'Velocity jump overflow')
    if np.any(jump >= 2*(al+ar)/(g-1)):
        raise ValueError("Vacuum")
    lo = np.zeros(len(left))
    hi = np.maximum(left[:,2],right[:,2])
    for _ in range(100):
        residual = _pressure_function(hi,left,g)+_pressure_function(hi,right,g)+jump
        if np.all(residual>=0):
            break
        hi = np.where(residual<0,2*hi,hi)
    else:
        raise ValueError("Root bracket failed")
    for iteration in range(1,101):
        p = (lo+hi)/2
        fl = _pressure_function(p,left,g)
        fr = _pressure_function(p,right,g)
        residual = fl+fr+jump
        if np.all(np.abs(residual)<=1e-10*(1+al+ar+np.abs(jump))):
            return finite(p,'Star pressure overflow'),finite((left[:,1]+right[:,1]+fr-fl)/2,'Star velocity overflow'),iteration
        lo = np.where(residual<0,p,lo)
        hi = np.where(residual>=0,p,hi)
    raise ValueError("Root convergence failed")

def sample(left,right,p,v,xi,g):
    """Sample at similarity coordinate xi; sign reflects right/left waves."""
    left=checked_state(left,g)
    right=checked_state(right,g)
    p=np.asarray(p,dtype=float)
    v=np.asarray(v,dtype=float)
    xi=np.asarray(xi,dtype=float)
    if left.ndim!=2 or left.shape!=right.shape or any(a.shape!=(len(left),) for a in (p,v,xi)):
        raise ValueError('Invalid sampling shapes')
    for a in (p,v,xi):
        finite(a,'Nonfinite sampling input')
    if np.any(p<=0):
        raise ValueError('Nonpositive star pressure')
    result = np.empty_like(left)
    for w,sign,mask in [(left,-1,xi<=v),(right,1,xi>v)]:
        rho,u,q = w.T
        a = np.sqrt(g*q/rho)
        ratio = p/q
        shock = p>q
        beta = (g-1)/(g+1)
        rs = np.where(shock,rho*(ratio+beta)/(beta*ratio+1),rho*ratio**(1/g))
        head = u+sign*a
        tail = v+sign*a*(p/q)**((g-1)/(2*g))
        speed = u+sign*a*np.sqrt((g+1)/(2*g)*ratio+(g-1)/(2*g))
        outer = np.where(shock,sign*(xi-speed)>=0,sign*(xi-head)>=0)
        fan = (~shock)&(~outer)&(sign*(xi-tail)>0)
        uf = 2/(g+1)*(xi-sign*a+(g-1)/2*u)
        af = 2/(g+1)*(a+sign*(xi-u)*(g-1)/2)
        af = np.where(fan,af,a)
        state = np.stack([rs,v,p],axis=1)
        state[outer] = w[outer]
        state[fan] = np.stack([rho*(af/a)**(2/(g-1)),uf,q*(af/a)**(2*g/(g-1))],axis=1)[fan]
        result[mask] = state[mask]
    return checked_state(result,g)

def waves(left,right,p,v,g):
    speeds = [v]
    for w,sign in [(left,-1),(right,1)]:
        rho,u,q=w
        a=np.sqrt(g*q/rho)
        if p>q:
            speeds.append(u+sign*a*np.sqrt((g+1)/(2*g)*p/q+(g-1)/(2*g)))
        else:
            speeds.extend([u+sign*a,v+sign*a*(p/q)**((g-1)/(2*g))])
    return sorted(speeds)
