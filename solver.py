"""First-order conservative finite volume solver for the 1D Euler equations."""
import numpy as np
from exact import star, sample, waves, checked_state, finite, check_gamma
from time import perf_counter

METHODS = ['Rusanov','HLL','HLLC','Godunov']
PROBLEMS = {
    'Sod': ([1,0,1],[.125,0,.1],.5,.2),
    'ModifiedSod': ([1,.75,1],[.125,0,.1],.3,.2),
    'StationaryContact': ([1,0,1],[.125,0,1],.5,.2),
    'StrongShock': ([1,0,1000],[1,0,.01],.5,.012),
    'MovingContact': ([1,.5,1],[.125,.5,1],.5,.2),
    'SmoothAdvection': ([1,.5,1],[1,.5,1],.5,1),
    'Uniform': ([1,.5,1],[1,.5,1],.5,.2)
}

def validate(w,g):
    checked_state(w,g)

def conserved(w,g=1.4):
    w=np.asarray(w,dtype=float)
    validate(w,g)
    rho,u,p=w.T
    with np.errstate(over='ignore', invalid='ignore'):
        momentum = rho*u
        energy = p/(g-1)+.5*rho*u**2
    return finite(np.stack([rho,momentum,energy],axis=-1),'conserved overflow')

def primitive(U,g=1.4):
    check_gamma(g)
    U=np.asarray(U,dtype=float)
    if U.ndim not in (1,2) or U.shape[-1]!=3 or U.size==0:
        raise ValueError('Expected conserved state shape (3,) or (N,3)')
    finite(U,'conserved input')
    rho,m,E=U.T
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        u=m/rho
        p=(g-1)*(E-.5*m*u)
    w=np.stack([rho,u,p],axis=-1)
    validate(w,g)
    return w

def sound_speed(w,g=1.4):
    w=checked_state(w,g)
    with np.errstate(over='ignore',divide='ignore'):
        a=np.sqrt(g*w[...,2]/w[...,0])
    finite(a,'sound speed overflow')
    if np.any(a<=0):
        raise ValueError('Degenerate sound speed')
    return a

def physical_flux(w,g=1.4):
    rho,u,p=np.asarray(w).T
    E=conserved(w,g)[...,2]
    with np.errstate(over='ignore',invalid='ignore'):
        result=np.stack([rho*u,rho*u*u+p,u*(E+p)],axis=-1)
    return finite(result,'physical flux overflow')

def flux(U,V,g,method):
    if type(method) is not int or method not in range(1,5):
        raise ValueError('Invalid flux method')
    U=np.asarray(U,dtype=float)
    V=np.asarray(V,dtype=float)
    if U.ndim!=2 or U.shape!=V.shape:
        raise ValueError('Flux requires matching (N,3) arrays')
    L=primitive(U,g)
    R=primitive(V,g)
    FL=physical_flux(L,g)
    FR=physical_flux(R,g)
    a=sound_speed(L,g)
    b=sound_speed(R,g)
    u=L[:,1]
    v=R[:,1]
    if method==1:
        alpha=np.maximum(abs(u)+a,abs(v)+b)
        return finite(.5*(FL+FR-alpha[:,None]*(V-U)),'Rusanov flux overflow'),0,0
    if method==4:
        p,s,it=star(L,R,g)
        return physical_flux(sample(L,R,p,s,np.zeros(len(L)),g),g),0,it
    sl=np.minimum(u-a,v-b)
    sr=np.maximum(u+a,v+b)
    H=(sr[:,None]*FL-sl[:,None]*FR+(sl*sr)[:,None]*(V-U))/(sr-sl)[:,None]
    H[sl>=0]=FL[sl>=0]
    H[sr<=0]=FR[sr<=0]
    if method==2:
        return finite(H,'HLL flux overflow'),0,0
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        dl=L[:,0]*(sl-u)
        dr=R[:,0]*(sr-v)
        sm=(R[:,2]-L[:,2]+dl*u-dr*v)/(dl-dr)
        ps=L[:,2]+dl*(sm-u)
        valid=(ps>0)&(sl<sm)&(sm<sr)&np.isfinite(sm)
        for W,Q,F,s in [(L,U,FL,sl),(R,V,FR,sr)]:
            rho,vel,p=W.T
            rs=rho*(s-vel)/(s-sm)
            Es=((s-vel)*Q[:,2]-p*vel+ps*sm)/(s-sm)
            Qs=np.stack([rs,rs*sm,Es],axis=1)
            valid &= (rs>0)&(Es-.5*rs*sm**2>0)&np.all(np.isfinite(Qs),axis=1)
            candidate=F+s[:,None]*(Qs-Q)
            if W is L:
                left_flux=candidate
            else:
                right_flux=candidate
        middle=(sl<0)&(sr>0)
        use=valid&middle
        left_star_mask=use&(sm>=0)
        right_star_mask=use&(sm<0)
        H[left_star_mask]=left_flux[left_star_mask]
        H[right_star_mask]=right_flux[right_star_mask]
    return finite(H,'HLLC flux overflow'),int(np.sum(middle&~valid)),0

def reference(name,edges,t,g):
    check_gamma(g)
    if name not in PROBLEMS:
        raise ValueError('Unknown benchmark')
    edges=np.asarray(edges,dtype=float)
    if edges.ndim!=1 or len(edges)<2 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges)>0):
        raise ValueError('Invalid reference mesh')
    if not np.isfinite(t) or t<0:
        raise ValueError('Invalid reference time')
    l,r,x0,_=PROBLEMS[name]
    dx=np.diff(edges)
    x=(edges[:-1]+edges[1:])/2
    if name=='SmoothAdvection':
        rho=1+.2*np.sin(2*np.pi*(x-.5*t))*np.sinc(dx)
        return conserved(np.stack([rho,np.full_like(x,.5),np.ones_like(x)],axis=1),g)
    if t==0:
        fraction=np.clip((x0-edges[:-1])/dx,0,1)
        return fraction[:,None]*conserved(l,g)+(1-fraction[:,None])*conserved(r,g)
    L=np.array([l],float)
    R=np.array([r],float)
    p,v,_=star(L,R,g)
    cuts=[edges[0],edges[-1]]
    for s in waves(l,r,p[0],v[0],g):
        pos=x0+t*s
        if edges[0]<pos<edges[-1]:
            cuts.append(pos)
    cuts=sorted(cuts)
    nodes,weights=np.polynomial.legendre.leggauss(8)
    out=np.zeros((len(x),3))
    for a,b in zip(cuts[:-1],cuts[1:]):
        low=np.maximum(edges[:-1],a)
        high=np.minimum(edges[1:],b)
        width=np.maximum(high-low,0)
        for node,weight in zip(nodes,weights):
            positions=(low+high)/2+width*node/2
            xi=(positions-x0)/t
            w=sample(np.repeat(L,len(x),axis=0),np.repeat(R,len(x),axis=0),np.full(len(x),p[0]),np.full(len(x),v[0]),xi,g)
            out+=conserved(w,g)*(width*weight/2)[:,None]
    return finite(out/dx[:,None],'reference overflow')

def solve(name,method,N=400,cfl=.5,g=1.4,final=None,xmin=0,xmax=1):
    check_gamma(g)
    if name not in PROBLEMS:
        raise ValueError('Unknown benchmark')
    if type(N) is not int or N<1 or type(method) is not int or method not in range(1,5) or not 0<cfl<=1 or not np.isfinite([xmin,xmax]).all() or not xmax>xmin:
        raise ValueError('Invalid configuration')
    if name=='SmoothAdvection' and not np.isclose(xmax-xmin,1.0,rtol=0,atol=1e-12):
        raise ValueError('SmoothAdvection requires a unit-length periodic domain')
    if name not in ('Uniform','SmoothAdvection') and not xmin < PROBLEMS[name][2] < xmax:
        raise ValueError('Initial discontinuity must be strictly inside the domain')
    final=PROBLEMS[name][3] if final is None else final
    if not np.isfinite(final) or final<0:
        raise ValueError('Invalid final time')
    edges=np.linspace(xmin,xmax,N+1)
    dx=(xmax-xmin)/N
    U=np.zeros((N+2,3))
    U[1:-1]=reference(name,edges,0,g)
    initial=U[1:-1].sum(axis=0)*dx
    il=np.zeros(3)
    ir=np.zeros(3)
    t=0.
    steps=rejected=fallback=iterations=0
    dts=[]
    cfls=[]
    start=perf_counter()
    minimum=primitive(U[1:-1],g).min(axis=0)
    while t<final:
        if name=='SmoothAdvection':
            U[0],U[-1]=U[-2],U[1]
        else:
            U[0],U[-1]=U[1],U[-2]
        w=primitive(U,g)
        speed=max(abs(w[:,1])+sound_speed(w,g))
        dt=min(cfl*dx/speed,final-t)
        F,fb,it=flux(U[:-1],U[1:],g,method)
        for retry in range(21):
            new=U[1:-1]-dt/dx*(F[1:]-F[:-1])
            try:
                wnew=primitive(new,g)
                break
            except ValueError:
                rejected+=1
                dt/=2
        else:
            raise ValueError('Step retries exhausted')
        if dt<=0 or t+dt==t:
            raise ValueError('Invalid time step')
        U[1:-1]=new
        il+=dt*F[0]
        ir+=dt*F[-1]
        t+=dt
        steps+=1
        fallback+=fb
        iterations+=it
        dts.append(dt)
        cfls.append(dt*speed/dx)
        minimum=np.minimum(minimum,wnew.min(axis=0))
    elapsed=perf_counter()-start
    Q=U[1:-1].sum(axis=0)*dx
    scale=np.maximum.reduce([np.ones(3),abs(initial),abs(Q),abs(il)+abs(ir)])
    error=abs(Q-initial-il+ir)/scale
    residual=Q-initial-il+ir
    exact=primitive(reference(name,edges,t,g),g)
    return (edges[:-1]+edges[1:])/2,primitive(U[1:-1],g),exact,dict(steps=steps,rejected=rejected,fallback=fallback,bisection_batch_iterations=iterations,exact_calls=steps if method==4 else 0,local_riemann_problems=steps*(N+1) if method==4 else 0,mean_batch_iterations=iterations/steps if steps else 0,initial=initial,total_final=Q,left_integral=il,right_integral=ir,residual=residual,seconds=elapsed,final=t,minrho=minimum[0],minp=minimum[2],conservation=error,dt_min=min(dts,default=0),dt_max=max(dts,default=0),dt_mean=np.mean(dts) if dts else 0,cfl_max=max(cfls,default=0))
