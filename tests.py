import numpy as np
from solver import *
from analysis import experiment

def check():
    w=np.array([1.,2.,1.])
    U=conserved(w)
    np.testing.assert_allclose(U,[1,2,4.5])
    np.testing.assert_allclose(primitive(U),w)
    np.testing.assert_allclose(physical_flux(w),[2,5,11])
    np.testing.assert_allclose(sound_speed(w),1.1832159566199232)
    for bad in [[0,0,1],[1,0,-1],[1,np.nan,1]]:
        try:
            conserved(bad)
        except ValueError:
            continue
        raise AssertionError('Invalid state accepted')
    print('Physical model passed')
    p,v,_=star(np.array([[1.,0,1]]),np.array([[.125,0,.1]]),1.4)
    np.testing.assert_allclose(p,.303130178,rtol=1e-8)
    np.testing.assert_allclose(v,.92745262,rtol=1e-8)
    print('Sod star passed')
    for m in range(1,5):
        for vel in [-2.,0.,2.]:
            w=np.array([[1.,vel,1.]])
            F,_,_=flux(conserved(w),conserved(w),1.4,m)
            np.testing.assert_allclose(F,physical_flux(w),atol=1e-8)
        for name in PROBLEMS:
            x,w,e,s=solve(name,m,100)
            assert max(s['conservation'])<1e-10
            assert s['minrho']>0 and s['minp']>0
            assert s['final']==PROBLEMS[name][3]
            if name=='Uniform' or (name=='StationaryContact' and m>=3):
                np.testing.assert_allclose(w,e,atol=1e-7)
        errors=[]
        for n in [100,200,400]:
            x,w,e,s=solve('SmoothAdvection',m,n)
            errors.append(np.mean(abs(w[:,0]-e[:,0])))
        assert errors[0]/errors[1]>1.5 and errors[1]/errors[2]>1.5
        print(METHODS[m-1], 'consistency, uniform, benchmarks, positivity, conservation, final time, smooth convergence passed',errors)
    edges=np.array([0.,.6,1.])
    q=reference('Sod',edges,0,1.4)
    np.testing.assert_allclose(q[0],(5*conserved([1,0,1])+conserved([.125,0,.1]))/6)
    L=conserved(np.array([[1.,-2.,.4]]))
    R=conserved(np.array([[1.,2.,.4]]))
    _,fallback,_=flux(L,R,1.4,3)
    assert fallback==1
    print('Cut cell and fallback passed')
if __name__=='__main__':
    check()

def reject(func,*args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError('Expected ValueError for '+func.__name__)

def revision_checks():
    from exact import pressure_function
    for speed in [-2.,0.]:
        w=np.array([1.,speed,1.])
        np.testing.assert_allclose(primitive(conserved(w)),w)
    reject(conserved,[1e308,2,1])
    reject(conserved,[1,0,1],1)
    reject(conserved,[1,0,1],float('nan'))
    reject(conserved,[1,2])
    reject(primitive,[[1,2]])
    q=np.array([[1.,0.,2.5]])
    reject(flux,q,q,1.4,99)
    reject(flux,q,q[0],1.4,1)
    reject(solve,'Sod',1,0)
    reject(solve,'Sod',1,10,0)
    reject(solve,'bad',1)
    reject(star,np.array([[1.,-10,1]]),np.array([[1.,10,1]]),1.4)
    L=np.array([[1.,0,1000]])
    R=np.array([[1.,0,.01]])
    p,v,_=star(L,R,1.4)
    # Toro strong blast test: rounded independent tabulated star values.
    np.testing.assert_allclose(p,460.894,rtol=2e-6)
    np.testing.assert_allclose(v,19.5975,rtol=3e-6)
    residual=pressure_function(p,L,1.4)+pressure_function(p,R,1.4)
    np.testing.assert_allclose(residual,0,atol=1e-8)
    # Reflection symmetry exchanges left and right shock/rarefaction.
    for xi in [-50.,-20.,-10.,0.,10.,25.,50.]:
        a=sample(L,R,p,v,np.array([xi]),1.4)
        b=sample(R,L,p,-v,np.array([-xi]),1.4)
        b[:,1]*=-1
        np.testing.assert_allclose(a,b,atol=1e-8)
    # Analytic moving contact cell average: interface at x=.6 at t=.2.
    q=reference('MovingContact',np.array([.55,.65]),.2,1.4)
    np.testing.assert_allclose(q[0],.5*(conserved([1,.5,1])+conserved([.125,.5,1])),atol=1e-8)
    x,w,e,s=solve('SmoothAdvection',3,100)
    np.testing.assert_allclose(s['left_integral'],s['right_integral'],atol=1e-12)
    np.testing.assert_allclose(s['total_final'],s['initial'],atol=1e-12)
    print('Revision checks passed: overflow, invalid inputs, vacuum, strong blast, symmetry, moving cut cell, periodic balance')

if __name__=='__main__':
    revision_checks()

def retry_and_output_checks():
    import solver
    import tempfile
    import os
    from unittest.mock import patch
    original_flux=solver.flux
    original_primitive=solver.primitive
    armed=[False]
    rejected=[False]
    def arm_retry(*args):
        result=original_flux(*args)
        if not rejected[0]:
            armed[0]=True
        return result
    def reject_once(U,g=1.4):
        if armed[0] and not rejected[0]:
            rejected[0]=True
            armed[0]=False
            raise ValueError('Forced candidate rejection for test')
        return original_primitive(U,g)
    with patch.object(solver,'flux',arm_retry), patch.object(solver,'primitive',reject_once):
        x,w,e,s=solver.solve('Sod',1,20)
    assert s['rejected']==1 and s['final']==.2
    assert max(s['conservation'])<1e-10
    # Single-experiment entry point is also used by batch.
    cwd=os.getcwd()
    with tempfile.TemporaryDirectory(dir=cwd) as directory:
        try:
            os.chdir(directory)
            row=experiment('Sod',1,20,.5)
            data=np.loadtxt('results/'+row['file']+'.csv',delimiter=',',skiprows=1)
            x,w,e,_=solver.solve('Sod',1,20)
            np.testing.assert_allclose(data[:,:7],np.column_stack([x,w,e]))
        finally:
            os.chdir(cwd)
    print('Forced retry conservation and single experiment CSV checks passed')

if __name__=='__main__':
    retry_and_output_checks()

def postprocessing_checks():
    from analysis import restrict_conserved, digitized_data, difference_norms, saved_cases
    # Analytic conservative average: rho=2, momentum=-1, E=3.5.
    mixed = np.array([[1.,1.,1.],[3.,-1.,1.]])
    np.testing.assert_allclose(restrict_conserved(mixed,1), [[2.,-.5,1.3]])
    np.testing.assert_allclose(difference_norms(np.array([-1.,3.])), [2.,np.sqrt(5.),3.])
    raw = np.loadtxt('data/literature/jain_modified_sod_digitized.csv',
                 delimiter=',', skiprows=1)
    points = digitized_data()

    assert points.shape == (50, 2)
    assert np.isfinite(points).all()
    assert np.all(points[:, 1] > 0)
    assert np.all(np.diff(points[:, 0]) > 0)
    assert np.all((points[:, 0] >= 0) & (points[:, 0] <= 1))

    np.testing.assert_array_equal(points[:, 1], raw[:, 1])
    np.testing.assert_array_equal(points[:, 0], np.clip(raw[:, 0], 0., 1.))
    assert points[-1, 0] == 1.0
    cases = saved_cases()
    assert len(cases)==120
    for name,method,n in cases:
        if n==100:
            _, data = cases[(name,method,200)]
            fine = conserved(data[:,1:4])
            coarse = conserved(restrict_conserved(data[:,1:4],100))
            np.testing.assert_allclose(fine.mean(axis=0),coarse.mean(axis=0),atol=1e-10,rtol=1e-12)
    print('Postprocessing checks passed: analytic conservative restriction, norms, digitized data and 120 saved mesh cases')

if __name__=='__main__':
    postprocessing_checks()
