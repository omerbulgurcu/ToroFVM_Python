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
            if name=='Uniform':
                # Independent constant solution, without the Riemann reference.
                expected=np.tile([1.,.5,1.],(len(x),1))
                np.testing.assert_allclose(w,expected,rtol=0,atol=1e-13)
                np.testing.assert_allclose(e,expected,rtol=0,atol=1e-8)
            elif name=='StationaryContact' and m>=3:
                np.testing.assert_allclose(w,e,atol=1e-7)
        errors=[]
        for n in [100,200,400]:
            x,w,e,s=solve('SmoothAdvection',m,n)
            errors.append(np.mean(abs(w[:,0]-e[:,0])))
        assert errors[0]/errors[1]>1.5 and errors[1]/errors[2]>1.5
        print(METHODS[m-1], 'consistency, uniform, benchmarks, positivity, conservation, final time, smooth convergence passed',errors)
    print('Independent uniform flow checks passed for all four methods')
    edges=np.array([0.,.6,1.])
    q=reference('Sod',edges,0,1.4)
    np.testing.assert_allclose(q[0],(5*conserved([1,0,1])+conserved([.125,0,.1]))/6)
    L=conserved(np.array([[1.,-2.,.4]]))
    R=conserved(np.array([[1.,2.,.4]]))
    _,fallback,_=flux(L,R,1.4,3)
    assert fallback==1
    print('Cut cell and fallback passed')
    # Independent grid-aligned stationary contact: no star/sample reference.
    x,w,_,_=solve('StationaryContact',3,400)
    expected=np.column_stack([np.where(x<.5,1.,.125),np.zeros_like(x),np.ones_like(x)])
    np.testing.assert_allclose(w,expected,rtol=0,atol=1e-13)
    print('Independent HLLC stationary contact passed')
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
    reject(solve,'SmoothAdvection',3,100,.5,1.4,None,0,.75)
    solve('SmoothAdvection',3,20,xmin=-.5,xmax=.5)
    # Reject jump locations outside or exactly at a domain boundary.
    for name in PROBLEMS:
        if name in ('Uniform','SmoothAdvection'):
            continue
        x0=PROBLEMS[name][2]
        for xmin,xmax in [(x0+.1,x0+.5),(x0-.5,x0-.1),(x0,x0+.5),(x0-.5,x0)]:
            reject(solve,name,3,20,.5,1.4,None,xmin,xmax)
    solve('StrongShock',3,20,xmin=-.5,xmax=1.5)
    solve('Uniform',3,20,xmin=.6,xmax=1.)
    print('Initial discontinuity domain checks passed')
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
            from pathlib import Path
            Path('results').mkdir()
            archived=Path('results/Sod_Rusanov_20_cfl0.5.csv')
            archived.write_bytes(b'archived profile')
            row=experiment('Sod',1,20,.5)
            again=experiment('Sod',1,20,.5)
            assert row['profile_path']!=again['profile_path']
            assert archived.read_bytes()==b'archived profile'
            assert Path(row['profile_path']).resolve().parent.parent==Path('single_runs').resolve()
            data=np.loadtxt(row['profile_path'],delimiter=',',skiprows=1)
            experiment('Sod',1,20,.5,output_dir='explicit')
            try:
                experiment('Sod',1,20,.5,output_dir='explicit')
            except FileExistsError:
                pass
            else:
                raise AssertionError('Existing profile overwritten')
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
    # Processed-file validation only, not independent source verification.
    from pathlib import Path
    from tempfile import TemporaryDirectory
    source=Path('data/literature/jain_modified_sod_digitized.csv')
    before=source.read_bytes()
    points=digitized_data()
    assert source.read_bytes()==before
    assert points.shape==(50,2)
    assert np.isfinite(points).all() and np.all(points[:,1]>0)
    assert np.all(np.diff(points[:,0])>0)
    assert np.all((points[:,0]>=0)&(points[:,0]<=1))
    assert points[-1,0]==1.0
    with TemporaryDirectory() as directory:
        path=Path(directory)/'invalid.csv'
        invalid_cases=[]
        for row,col,value in [(0,0,-.001),(49,0,1.00001),(0,1,-1),(1,0,points[0,0]),(0,1,np.nan)]:
            bad=points.copy()
            bad[row,col]=value
            invalid_cases.append(bad)
        invalid_cases.append(points[:-1])
        for bad in invalid_cases:
            np.savetxt(path,bad,delimiter=',',header='x,rho',comments='')
            reject(digitized_data,path)
    print('Processed digitized data validation and read-only checks passed')
    cases = saved_cases()
    assert len(cases)==120
    # Corrupt summaries in memory only; never modify archived CSV files.
    import csv
    from unittest.mock import patch
    with open('results/runs.csv',newline='') as stream:
        rows=list(csv.DictReader(stream))
    # Check all nine fields in a baseline run and an additional CFL run.
    for cfl in [.5,.2]:
        index=next(i for i,r in enumerate(rows) if float(r['CFL'])==cfl)
        for var in ['rho','u','p']:
            for norm in ['L1','L2','Linf']:
                field=var+'_'+norm
                bad=[dict(r) for r in rows]
                bad[index][field]=str(float(bad[index][field])+0.75)
                with patch('analysis.csv.DictReader',return_value=iter(bad)):
                    try:
                        saved_cases()
                    except ValueError as exc:
                        assert 'Saved error norm mismatch' in str(exc) and field in str(exc)
                    else:
                        raise AssertionError('Inconsistent saved norm accepted: '+field)
    print('Saved profile and summary checks passed: all 144 runs, 18 negative tests')
    # Swapping method labels preserves the matrix and norms but mislabels profiles.
    for cfl in [.5, .2]:
        bad = [dict(r) for r in rows]
        i, j = [next(k for k, r in enumerate(bad)
                     if r['problem']=='ModifiedSod' and r['method']==method
                     and int(r['N'])==400 and float(r['CFL'])==cfl)
                for method in ['HLL', 'HLLC']]
        bad[i]['method'], bad[j]['method'] = bad[j]['method'], bad[i]['method']
        with patch('analysis.csv.DictReader', return_value=iter(bad)):
            try:
                saved_cases()
            except ValueError as exc:
                assert 'Run label and file name differ' in str(exc)
            else:
                raise AssertionError('Swapped method labels accepted')
    print('Saved profile name checks passed: baseline and additional CFL label swaps rejected')
    for name,method,n in cases:
        if n==100:
            _, data = cases[(name,method,200)]
            fine = conserved(data[:,1:4])
            coarse = conserved(restrict_conserved(data[:,1:4],100))
            np.testing.assert_allclose(fine.mean(axis=0),coarse.mean(axis=0),atol=1e-10,rtol=1e-12)
    print('Postprocessing checks passed: analytic conservative restriction, norms, digitized data and 120 saved mesh cases')

if __name__=='__main__':
    postprocessing_checks()


def matrix_and_order_checks():
    import csv
    from analysis import require_complete_matrix, convergence_order, expected_matrix, batch
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import analysis
    import os
    with open('results/runs.csv',newline='') as stream:
        rows=list(csv.DictReader(stream))
    require_complete_matrix(rows)
    assert len(expected_matrix())==144
    failed=[dict(r) for r in rows]
    failed[0]['status']='conservation_failed'
    for invalid in [rows[:-1],rows[:-1]+[rows[0]],failed]:
        try:
            require_complete_matrix(invalid)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Invalid matrix accepted')
    assert convergence_order('SmoothAdvection','Godunov','p',1e-9,2e-9,800,1600)[0]=='NA'
    assert convergence_order('StationaryContact','HLLC','rho',1e-9,2e-9,800,1600)[0]=='NA'
    assert convergence_order('MovingContact','HLLC','u',1e-9,2e-9,800,1600)[0]=='NA'
    np.testing.assert_allclose(convergence_order('SmoothAdvection','HLLC','rho',.02,.01,800,1600)[0],1.)
    # Inject a failed run and verify that no convergence/plot stage is reached.
    lookup={(r['problem'],r['method'],int(r['N']),float(r['CFL'])):r for r in rows}
    def fake_experiment(name,m,n,cfl,output_dir=None):
        if (name,m,n,cfl)==('Sod',1,100,.5):
            raise ValueError('Forced benchmark failure')
        return lookup[(name,METHODS[m-1],n,cfl)]
    cwd=os.getcwd()
    with TemporaryDirectory() as directory:
        try:
            os.chdir(directory)
            with patch.object(analysis,'experiment',fake_experiment), patch.object(analysis,'print',create=True), patch.object(analysis,'plots') as plot:
                try:
                    batch()
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('Failed batch accepted')
                plot.assert_not_called()
            assert Path('results/failures.csv').exists()
            assert not Path('results/convergence.csv').exists()
            assert not Path('figures').exists()
        finally:
            os.chdir(cwd)
    print('Matrix completeness, failed-batch stop and convergence-order checks passed')

if __name__=='__main__':
    matrix_and_order_checks()
