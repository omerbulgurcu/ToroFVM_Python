import csv
from pathlib import Path
from tempfile import mkdtemp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from solver import *

def write_csv(path, rows):
    if rows:
        with open(path,'w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def experiment(name,m,n,cfl,output_dir=None):
    # A standalone run never writes into the archived benchmark directory.
    standalone = output_dir is None
    if standalone:
        root = Path('single_runs')
        root.mkdir(exist_ok=True)
        output_dir = mkdtemp(prefix='run_', dir=root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x,w,e,s=solve(name,m,n,cfl)
    key=f'{name}_{METHODS[m-1]}_{n}_cfl{cfl}'
    error=w-e
    s.update(problem=name,method=METHODS[m-1],N=n,CFL=cfl,status='ok',file=key,
             mass=s['conservation'][0],momentum=s['conservation'][1],energy=s['conservation'][2],
             TV=np.sum(abs(np.diff(w[:,0]))))
    del s['conservation']
    for field in ['initial','total_final','left_integral','right_integral','residual']:
        values=s.pop(field)
        for j,component in enumerate(['mass','momentum','energy']):
            s[field+'_'+component]=values[j]
    s.update(gamma=1.4,xmin=0,xmax=1)
    for j,var in enumerate(['rho','u','p']):
        s[var+'_L1']=np.mean(abs(error[:,j]))
        s[var+'_L2']=np.sqrt(np.mean(error[:,j]**2))
        s[var+'_Linf']=max(abs(error[:,j]))
    if max(s['mass'],s['momentum'],s['energy'])>1e-10:
        s['status']='conservation_failed'
    mach=w[:,1]/sound_speed(w)
    entropy=np.log(w[:,2]/w[:,0]**1.4)
    profile_path = output_dir/(key+'.csv')
    # Exclusive creation also prevents accidental overwrite in explicit directories.
    with profile_path.open('x') as stream:
        np.savetxt(stream,np.column_stack([x,w,e,mach,entropy]),delimiter=',',header='x,rho,u,p,rho_exact_cell,u_exact_cell,p_exact_cell,Mach,entropy_indicator',comments='')
    if standalone:
        s['profile_path'] = str(profile_path)
    return s

def save_plot(name, log_floor=False):
    Path('figures').mkdir(exist_ok=True)
    if log_floor:
        plt.gcf().text(.5,.005,'Values below 1e-16 are plotted at 1e-16.',ha='center',fontsize=8)
        plt.tight_layout(rect=(0,.035,1,1))
    else:
        plt.tight_layout()
    plt.savefig('figures/'+name+'.png',dpi=150)
    plt.savefig('figures/'+name+'.svg')
    plt.close()

def plots(rows):
    for name in list(PROBLEMS)[:-1]:
        fig,axs=plt.subplots(3,1,figsize=(8,9))
        for row in rows:
            if row['problem']!=name or row['N']!=400 or row['CFL']!=.5 or row['status']!='ok':
                continue
            data=np.loadtxt('results/'+row['file']+'.csv',delimiter=',',skiprows=1)
            for j,ax in enumerate(axs):
                ax.plot(data[:,0],data[:,j+1],label=row['method'])
                if row['method']=='Rusanov':
                    ax.plot(data[:,0],data[:,j+4],'k--',label='Reference from cell-averaged U')
                ax.set_ylabel(['Density','Velocity','Pressure'][j])
                ax.set_xlabel('x')
                ax.legend()
                if name in ['StationaryContact','MovingContact','SmoothAdvection'] and j in [1,2]:
                    center=PROBLEMS[name][0][j]
                    ax.set_ylim(center-.05,center+.05)
        fig.suptitle(f'{name}, N=400, CFL=0.5, t={PROBLEMS[name][3]}')
        save_plot(name)
    for name in list(PROBLEMS)[:-1]:
        fig,axs=plt.subplots(3,3,figsize=(12,10))
        for m in METHODS:
            subset=[r for r in rows if r['problem']==name and r['method']==m and r['CFL']==.5 and r['status']=='ok']
            for i,var in enumerate(['rho','u','p']):
                for j,norm in enumerate(['L1','L2','Linf']):
                    ax=axs[i,j]
                    ax.loglog([r['N'] for r in subset],[max(r[var+'_'+norm],1e-16) for r in subset],'o-',label=m)
                    if name=='SmoothAdvection' and var=='rho' and m=='Rusanov' and subset:
                        ns=np.array([r['N'] for r in subset])
                        ax.loglog(ns,subset[0][var+'_'+norm]*ns[0]/ns,'k--',label='First order')
                    ax.set_title(var+' '+norm)
                    ax.set_xlabel('N')
                    ax.legend(fontsize=7)
        fig.suptitle(name+' — mesh refinement, CFL=0.5, t='+str(PROBLEMS[name][3]))
        save_plot(name+'_refinement', log_floor=True)
    for metric in ['mass','momentum','energy','seconds','TV']:
        plt.figure(figsize=(9,5))
        for m in METHODS:
            subset=[r for r in rows if r['method']==m and r['status']=='ok']
            plt.plot([max(r[metric],1e-16) for r in subset],'.',label=m)
        plt.yscale('log')
        plt.title('All benchmark runs — '+metric)
        plt.ylabel(metric)
        plt.xlabel('Experiment index within method')
        plt.legend()
        save_plot(metric, log_floor=True)
    for name in ['Sod','ModifiedSod','StrongShock']:
        for m in METHODS:
            subset=sorted([r for r in rows if r['problem']==name and r['method']==m and r['N']==400 and r['status']=='ok'],key=lambda r:r['CFL'])
            plt.plot([r['CFL'] for r in subset],[r['rho_L1'] for r in subset],'o-',label=m)
        plt.xlabel('CFL')
        plt.ylabel('Density L1')
        plt.title(name+' N=400')
        plt.legend()
        save_plot(name+'_CFL')

def expected_matrix():
    return {(name,method,n,cfl) for name in PROBLEMS if name!='Uniform'
            for method in METHODS
            for n,cfl in ([(n,.5) for n in [100,200,400,800,1600]] +
                          ([(400,.2),(400,.8)] if name in
                           ['Sod','ModifiedSod','StrongShock'] else []))}


def require_complete_matrix(rows):
    keys = [(r['problem'],r['method'],int(r['N']),float(r['CFL'])) for r in rows]
    if (len(keys)!=len(expected_matrix()) or set(keys)!=expected_matrix()
            or any(r['status']!='ok' for r in rows)):
        raise RuntimeError('Incomplete or unsuccessful benchmark matrix; analysis stopped')


def convergence_order(name, method, var, a, b, nc, nf):
    # Constant analytic fields and preserved grid-aligned contacts do not
    # provide a meaningful truncation-error convergence rate.
    if name in ['StationaryContact','MovingContact','SmoothAdvection'] and var in ['u','p']:
        return 'NA', 'analytically_constant_field'
    if name=='StationaryContact' and method in ['HLLC','Godunov'] and var=='rho':
        return 'NA', 'preserved_stationary_contact'
    if not np.isfinite([a,b]).all() or min(a,b)<=1e-12:
        return 'NA', 'near_zero_or_invalid_error'
    return np.log(a/b)/np.log(nf/nc), 'reported'


def batch():
    # The CLI runs this in a fresh output directory. Refuse direct calls
    # that could mix a new matrix with older profiles or figures.
    for folder in [Path('results'),Path('figures')]:
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f'{folder} is not empty; run --all for a fresh output directory')
    Path('results').mkdir(exist_ok=True)
    rows=[]
    failed=[]
    for name in list(PROBLEMS)[:-1]:
        for m in range(1,5):
            cases=[(n,.5) for n in [100,200,400,800,1600]]
            if name in ['Sod','ModifiedSod','StrongShock']:
                cases.extend([(400,.2),(400,.8)])
            for n,cfl in cases:
                try:
                    r=experiment(name,m,n,cfl,output_dir="results")
                    rows.append(r)
                    print(name,m,n,cfl,r['status'],flush=True)
                except Exception as exc:
                    failed.append(dict(problem=name,method=m,N=n,CFL=cfl,status=str(exc)))
                    print(failed[-1],flush=True)
                write_csv('results/runs.csv',rows)
                write_csv('results/failures.csv',failed)
    for name,keys in [('errors',['rho_L1','rho_L2','rho_Linf','u_L1','u_L2','u_Linf','p_L1','p_L2','p_Linf']),('conservation',['mass','momentum','energy']+[field+'_'+component for field in ['initial','total_final','left_integral','right_integral','residual'] for component in ['mass','momentum','energy']]),('performance',['seconds','steps','bisection_batch_iterations','exact_calls','local_riemann_problems','mean_batch_iterations']),('cfl_study',['rho_L1','cfl_max','dt_min','dt_mean','dt_max'])]:
        write_csv('results/'+name+'.csv',[{k:r[k] for k in ['problem','method','N','CFL','status']+keys} for r in rows])
    if failed:
        raise RuntimeError('Benchmark runs failed; see results/failures.csv')
    require_complete_matrix(rows)
    write_convergence(rows)
    plots(rows)


def write_convergence(rows):
    require_complete_matrix(rows)
    orders=[]
    for name in list(PROBLEMS)[:-1]:
        for m in METHODS:
            subset=sorted([r for r in rows if r['problem']==name and r['method']==m and float(r['CFL'])==.5],key=lambda r:int(r['N']))
            for a,b in zip(subset[:-1],subset[1:]):
                for var in ['rho','u','p']:
                    for norm in ['L1','L2','Linf']:
                        key=var+'_'+norm
                        nc,nf=int(a['N']),int(b['N'])
                        order,status=convergence_order(name,m,var,float(a[key]),float(b[key]),nc,nf)
                        orders.append(dict(problem=name,method=m,N=nf,N_coarse=nc,variable=var,norm=norm,order=order,order_status=status))
    write_csv('results/convergence.csv',orders)
    return orders

def thickness(rows):
    output=[]
    for r in rows:
        name=r['problem']
        if name=='SmoothAdvection' or r['status']!='ok':
            continue
        l,rr,x0,t=PROBLEMS[name]
        L=np.array([l],float)
        R=np.array([rr],float)
        p,v,_=star(L,R,1.4)
        speeds=waves(l,rr,p[0],v[0],1.4)
        targets=[('contact',v[0],0)]
        if p[0]>rr[2]*(1+1e-8):
            targets.append(('right_shock',max(speeds),2))
        if p[0]>l[2]*(1+1e-8):
            targets.append(('left_shock',min(speeds),2))
        data=np.loadtxt('results/'+r['file']+'.csv',delimiter=',',skiprows=1)
        x=data[:,0]
        dx=1/r['N']
        for wave,s,j in targets:
            pos=x0+t*s
            neighbors=[abs(t*(z-s)) for z in speeds if abs(z-s)>1e-7]
            half=min([pos,1-pos]+[d*.48 for d in neighbors])
            width='NA'
            status='unresolved/overlapping waves'
            if half>2*dx:
                vals=sample(np.repeat(L,2,axis=0),np.repeat(R,2,axis=0),np.repeat(p,2),np.repeat(v,2),np.array([s-1e-7,s+1e-7]),1.4)[:,j]
                if abs(vals[1]-vals[0])>1e-7:
                    mask=abs(x-pos)<half
                    xx=x[mask]
                    yy=(data[mask,j+1]-vals[0])/(vals[1]-vals[0])
                    crossings=[]
                    for level in [.1,.9]:
                        ids=np.where((yy[:-1]<level)&(yy[1:]>=level))[0]
                        if len(ids)==1:
                            i=ids[0]
                            crossings.append(xx[i]+(xx[i+1]-xx[i])*(level-yy[i])/(yy[i+1]-yy[i]))
                    if len(crossings)==2 and crossings[1]>=crossings[0] and yy[0]<=.1 and yy[-1]>=.9:
                        width=crossings[1]-crossings[0]
                        status='ok'
            output.append(dict(problem=name,method=r['method'],N=r['N'],CFL=r['CFL'],wave=wave,variable=['rho','u','p'][j],position=pos,width=width,cells=width/dx if status=='ok' else 'NA',status=status))
    write_csv('results/wave_thickness.csv',output)
    for name in ['Sod','ModifiedSod','MovingContact','StrongShock','StationaryContact']:
        plt.figure()
        for m in METHODS:
            for wave in ['contact','right_shock','left_shock']:
                selection=[r for r in output if r['problem']==name and r['method']==m and r['wave']==wave and r['CFL']==.5 and r['status']=='ok']
                if selection:
                    plt.plot([r['N'] for r in selection],[r['cells'] for r in selection],'o-',label=m+' '+wave)
        plt.title(name+' — resolved 10–90% widths')
        plt.xlabel('N')
        plt.ylabel('Width / dx')
        if plt.gca().lines:
            plt.legend(fontsize=7)
        save_plot(name+'_thickness')

def supplementary(rows):
    thickness(rows)
    for name in ['StrongShock','ModifiedSod']:
        for m in METHODS:
            selected=[r for r in rows if r['problem']==name and r['method']==m and r['N']==400 and r['CFL']==.5 and r['status']=='ok']
            if selected:
                d=np.loadtxt('results/'+selected[0]['file']+'.csv',delimiter=',',skiprows=1)
                plt.plot(d[:,0],d[:,1],label=m)
                if m=='Rusanov':
                    plt.plot(d[:,0],d[:,4],'k--',label='Reference from cell-averaged U')
        plt.xlabel('x')
        plt.ylabel('Density')
        plt.legend()
        if name=='StrongShock':
            plt.xlim(.65,1)
            plt.title('Strong Shock — wave detail, N=400')
        else:
            plt.title('Modified Sod — sharp initial jump, N=400, CFL=0.5')
        save_plot(name+'_detail')
    boundary=[]
    for m in range(1,5):
        x,w,e,s=solve('StrongShock',m,400)
        xx,ww,ee,ss=solve('StrongShock',m,800,xmin=-.5,xmax=1.5)
        difference=abs(w-ww[200:600])
        boundary.append(dict(method=METHODS[m-1],rho_L1_difference=np.mean(difference[:,0]),rho_Linf_difference=max(difference[:,0]),p_Linf_difference=max(difference[:,2])))
    write_csv('results/boundary_sensitivity.csv',boundary)

def strong_pressure_detail():
    plt.figure()
    for method in METHODS:
        data=np.loadtxt('results/StrongShock_'+method+'_400_cfl0.5.csv',delimiter=',',skiprows=1)
        plt.plot(data[:,0],data[:,3],label=method)
        if method=='Rusanov':
            plt.plot(data[:,0],data[:,6],'k--',label='Reference from cell-averaged U')
    plt.xlim(.65,1)
    plt.xlabel('x')
    plt.ylabel('Pressure')
    plt.title('Strong Shock, N=400, CFL=0.5, t=0.012')
    plt.legend()
    save_plot('StrongShock_pressure_detail')

# v1.2 postprocessing: use the saved finite-volume results.
def saved_cases():
    with open('results/runs.csv', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require_complete_matrix(rows)
    cases = {}
    for row in rows:
        n = int(row['N'])
        cfl = float(row['CFL'])
        key = (row['problem'], row['method'], n, cfl)
        if (float(row['xmin']), float(row['xmax']), float(row['gamma'])) != (0., 1., 1.4):
            raise ValueError('Incompatible saved domain or gamma: '+str(key))
        if not np.isclose(float(row['final']), PROBLEMS[row['problem']][3], atol=1e-12, rtol=0):
            raise ValueError('Incompatible saved final time: '+str(key))
        # The profile name must agree with the complete run identity.
        expected_file = f'{key[0]}_{key[1]}_{n}_cfl{cfl}'
        if row['file'] != expected_file:
            raise ValueError(f'Run label and file name differ: {key}, '
                             f'expected={expected_file}, recorded={row["file"]}')
        data = np.loadtxt('results/'+row['file']+'.csv', delimiter=',', skiprows=1)
        if data.shape != (n, 9) or not np.isfinite(data).all():
            raise ValueError('Invalid saved profile: '+str(key))
        np.testing.assert_allclose(data[:, 0], (np.arange(n)+0.5)/n, atol=1e-12, rtol=0)
        validate(data[:, 1:4], 1.4)
        validate(data[:, 4:7], 1.4)
        # Verify all nine error norms for all 144 runs before using the archive.
        error = data[:, 1:4] - data[:, 4:7]
        for j, var in enumerate(['rho', 'u', 'p']):
            for norm, value in zip(['L1', 'L2', 'Linf'], difference_norms(error[:, j])):
                field = var+'_'+norm
                recorded = float(row[field])
                if (not np.isfinite(recorded) or recorded < 0 or not np.isfinite(value)
                        or not np.isclose(recorded, value, rtol=1e-10, atol=1e-13)):
                    raise ValueError(f'Saved error norm mismatch: {key}, {field}: '
                                     f'recorded={recorded}, recomputed={value}')
        # Return only the 120 baseline cases, as before.
        if cfl == 0.5:
            cases[key[:3]] = (row, data)
    expected = {(name,method,n) for name,method,n,cfl in expected_matrix() if cfl==.5}
    if set(cases)!=expected:
        raise RuntimeError('Incomplete or incompatible saved baseline cases')
    return cases


def digitized_data(path=None):
    """Read and validate the processed trace without modifying the file.

    This is not an independent comparison with the original digitizer export.
    """
    path = Path('data/literature/jain_modified_sod_digitized.csv') if path is None else Path(path)
    points = np.loadtxt(path, delimiter=',', skiprows=1)
    if points.shape != (50, 2) or not np.isfinite(points).all() or np.any(points[:, 1] <= 0):
        raise ValueError('Expected 50 finite x,rho pairs with positive density')
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError('Digitized x coordinates must be strictly increasing')
    if points[0, 0] < 0 or points[-1, 0] > 1:
        raise ValueError('Processed digitized coordinates must lie within [0,1]')
    return points


def modified_sod_reference(x):
    left, right, x0, t = PROBLEMS['ModifiedSod']
    L = np.array([left], dtype=float)
    R = np.array([right], dtype=float)
    p, v, _ = star(L, R, 1.4)
    count = len(x)
    return sample(np.repeat(L, count, axis=0), np.repeat(R, count, axis=0),
                  np.full(count, p[0]), np.full(count, v[0]),
                  (x-x0)/t, 1.4)[:, 0]


def literature_comparison(cases=None):
    """Four FV profiles and the digitized density trace against the pointwise exact solution."""
    if cases is None:
        cases = saved_cases()
    digitized = digitized_data()
    xj, rhoj = digitized.T
    left, right, x0, t = PROBLEMS['ModifiedSod']
    p, v, _ = star(np.array([left], float), np.array([right], float), 1.4)
    # This benchmark has one left rarefaction, contact and right shock.
    speeds = waves(left, right, p[0], v[0], 1.4)
    head, tail, contact, shock = x0 + t*np.array(speeds)
    positions = np.array([head, tail, contact, shock])
    if not np.all(np.diff(positions)>0):
        raise ValueError('Unexpected Modified Sod wave ordering')
    edges = np.linspace(0, 1, 401)
    lo, hi = xj[0], xj[-1]
    # Split integration at all sampling nodes, FV interfaces and exact waves.
    cuts = np.unique(np.concatenate(([lo, hi], xj, edges, positions)))
    cuts = cuts[(cuts >= lo) & (cuts <= hi)]
    widths = np.diff(cuts)
    midpoints = (cuts[:-1]+cuts[1:])/2
    nodes, weights = np.polynomial.legendre.leggauss(16)
    xq = (midpoints[:, None] + widths[:, None]*nodes/2).ravel()
    wq = (widths[:, None]*weights/2).ravel()
    exact_q = modified_sod_reference(xq)
    # One-sided interval endpoint samples for approximate supremum.
    endpoints = np.column_stack([np.nextafter(cuts[:-1], cuts[1:]),
                                 np.nextafter(cuts[1:], cuts[:-1])]).ravel()
    exact_end = modified_sod_reference(endpoints)
    # Select FV cells by the interval midpoint, avoiding roundoff at interfaces.
    face_cells = np.searchsorted(edges, midpoints, side='right')-1
    results = []
    for method in METHODS + ['Jain et al. EC-LAD (digitized data)']:
        if method in METHODS:
            _, data = cases[('ModifiedSod', method, 400)]
            values = data[face_cells, 1]
            density_q = np.repeat(values, len(nodes))
            density_end = np.repeat(values, 2)
        else:
            density_q = np.interp(xq, xj, rhoj)
            density_end = np.interp(endpoints, xj, rhoj)
        error = density_q - exact_q
        results.append(dict(method=method, variable='rho', x_min=lo, x_max=hi,
                            L1=np.sum(wq*abs(error))/(hi-lo),
                            L2=np.sqrt(np.sum(wq*error**2)/(hi-lo)),
                            Linf_estimate=max(np.max(abs(error)), np.max(abs(density_end-exact_end))),
                            shock_thickness='NA' if method not in METHODS else 'see wave_thickness.csv',
                            contact_thickness='NA' if method not in METHODS else 'see wave_thickness.csv'))
    write_csv('results/literature_comparison.csv', results)
    # Plot pointwise exact solution with both sides of the exact jumps represented.
    exact_x = np.unique(np.concatenate([np.linspace(0,1,4001), positions-1e-9, positions+1e-9]))
    exact_rho = modified_sod_reference(exact_x)
    Path('figures/literature').mkdir(parents=True, exist_ok=True)
    windows = [('overall', (0.,1.)), ('rarefaction', (max(0.,head-.025),tail+.025)),
               ('contact', (max(tail,contact-.055),min(shock,contact+.055))),
               ('shock', (max(contact,shock-.055),min(1.,shock+.055)))]
    styles = ['-', '--', '-.', ':']
    for region, limits in windows:
        plt.figure(figsize=(9,5.5))
        plt.plot(exact_x, exact_rho, 'k-', linewidth=1.7, label='Exact Riemann Solution')
        for method, style in zip(METHODS, styles):
            _, data = cases[('ModifiedSod',method,400)]
            label = 'Exact Godunov' if method=='Godunov' else method
            plt.stairs(data[:,1], edges, baseline=None, linestyle=style, label=label)
        plt.plot(xj, rhoj, color='#884499', marker='o', markersize=3.5,
                 linewidth=1.1, label='Jain et al. EC-LAD (digitized data)*')
        plt.xlim(*limits)
        if region != 'overall':
            local = [exact_rho[(exact_x>=limits[0])&(exact_x<=limits[1])],
                     rhoj[(xj>=limits[0])&(xj<=limits[1])]]
            for method in METHODS:
                _, data = cases[('ModifiedSod',method,400)]
                local.append(data[(data[:,0]>=limits[0])&(data[:,0]<=limits[1]),1])
            local = np.concatenate(local)
            margin = max(.015, .08*np.ptp(local))
            plt.ylim(local.min()-margin, local.max()+margin)
        plt.xlabel('x')
        plt.ylabel('Density')
        plt.title('Modified Sod — '+region+' | N=400, CFL=0.5 (FV), t=0.2')
        plt.legend(fontsize=8)
        plt.figtext(.5,.005,'*Curve identity not independently confirmed; digitized samples',ha='center',fontsize=8)
        save_plot('literature/ModifiedSod_'+region)
    print('Jain: 50 points; exact wave positions:', positions)
    return results


def restrict_conserved(fine_primitive, coarse_n, gamma=1.4):
    """Average conserved quantities on nested uniform grids, then recover W."""
    fine_n = len(fine_primitive)
    if coarse_n < 1 or fine_n % coarse_n:
        raise ValueError('Nested uniform grids required')
    ratio = fine_n // coarse_n
    fine_U = conserved(fine_primitive, gamma)
    coarse_U = fine_U.reshape(coarse_n, ratio, 3).mean(axis=1)
    return primitive(coarse_U, gamma)


def difference_norms(values):
    return np.mean(abs(values)), np.sqrt(np.mean(values**2)), np.max(abs(values))


def mesh_independence(cases=None):
    """Assess adjacent-grid sensitivity using conservative restriction."""
    if cases is None:
        cases = saved_cases()
    levels = [100,200,400,800,1600]
    thresholds = [0.5,1.,2.]
    variables = ['rho','u','p']
    output = []
    folder = Path('figures/mesh_independence')
    folder.mkdir(parents=True, exist_ok=True)
    for name in list(PROBLEMS)[:-1]:
        left, right, _, final = PROBLEMS[name]
        # Characteristic scales used only to detect near-zero denominators.
        characteristic = [max(left[0],right[0]),
                          max(abs(left[1]),abs(right[1]),np.sqrt(1.4*left[2]/left[0]),np.sqrt(1.4*right[2]/right[0])),
                          max(left[2],right[2])]
        plt.figure(figsize=(8,5))
        for method in METHODS:
            times = [float(cases[(name,method,n)][0]['seconds']) for n in levels]
            plt.loglog(levels,times,'o-',label=method)
        plt.xlabel('Number of cells N')
        plt.ylabel('Saved solver time (s)')
        plt.title(name+' — mesh cost, CFL=0.5')
        plt.legend()
        save_plot('mesh_independence/'+name+'_cost')
        for method in METHODS:
            profiles = [cases[(name,method,n)] for n in levels]
            fig, axes = plt.subplots(3,1,figsize=(9,9))
            for n, (_, data) in zip(levels, profiles):
                for j, ax in enumerate(axes):
                    ax.stairs(data[:,j+1], np.linspace(0,1,n+1), baseline=None, label='N='+str(n))
            for j,ax in enumerate(axes):
                ax.plot(profiles[-1][1][:,0], profiles[-1][1][:,j+4],'k--',
                        linewidth=1, label='Reference from cell-averaged U (N=1600)')
                ax.set_xlabel('x')
                ax.set_ylabel(variables[j])
                ax.legend(fontsize=8, ncol=2)
                if name in ['StationaryContact','MovingContact','SmoothAdvection'] and j in [1,2]:
                    ax.set_ylim(left[j]-.05,left[j]+.05)
            fig.suptitle(f'{name} | {method} | CFL=0.5 | t={final}')
            save_plot('mesh_independence/'+name+'_'+method+'_profiles')
            for j,var in enumerate(variables):
                pairs = []
                for index in range(len(levels)-1):
                    nc, nf = levels[index:index+2]
                    rc, dc = profiles[index]
                    rf, df = profiles[index+1]
                    restricted = restrict_conserved(df[:,1:4], nc)
                    delta = dc[:,j+1] - restricted[:,j]
                    l1,l2,linf = difference_norms(delta)
                    scale = np.mean(abs(restricted[:,j]))
                    normalized = 100*l1/scale if scale > 1e-8*characteristic[j] else 'NA'
                    row = dict(problem=name,method=method,variable=var,N_coarse=nc,N_fine=nf,
                               CFL=.5,final=final,gamma=1.4,L1=l1,L2=l2,Linf=linf,
                               fine_mean_abs=scale,normalization_floor=1e-8*characteristic[j],
                               normalized_L1_percent=normalized,time_coarse_s=float(rc['seconds']),
                               time_fine_s=float(rf['seconds']))
                    for norm in ['L1','L2','Linf']:
                        a = float(rc[var+'_'+norm])
                        b = float(rf[var+'_'+norm])
                        row['exact_'+norm+'_coarse'] = a
                        row['exact_'+norm+'_fine'] = b
                        row['exact_'+norm+'_change'] = b-a
                        order,status=convergence_order(name,method,var,a,b,nc,nf)
                        row['exact_'+norm+'_order'] = order
                        row['exact_'+norm+'_order_status'] = status
                    for tolerance in thresholds:
                        suffix = str(tolerance).replace('.','p')
                        row['pair_pass_'+suffix] = 'NA' if normalized=='NA' else ('yes' if normalized<=tolerance else 'no')
                    pairs.append(row)
                for tolerance in thresholds:
                    suffix = str(tolerance).replace('.','p')
                    candidate = 'NA'
                    status = 'relative_scale_near_zero'
                    if all(r['normalized_L1_percent']!='NA' for r in pairs):
                        status = 'criterion_not_demonstrated'
                        for index in range(len(pairs)):
                            if all(r['pair_pass_'+suffix]=='yes' for r in pairs[index:]):
                                candidate = pairs[index]['N_coarse']
                                status = 'adjacent_L1_criterion_met'
                                break
                    for row in pairs:
                        row['candidate_N_'+suffix] = candidate
                        row['status_'+suffix] = status
                output.extend(pairs)
            # Plot the inter-grid sensitivities, separate from the exact errors.
            fig, axes = plt.subplots(3,1,figsize=(8,8))
            for j,var in enumerate(variables):
                selected = [r for r in output if r['problem']==name and r['method']==method and r['variable']==var]
                ax = axes[j]
                for norm in ['L1','L2','Linf']:
                    ax.loglog([r['N_coarse'] for r in selected],
                              [max(r[norm],1e-16) for r in selected],'o-',label=norm)
                ax.set_ylabel(var+' difference')
                ax.set_xlabel('Coarse N (fine = 2N)')
                ax.legend()
            fig.suptitle(name+' | '+method+' — conservative grid differences')
            save_plot('mesh_independence/'+name+'_'+method+'_differences', log_floor=True)
    write_csv('results/mesh_independence.csv',output)
    print('Mesh independence:',len(output),'adjacent-grid variable records')
    return output
