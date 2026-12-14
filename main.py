"""Change these settings for a single experiment; use --all for the matrix."""
import csv
import os
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp
from analysis import experiment, batch

problem='Sod'
method=3
N=400
CFL=.5


def run_all():
    """Keep all new results and figures separate from the archived outputs."""
    from analysis import supplementary, strong_pressure_detail, literature_comparison, mesh_independence
    cwd=Path.cwd()
    root=cwd/'run_outputs'
    root.mkdir(exist_ok=True)
    output=Path(mkdtemp(prefix='batch_',dir=root))
    print('New benchmark output:',output,flush=True)
    shutil.copytree(cwd/'data',output/'data')
    try:
        os.chdir(output)
        batch()  # Raises before downstream analysis if the matrix is incomplete.
        with open('results/runs.csv',newline='') as stream:
            rows=list(csv.DictReader(stream))
        for row in rows:
            row['N']=int(row['N'])
            row['CFL']=float(row['CFL'])
        supplementary(rows)
        strong_pressure_detail()
        literature_comparison()
        mesh_independence()
    finally:
        os.chdir(cwd)
    print('Completed benchmark output:',output)


if __name__=='__main__':
    if '--literature' in sys.argv:
        from analysis import literature_comparison
        literature_comparison()
    elif '--mesh' in sys.argv:
        from analysis import mesh_independence
        mesh_independence()
    elif '--postprocess' in sys.argv:
        from analysis import saved_cases, literature_comparison, mesh_independence
        cases=saved_cases()
        literature_comparison(cases)
        mesh_independence(cases)
    elif '--all' in sys.argv:
        run_all()
    else:
        print(experiment(problem,method,N,CFL))
