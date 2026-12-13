"""Change these settings for a single experiment; use --all for the matrix."""
import sys
from analysis import experiment,batch
problem='Sod'
method=3
N=400
CFL=.5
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
        batch()
        from analysis import supplementary
        import csv
        rows=[]
        for row in csv.DictReader(open("results/runs.csv")):
            row["N"]=int(row["N"])
            row["CFL"]=float(row["CFL"])
            rows.append(row)
        supplementary(rows)
        from analysis import strong_pressure_detail
        strong_pressure_detail()
        from analysis import literature_comparison, mesh_independence
        literature_comparison()
        mesh_independence()
    else:
        print(experiment(problem,method,N,CFL))
