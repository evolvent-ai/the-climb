"""Independently certify the exact installed application LPs with HiGHS."""
import json
from pathlib import Path
import subprocess
import sys
import time

import highspy
import numpy as np

ROOT=Path('/opt/task-study')
sys.path[:0]=['/opt/task-tools','/opt/task_grader']
from lp_cases import real_lp
from kkt_verifier import verify_kkt

SUITE=Path('/opt/task_grader/private/evaluation_suite_v3.json')


def project_cone(values,lower,upper):
    values=np.asarray(values,dtype=np.float64).copy()
    values[~np.isfinite(upper)]=np.maximum(values[~np.isfinite(upper)],0.)
    values[~np.isfinite(lower)]=np.minimum(values[~np.isfinite(lower)],0.)
    return values


def one(index):
    case=json.loads(SUITE.read_text())['real'][index]
    lp,fingerprint=real_lp(case)
    record={'index':index,'case_sha256':case['case_sha256'],'instance_sha256':fingerprint,
            'profile':case['profile'],'shape':lp.matrix.shape,'nnz':int(lp.matrix.nnz),
            'certified':False,'well_posed_proof':None}
    if case['profile']=='railway_covering':
        if (np.all(lp.matrix.data==1) and np.all(np.diff(lp.matrix.indptr)>=1)
                and np.all(lp.constraint_lower==1) and np.all(np.isposinf(lp.constraint_upper))
                and np.all(lp.variable_lower==0) and np.all(np.isposinf(lp.variable_upper))
                and np.all(lp.objective>=0)):
            record['well_posed_proof']={'type':'exact_nonnegative_set_cover',
                'primal_witness':'all ones; each row has at least one unit coefficient',
                'finite_objective_lower_bound':0.,'finite_feasible_objective':float(lp.objective.sum())}
    model=highspy.HighsLp()
    model.num_row_,model.num_col_=lp.matrix.shape
    model.col_cost_=lp.objective
    model.col_lower_,model.col_upper_=lp.variable_lower,lp.variable_upper
    model.row_lower_,model.row_upper_=lp.constraint_lower,lp.constraint_upper
    model.a_matrix_.format_=highspy.MatrixFormat.kRowwise
    model.a_matrix_.start_=lp.matrix.indptr
    model.a_matrix_.index_,model.a_matrix_.value_=lp.matrix.indices,lp.matrix.data
    solver=highspy.Highs()
    options={'output_flag':True,'log_to_console':False,'log_file':str(ROOT/f'attempt-logs/{index}.log'),
             'threads':16,'time_limit':1800.,'solver':'ipm','presolve':'off',
             'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,
             'ipm_optimality_tolerance':1e-12}
    for key,value in options.items():
        if solver.setOptionValue(key,value)!=highspy.HighsStatus.kOk:raise ValueError(key)
    solver.passModel(model)
    started=time.monotonic();solver.run()
    record.update(solver=solver.version(),options=options,wall_seconds=time.monotonic()-started,
                  model_status=solver.modelStatusToString(solver.getModelStatus()))
    solution=solver.getSolution()
    if solution.value_valid and solution.dual_valid:
        x=np.asarray(solution.col_value)
        raw_y=np.asarray(solution.row_dual);raw_r=np.asarray(solution.col_dual)
        raw=verify_kkt(lp.matrix,lp.objective,lp.constraint_lower,lp.constraint_upper,
                       lp.variable_lower,lp.variable_upper,x,raw_y,raw_r)
        y=project_cone(raw_y,lp.constraint_lower,lp.constraint_upper)
        r=project_cone(raw_r,lp.variable_lower,lp.variable_upper)
        checked=verify_kkt(lp.matrix,lp.objective,lp.constraint_lower,lp.constraint_upper,
                           lp.variable_lower,lp.variable_upper,x,y,r)
        record.update(raw_kkt=raw.to_dict(),kkt=checked.to_dict(),certified=checked.error<=1e-8,
                      max_cone_projection=max(float(np.max(np.abs(y-raw_y))),float(np.max(np.abs(r-raw_r)))))
        np.savez_compressed(ROOT/f'attempt-logs/{index}.npz',x=x,y=y,r=r,raw_y=raw_y,raw_r=raw_r)
    (ROOT/f'case-{index}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


def main():
    import hashlib
    (ROOT/'attempt-logs').mkdir()
    suite=json.loads(SUITE.read_text())
    result={'complete':False,'suite_sha256':hashlib.sha256(SUITE.read_bytes()).hexdigest(),'cases':[]}
    for index in (6,7):
        case=suite['real'][index]
        print(json.dumps({'starting':index,'profile':case['profile']}),flush=True)
        try:
            process=subprocess.run([sys.executable,'-I',__file__,str(index)],capture_output=True,text=True,timeout=1840)
            (ROOT/f'attempt-logs/{index}.stderr').write_text(process.stderr)
            process.check_returncode()
            record=json.loads((ROOT/f'case-{index}.json').read_text())
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            record={'index':index,'certified':False,'error':type(error).__name__}
        result['cases'].append(record)
        (ROOT/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(record,allow_nan=False),flush=True)
    result['complete']=True
    result['all_certified']=all(r['certified'] for r in result['cases'])
    (ROOT/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)==2:one(int(sys.argv[1]))
    else:main()
