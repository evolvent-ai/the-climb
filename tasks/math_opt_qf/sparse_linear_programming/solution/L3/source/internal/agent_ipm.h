#pragma once
#include "cupdlpx_types.h"
#include "presolve.h"

cupdlpx_result_t *agent_ipm_solve(const lp_problem_t *problem, const pdhg_parameters_t *params,
    const lp_problem_t *original, const cupdlpx_presolve_info_t *presolve, bool *postsolved);
double agent_certify(const lp_problem_t *problem, cupdlpx_result_t *result);
