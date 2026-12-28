/*
Copyright 2025 Haihao Lu

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Predictor-corrector IPM with sparse LDL or a dense Schur complement.
// For large matrices and for refinement, run restarted reflected PDHG on
// the GPU. Recover primal variables, row multipliers and reduced costs in
// the original coordinates before handing a result back to the adapter.
#include "cupdlpx.h"
#include "feasibility_polish.h"
#include "internal_types.h"
#include "preconditioner.h"
#include "presolve.h"
#include "solver.h"
#include "utils.h"
#include "agent_ipm.h"
#include "agent_dense.h"
#include "agent_pdhg.h"
#include "agent_polish.h"
#include "agent_newton.h"
#include "agent_metric.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double wall_seconds()
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec * 1e-9;
}

template <typename Value>
static cudaError_t agent_vector_allocate(pdhg_solver_state_t *state, Value **pointer, size_t bytes)
{
    if (!state->vector_workspace)
        return cudaMalloc(pointer, bytes);
    const size_t aligned_bytes = (bytes + 255) & ~size_t(255);
    if (aligned_bytes > state->vector_workspace_bytes - state->vector_workspace_used)
        return cudaErrorMemoryAllocation;
    *pointer = reinterpret_cast<Value *>(static_cast<char *>(state->vector_workspace) + state->vector_workspace_used);
    state->vector_workspace_used += aligned_bytes;
    return cudaSuccess;
}

static cudaError_t agent_vector_release(pdhg_solver_state_t *state, void *pointer)
{
    const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(state->vector_workspace);
    if (state->vector_workspace && address >= begin && address - begin < state->vector_workspace_bytes)
        return cudaSuccess;
    return cudaFree(pointer);
}

__global__ void build_row_ind(const int *__restrict__ row_ptr, int num_rows, int *__restrict__ row_ind);
__global__ void fill_ones_kernel(double *__restrict__ values, int size);
__global__ void build_transpose_map(const int *__restrict__ A_row_ind,
                                    const int *__restrict__ A_col_ind,
                                    const int *__restrict__ At_row_ptr,
                                    const int *__restrict__ At_col_ind,
                                    int nnz,
                                    int *__restrict__ A_to_At);
__global__ void fill_finite_bounds_kernel(const double *__restrict__ lower_bound,
                                          const double *__restrict__ upper_bound,
                                          double *__restrict__ lower_bound_finite_val,
                                          double *__restrict__ upper_bound_finite_val,
                                          int num_elements);
__global__ void rescale_solution_kernel(double *__restrict__ primal_solution,
                                        double *__restrict__ dual_solution,
                                        const double *__restrict__ variable_rescaling,
                                        const double *__restrict__ constraint_rescaling,
                                        const double objective_vector_rescaling,
                                        const double constraint_bound_rescaling,
                                        int n_vars,
                                        int n_cons);
__global__ void compute_delta_solution_kernel(const double *__restrict__ initial_primal,
                                              const double *__restrict__ pdhg_primal,
                                              double *__restrict__ delta_primal,
                                              const double *__restrict__ initial_dual,
                                              const double *__restrict__ pdhg_dual,
                                              double *__restrict__ delta_dual,
                                              int n_vars,
                                              int n_cons);
static cupdlpx_result_t *create_result_from_state(pdhg_solver_state_t *state, const lp_problem_t *original_problem);
static void perform_restart(pdhg_solver_state_t *state, const pdhg_parameters_t *params);
static void initialize_step_size_and_primal_weight(pdhg_solver_state_t *state, const pdhg_parameters_t *params);
static pdhg_solver_state_t *initialize_solver_state(const lp_problem_t *working_problem,
                                                    const pdhg_parameters_t *params,
                                                    objective_sense_t original_objective_sense);
static void compute_fixed_point_error(pdhg_solver_state_t *state);
void pdhg_solver_state_free(pdhg_solver_state_t *state);
void rescale_info_free(rescale_info_t *info);

__global__ void compute_next_primal_solution_kernel(double *__restrict__ current_primal,
                                                    double *__restrict__ reflected_primal,
                                                    const double *__restrict__ initial_primal,
                                                    const double *__restrict__ dual_product,
                                                    const double *__restrict__ objective,
                                                    const double *__restrict__ var_lb,
                                                    const double *__restrict__ var_ub,
                                                    int n,
                                                    const double *__restrict__ d_step_size,
                                                    const int *__restrict__ d_base_count,
                                                    int k_offset,
                                                    double reflection_coeff);
__global__ void compute_next_primal_solution_major_kernel(double *__restrict__ current_primal,
                                                          double *__restrict__ pdhg_primal,
                                                          double *__restrict__ reflected_primal,
                                                          const double *__restrict__ initial_primal,
                                                          const double *__restrict__ dual_product,
                                                          const double *__restrict__ objective,
                                                          const double *__restrict__ var_lb,
                                                          const double *__restrict__ var_ub,
                                                          int n,
                                                          const double *__restrict__ d_step_size,
                                                          double *__restrict__ dual_slack,
                                                          const int *__restrict__ d_base_count,
                                                          int k_offset,
                                                          double reflection_coeff);
__global__ void compute_next_dual_solution_kernel(double *__restrict__ current_dual,
                                                  const double *__restrict__ initial_dual,
                                                  const double *__restrict__ primal_product,
                                                  const double *__restrict__ const_lb,
                                                  const double *__restrict__ const_ub,
                                                  int n,
                                                  const double *__restrict__ d_step_size,
                                                  const int *__restrict__ d_base_count,
                                                  int k_offset,
                                                  double reflection_coeff);
__global__ void compute_next_dual_solution_major_kernel(double *__restrict__ current_dual,
                                                        double *__restrict__ pdhg_dual,
                                                        double *__restrict__ reflected_dual,
                                                        const double *__restrict__ initial_dual,
                                                        const double *__restrict__ primal_product,
                                                        const double *__restrict__ const_lb,
                                                        const double *__restrict__ const_ub,
                                                        int n,
                                                        const double *__restrict__ d_step_size,
                                                        const int *__restrict__ d_base_count,
                                                        int k_offset,
                                                        double reflection_coeff);
void compute_next_primal_solution(pdhg_solver_state_t *state,
                                  const int k_offset,
                                  const double reflection_coefficient,
                                  bool is_major);
void compute_next_dual_solution(pdhg_solver_state_t *state,
                                const int k_offset,
                                const double reflection_coefficient,
                                bool is_major);
static void sync_step_sizes_to_gpu(pdhg_solver_state_t *state);
void sync_inner_count_to_gpu(pdhg_solver_state_t *state);
static void check_params_validity(const pdhg_parameters_t *params);
static cupdlpx_result_t *optimize_internal(const pdhg_parameters_t *params,
    const lp_problem_t *original_problem, bool use_reductions, double deadline);

static void restarted_iterations(pdhg_solver_state_t *state, const pdhg_parameters_t *params,
                                 double deadline)
{
    cudaGraphExec_t graph_exec = NULL;
    bool restarted = true;
    int last_polish = 0;
    int polish_attempts = 0;
    int newton_attempts = 0;
    int last_newton = 0;
    const int frequency = params->termination_evaluation_frequency;
    while (state->termination_reason == TERMINATION_REASON_UNSPECIFIED)
    {
        if (wall_seconds() >= deadline)
        {
            state->termination_reason = TERMINATION_REASON_TIME_LIMIT;
            break;
        }
        sync_inner_count_to_gpu(state);
        compute_next_primal_solution(state, 1, params->reflection_coefficient, true);
        compute_next_dual_solution(state, 1, params->reflection_coefficient, true);
        if (restarted)
        {
            compute_fixed_point_error(state);
            state->initial_fixed_point_error = state->fixed_point_error;
            restarted = false;
        }
        if (!graph_exec)
        {
            CUDA_CHECK(cudaStreamBeginCapture(state->stream, cudaStreamCaptureModeGlobal));
            for (int offset = 2; offset < frequency; ++offset)
            {
                compute_next_primal_solution(state, offset, params->reflection_coefficient, false);
                compute_next_dual_solution(state, offset, params->reflection_coefficient, false);
            }
            compute_next_primal_solution(state, frequency, params->reflection_coefficient, true);
            compute_next_dual_solution(state, frequency, params->reflection_coefficient, true);
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamEndCapture(state->stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        CUDA_CHECK(cudaGraphLaunch(graph_exec, state->stream));
        compute_fixed_point_error(state);
        compute_residual(state, params->optimality_norm);
        state->total_count += frequency;
        state->inner_count += frequency;
        check_termination_criteria(state, &params->termination_criteria);
        if (state->total_count % get_print_frequency(state->total_count) == 0)
            display_iteration_stats(state, params->verbose);
        if (state->termination_reason != TERMINATION_REASON_UNSPECIFIED)
            break;
        const double remaining = deadline - wall_seconds();
        if (remaining <= 0.0)
        {
            state->termination_reason = TERMINATION_REASON_TIME_LIMIT;
            break;
        }
        if (remaining > 2.0 && state->newton_eligible && newton_attempts < 3 &&
            state->total_count - last_newton >= (state->positive_bounded_matrix ? 600 : 1000) &&
            fmax(state->relative_primal_residual, state->relative_objective_gap) < 1e-4)
        {
            ++newton_attempts;
            last_newton = state->total_count;
            if (agent_newton_polish(state, params))
            {
                check_termination_criteria(state, &params->termination_criteria);
                if (state->termination_reason != TERMINATION_REASON_UNSPECIFIED)
                    break;
                restarted = true;
                continue;
            }
        }
        if (state->positive_bounded_matrix && polish_attempts < 4 &&
            state->total_count - last_polish >= 1000 && deadline - wall_seconds() > 2.0 &&
            fmax(state->relative_primal_residual, state->relative_objective_gap) < 1e-5)
        {
            last_polish = state->total_count;
            ++polish_attempts;
            if (agent_active_polish(state, params))
            {
                check_termination_criteria(state, &params->termination_criteria);
                restarted = true;
                continue;
            }
        }
        if (should_do_adaptive_restart(state, &params->restart_params, frequency))
        {
            perform_restart(state, params);
            sync_step_sizes_to_gpu(state);
            restarted = true;
        }
    }
    if (graph_exec)
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
}

cupdlpx_result_t *optimize(const pdhg_parameters_t *params, const lp_problem_t *original_problem)
{
    // The process limit is 60 s, including the fixed adapter and teardown.
    // A single monotonic deadline covers presolve, both solvers and any retry.
    const double deadline = wall_seconds() + fmin(54.0, params->termination_criteria.time_sec_limit);
    return optimize_internal(params, original_problem, true, deadline);
}

static cupdlpx_result_t *optimize_internal(const pdhg_parameters_t *params,
    const lp_problem_t *original_problem, bool use_reductions, double deadline)
{
    pdhg_parameters_t options = *params;
    const bool tall_sparse = original_problem->num_constraints > original_problem->num_variables &&
        original_problem->constraint_matrix_num_nonzeros <= 8000000;
    if (!use_reductions || !tall_sparse)
        options.presolve = false;
    params = &options;
    check_params_validity(params);

    print_initial_info(params, original_problem);

    lp_problem_t preprocessed_problem = preprocess_problem(original_problem, params);
    const lp_problem_t *working_problem = &preprocessed_problem;

    cupdlpx_presolve_info_t *presolve_info = NULL;
    if (params->presolve)
    {
        presolve_info = pslp_presolve(&preprocessed_problem, params);
        if (presolve_info->problem_solved_during_presolve)
        {
            cupdlpx_result_t *result = create_result_from_presolve(presolve_info, &preprocessed_problem);
            double error = agent_certify(&preprocessed_problem, result);
            if (error <= fmin(params->termination_criteria.eps_optimal_relative,
                params->termination_criteria.eps_feasible_relative))
            {
                cupdlpx_presolve_info_free(presolve_info);
                restore_original_objective_sense(result, original_problem->objective_sense);
                pdhg_final_log(result, params);
                free_preprocessed_problem(&preprocessed_problem, original_problem);
                return result;
            }
            cupdlpx_result_free(result);
            cupdlpx_presolve_info_free(presolve_info);
            presolve_info = NULL;
            options.presolve = false;
        }
        if (presolve_info)
            working_problem = presolve_info->reduced_problem;
    }

    const bool use_ipm = use_reductions && (tall_sparse ||
        agent_dense_candidate(original_problem->num_variables, original_problem->num_constraints,
                              original_problem->constraint_matrix_num_nonzeros));
    cupdlpx_result_t *warm_start = NULL;
    if (use_ipm && wall_seconds() < deadline)
    {
        bool postsolved = false;
        pdhg_parameters_t ipm_params = *params;
        ipm_params.termination_criteria.time_sec_limit = fmax(0.0, deadline - wall_seconds());
        cupdlpx_result_t *result = agent_ipm_solve(working_problem, &ipm_params,
            &preprocessed_problem, presolve_info, &postsolved);
        if (result)
        {
            if (presolve_info)
            {
                if (!postsolved)
                    pslp_postsolve(presolve_info, result, &preprocessed_problem);
                cupdlpx_presolve_info_free(presolve_info);
                presolve_info = NULL;
            }
            result->num_variables = preprocessed_problem.num_variables;
            result->num_constraints = preprocessed_problem.num_constraints;
            double error = agent_certify(&preprocessed_problem, result);
            if (error <= fmin(params->termination_criteria.eps_optimal_relative,
                              params->termination_criteria.eps_feasible_relative))
            {
                result->termination_reason = TERMINATION_REASON_OPTIMAL;
                restore_original_objective_sense(result, original_problem->objective_sense);
                pdhg_final_log(result, params);
                free_preprocessed_problem(&preprocessed_problem, original_problem);
                return result;
            }
            if (isfinite(error))
            {
                warm_start = result;
                preprocessed_problem.primal_start = result->primal_solution;
                preprocessed_problem.dual_start = result->dual_solution;
            }
            else
                cupdlpx_result_free(result);
            working_problem = &preprocessed_problem;
            options.presolve = false;
        }
    }
    if (deadline <= wall_seconds())
    {
        if (presolve_info)
            cupdlpx_presolve_info_free(presolve_info);
        if (warm_start)
        {
            warm_start->termination_reason = TERMINATION_REASON_TIME_LIMIT;
            restore_original_objective_sense(warm_start, original_problem->objective_sense);
        }
        free_preprocessed_problem(&preprocessed_problem, original_problem);
        return warm_start;
    }
    pdhg_solver_state_t *state = initialize_solver_state(working_problem, params, original_problem->objective_sense);
    if (warm_start)
    {
        preprocessed_problem.primal_start = original_problem->primal_start;
        preprocessed_problem.dual_start = original_problem->dual_start;
        cupdlpx_result_free(warm_start);
    }
    display_iteration_stats(state, params->verbose);

    initialize_step_size_and_primal_weight(state, params);
    if (state->metric && options.termination_evaluation_frequency > 50)
        options.termination_evaluation_frequency = 50;
    sync_step_sizes_to_gpu(state);

    state->start_time = clock();
    restarted_iterations(state, params, deadline);

    if (state->termination_reason == TERMINATION_REASON_UNSPECIFIED)
    {
        state->termination_reason = TERMINATION_REASON_ITERATION_LIMIT;
        compute_residual(state, params->optimality_norm);
        display_iteration_stats(state, params->verbose);
    }

    if (params->feasibility_polishing && deadline - wall_seconds() > 2.0 &&
        state->termination_reason != TERMINATION_REASON_DUAL_INFEASIBLE &&
        state->termination_reason != TERMINATION_REASON_PRIMAL_INFEASIBLE)
    {
        feasibility_polish(params, state);
    }

    cupdlpx_result_t *result = create_result_from_state(state, &preprocessed_problem);

    bool postsolve_failed = false;
    if (params->presolve && presolve_info)
    {
        pslp_postsolve(presolve_info, result, &preprocessed_problem);
        cupdlpx_presolve_info_free(presolve_info);
        result->num_variables = preprocessed_problem.num_variables;
        result->num_constraints = preprocessed_problem.num_constraints;
        result->num_nonzeros = preprocessed_problem.constraint_matrix_num_nonzeros;
        const double error = agent_certify(&preprocessed_problem, result);
        postsolve_failed = error > fmin(params->termination_criteria.eps_optimal_relative,
            params->termination_criteria.eps_feasible_relative);
        preprocessed_problem.primal_start = isfinite(error) ? result->primal_solution : NULL;
        preprocessed_problem.dual_start = isfinite(error) ? result->dual_solution : NULL;
    }

    pdhg_solver_state_free(state);
    CUDA_CHECK(cudaGetLastError());

    if (postsolve_failed && use_reductions && deadline - wall_seconds() > 1.0)
    {
        cupdlpx_result_t *refined = optimize_internal(params, &preprocessed_problem, false, deadline);
        if (refined)
        {
            const double original_error = agent_certify(&preprocessed_problem, result);
            const double refined_error = agent_certify(&preprocessed_problem, refined);
            if (refined_error < original_error)
            {
                cupdlpx_result_free(result);
                result = refined;
            }
            else
                cupdlpx_result_free(refined);
        }
    }

    restore_original_objective_sense(result, original_problem->objective_sense);
    pdhg_final_log(result, params);
    free_preprocessed_problem(&preprocessed_problem, original_problem);
    return result;
}

static void sync_step_sizes_to_gpu(pdhg_solver_state_t *state)
{
    double current_primal_step = state->step_size / state->primal_weight;
    double current_dual_step = state->step_size * state->primal_weight;

    CUDA_CHECK(cudaMemcpyAsync(
        state->d_primal_step_size, &current_primal_step, sizeof(double), cudaMemcpyHostToDevice, state->stream));
    CUDA_CHECK(cudaMemcpyAsync(
        state->d_dual_step_size, &current_dual_step, sizeof(double), cudaMemcpyHostToDevice, state->stream));
}

void sync_inner_count_to_gpu(pdhg_solver_state_t *state)
{
    CUDA_CHECK(
        cudaMemcpyAsync(state->d_inner_count, &state->inner_count, sizeof(int), cudaMemcpyHostToDevice, state->stream));
}

static void check_params_validity(const pdhg_parameters_t *params)
{
    if (params->termination_evaluation_frequency < 3)
    {
        fprintf(stderr,
                "Error: termination_evaluation_frequency must be >= 3 (got %d).\n",
                params->termination_evaluation_frequency);
        exit(EXIT_FAILURE);
    }
}

__global__ void compute_and_rescale_reduced_cost_kernel(double *__restrict__ reduced_cost,
                                                        const double *__restrict__ objective,
                                                        const double *__restrict__ dual_product,
                                                        const double *__restrict__ variable_rescaling,
                                                        const double objective_vector_rescaling,
                                                        const double constraint_bound_rescaling,
                                                        const double *__restrict__ variable_lower_bound,
                                                        const double *__restrict__ variable_upper_bound,
                                                        int n_vars)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vars)
    {
        double rc = (objective[i] - dual_product[i]) * variable_rescaling[i] / objective_vector_rescaling;

        if (!isfinite(variable_lower_bound[i]))
        {
            rc = fmin(rc, 0.0);
        }
        if (!isfinite(variable_upper_bound[i]))
        {
            rc = fmax(rc, 0.0);
        }
        reduced_cost[i] = rc;
    }
}

static pdhg_solver_state_t *initialize_solver_state(const lp_problem_t *working_problem,
                                                    const pdhg_parameters_t *params,
                                                    objective_sense_t original_objective_sense)
{
    pdhg_solver_state_t *state = (pdhg_solver_state_t *)safe_calloc(1, sizeof(pdhg_solver_state_t));

    int n_vars = working_problem->num_variables;
    int n_cons = working_problem->num_constraints;
    int nnz = working_problem->constraint_matrix_num_nonzeros;
    size_t var_bytes = n_vars * sizeof(double);
    size_t con_bytes = n_cons * sizeof(double);

    state->num_variables = n_vars;
    state->num_constraints = n_cons;
    state->objective_constant = working_problem->objective_constant;
    state->original_objective_sign = (original_objective_sense == OBJECTIVE_SENSE_MAXIMIZE) ? -1.0 : 1.0;

    state->constraint_matrix = (cu_sparse_matrix_csr_t *)safe_malloc(sizeof(cu_sparse_matrix_csr_t));
    state->constraint_matrix_t = (cu_sparse_matrix_csr_t *)safe_malloc(sizeof(cu_sparse_matrix_csr_t));

    state->constraint_matrix->num_rows = n_cons;
    state->constraint_matrix->num_cols = n_vars;
    state->constraint_matrix->num_nonzeros = nnz;

    state->constraint_matrix_t->num_rows = n_vars;
    state->constraint_matrix_t->num_cols = n_cons;
    state->constraint_matrix_t->num_nonzeros = nnz;

    state->termination_reason = TERMINATION_REASON_UNSPECIFIED;

    state->num_blocks_primal = (state->num_variables + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    state->num_blocks_dual = (state->num_constraints + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    state->num_blocks_primal_dual =
        (state->num_variables + state->num_constraints + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    state->num_blocks_nnz = (state->constraint_matrix->num_nonzeros + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    CUSPARSE_CHECK(cusparseCreate(&state->sparse_handle));
    CUBLAS_CHECK(cublasCreate(&state->blas_handle));
    CUBLAS_CHECK(cublasSetPointerMode(state->blas_handle, CUBLAS_POINTER_MODE_HOST));

#define ALLOC_AND_COPY(dest, src, bytes)                                                                               \
    CUDA_CHECK(cudaMalloc(&dest, bytes));                                                                              \
    CUDA_CHECK(cudaMemcpy(dest, src, bytes, cudaMemcpyHostToDevice));

    ALLOC_AND_COPY(
        state->constraint_matrix->row_ptr, working_problem->constraint_matrix_row_pointers, (n_cons + 1) * sizeof(int));
    ALLOC_AND_COPY(state->constraint_matrix->col_ind,
                   working_problem->constraint_matrix_col_indices,
                   working_problem->constraint_matrix_num_nonzeros * sizeof(int));
    ALLOC_AND_COPY(state->constraint_matrix->val,
                   working_problem->constraint_matrix_values,
                   working_problem->constraint_matrix_num_nonzeros * sizeof(double));

    CUDA_CHECK(cudaMalloc(&state->constraint_matrix->row_ind, nnz * sizeof(int)));
    build_row_ind<<<state->num_blocks_dual, THREADS_PER_BLOCK>>>(
        state->constraint_matrix->row_ptr, n_cons, state->constraint_matrix->row_ind);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMalloc(&state->constraint_matrix_t->row_ptr, (n_vars + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&state->constraint_matrix_t->col_ind,
                          working_problem->constraint_matrix_num_nonzeros * sizeof(int)));
    CUDA_CHECK(
        cudaMalloc(&state->constraint_matrix_t->val, working_problem->constraint_matrix_num_nonzeros * sizeof(double)));

    size_t buffer_size = 0;
    void *buffer = nullptr;
    CUSPARSE_CHECK(cusparseCsr2cscEx2_bufferSize(state->sparse_handle,
                                                 state->constraint_matrix->num_rows,
                                                 state->constraint_matrix->num_cols,
                                                 state->constraint_matrix->num_nonzeros,
                                                 state->constraint_matrix->val,
                                                 state->constraint_matrix->row_ptr,
                                                 state->constraint_matrix->col_ind,
                                                 state->constraint_matrix_t->val,
                                                 state->constraint_matrix_t->row_ptr,
                                                 state->constraint_matrix_t->col_ind,
                                                 CUDA_R_64F,
                                                 CUSPARSE_ACTION_NUMERIC,
                                                 CUSPARSE_INDEX_BASE_ZERO,
                                                 CUSPARSE_CSR2CSC_ALG_DEFAULT,
                                                 &buffer_size));
    CUDA_CHECK(cudaMalloc(&buffer, buffer_size));

    CUSPARSE_CHECK(cusparseCsr2cscEx2(state->sparse_handle,
                                      state->constraint_matrix->num_rows,
                                      state->constraint_matrix->num_cols,
                                      state->constraint_matrix->num_nonzeros,
                                      state->constraint_matrix->val,
                                      state->constraint_matrix->row_ptr,
                                      state->constraint_matrix->col_ind,
                                      state->constraint_matrix_t->val,
                                      state->constraint_matrix_t->row_ptr,
                                      state->constraint_matrix_t->col_ind,
                                      CUDA_R_64F,
                                      CUSPARSE_ACTION_NUMERIC,
                                      CUSPARSE_INDEX_BASE_ZERO,
                                      CUSPARSE_CSR2CSC_ALG_DEFAULT,
                                      buffer));

    CUDA_CHECK(cudaFree(buffer));

    CUDA_CHECK(cudaMalloc(&state->constraint_matrix_t->row_ind, nnz * sizeof(int)));
    build_row_ind<<<state->num_blocks_primal, THREADS_PER_BLOCK>>>(
        state->constraint_matrix_t->row_ptr, n_vars, state->constraint_matrix_t->row_ind);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMalloc(&state->constraint_matrix->transpose_map, nnz * sizeof(int)));
    state->constraint_matrix_t->transpose_map = NULL;
    build_transpose_map<<<state->num_blocks_nnz, THREADS_PER_BLOCK>>>(state->constraint_matrix->row_ind,
                                                                      state->constraint_matrix->col_ind,
                                                                      state->constraint_matrix_t->row_ptr,
                                                                      state->constraint_matrix_t->col_ind,
                                                                      nnz,
                                                                      state->constraint_matrix->transpose_map);
    CUDA_CHECK(cudaGetLastError());

    state->vector_workspace_bytes = 14 * ((var_bytes + 255) & ~size_t(255)) +
        13 * ((con_bytes + 255) & ~size_t(255)) + 3 * 256;
    CUDA_CHECK(cudaMalloc(&state->vector_workspace, state->vector_workspace_bytes));

#define ALLOC_VECTOR_AND_COPY(dest, src, bytes)                                                                         \
    CUDA_CHECK(agent_vector_allocate(state, &dest, bytes));                                                              \
    CUDA_CHECK(cudaMemcpy(dest, src, bytes, cudaMemcpyHostToDevice));

    ALLOC_VECTOR_AND_COPY(state->variable_lower_bound, working_problem->variable_lower_bound, var_bytes);
    ALLOC_VECTOR_AND_COPY(state->variable_upper_bound, working_problem->variable_upper_bound, var_bytes);
    ALLOC_VECTOR_AND_COPY(state->objective_vector, working_problem->objective_vector, var_bytes);
    ALLOC_VECTOR_AND_COPY(state->constraint_lower_bound, working_problem->constraint_lower_bound, con_bytes);
    ALLOC_VECTOR_AND_COPY(state->constraint_upper_bound, working_problem->constraint_upper_bound, con_bytes);

#define ALLOC_ZERO(dest, bytes)                                                                                        \
    CUDA_CHECK(agent_vector_allocate(state, &dest, bytes));                                                             \
    CUDA_CHECK(cudaMemset(dest, 0, bytes));

    ALLOC_ZERO(state->initial_primal_solution, var_bytes);
    ALLOC_ZERO(state->current_primal_solution, var_bytes);
    ALLOC_ZERO(state->pdhg_primal_solution, var_bytes);
    ALLOC_ZERO(state->reflected_primal_solution, var_bytes);
    ALLOC_ZERO(state->dual_product, var_bytes);
    ALLOC_ZERO(state->dual_slack, var_bytes);
    ALLOC_ZERO(state->dual_residual, var_bytes);
    ALLOC_ZERO(state->delta_primal_solution, var_bytes);

    ALLOC_ZERO(state->initial_dual_solution, con_bytes);
    ALLOC_ZERO(state->current_dual_solution, con_bytes);
    ALLOC_ZERO(state->pdhg_dual_solution, con_bytes);
    ALLOC_ZERO(state->reflected_dual_solution, con_bytes);
    ALLOC_ZERO(state->primal_product, con_bytes);
    ALLOC_ZERO(state->primal_slack, con_bytes);
    ALLOC_ZERO(state->primal_residual, con_bytes);
    ALLOC_ZERO(state->delta_dual_solution, con_bytes);

    if (working_problem->primal_start)
    {
        CUDA_CHECK(cudaMemcpy(
            state->initial_primal_solution, working_problem->primal_start, var_bytes, cudaMemcpyHostToDevice));
    }
    if (working_problem->dual_start)
    {
        CUDA_CHECK(
            cudaMemcpy(state->initial_dual_solution, working_problem->dual_start, con_bytes, cudaMemcpyHostToDevice));
    }

    rescale_info_t *rescale_info = rescale_problem(params, state);

    state->constraint_rescaling = rescale_info->con_rescale;
    state->variable_rescaling = rescale_info->var_rescale;
    state->constraint_bound_rescaling = rescale_info->con_bound_rescale;
    state->objective_vector_rescaling = rescale_info->obj_vec_rescale;
    state->rescaling_time_sec = rescale_info->rescaling_time_sec;
    if (n_cons > 0)
    {
        int minimum_index = 1, maximum_index = 1;
        double minimum_scale = 1.0, maximum_scale = 1.0;
        CUBLAS_CHECK(cublasIdamin(state->blas_handle, n_cons, state->constraint_rescaling, 1, &minimum_index));
        CUBLAS_CHECK(cublasIdamax(state->blas_handle, n_cons, state->constraint_rescaling, 1, &maximum_index));
        CUDA_CHECK(cudaMemcpy(&minimum_scale, state->constraint_rescaling + minimum_index - 1,
            sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&maximum_scale, state->constraint_rescaling + maximum_index - 1,
            sizeof(double), cudaMemcpyDeviceToHost));
        state->primal_weight_balance = maximum_scale > 1e4 * minimum_scale ? 0.25 : 0.0;
        if (params->verbose)
            fprintf(stderr, "Scaling range %.5g residual balance %.3g\n", maximum_scale / minimum_scale,
                state->primal_weight_balance);
    }
    state->positive_bounded_matrix = nnz > 1000000 && state->primal_weight_balance == 0.0;
    for (int column = 0; state->positive_bounded_matrix && column < n_vars; ++column)
        if (!isfinite(working_problem->variable_lower_bound[column]) || !isfinite(working_problem->variable_upper_bound[column]))
            state->positive_bounded_matrix = false;
    state->newton_eligible = state->positive_bounded_matrix && (long long)nnz > 4LL * n_vars;
    for (int entry = 0; state->positive_bounded_matrix && entry < nnz; ++entry)
        if (working_problem->constraint_matrix_values[entry] < 0.0)
            state->positive_bounded_matrix = false;

    rescale_info->con_rescale = NULL;
    rescale_info->var_rescale = NULL;
    rescale_info_free(rescale_info);

    CUDA_CHECK(cudaMemcpy(
        state->current_primal_solution, state->initial_primal_solution, var_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(
        cudaMemcpy(state->current_dual_solution, state->initial_dual_solution, con_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(
        cudaMemcpy(state->pdhg_primal_solution, state->initial_primal_solution, var_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(
        cudaMemcpy(state->pdhg_dual_solution, state->initial_dual_solution, con_bytes, cudaMemcpyDeviceToDevice));

    CUDA_CHECK(agent_vector_allocate(state, &state->constraint_lower_bound_finite_val, con_bytes));
    CUDA_CHECK(agent_vector_allocate(state, &state->constraint_upper_bound_finite_val, con_bytes));
    CUDA_CHECK(agent_vector_allocate(state, &state->variable_lower_bound_finite_val, var_bytes));
    CUDA_CHECK(agent_vector_allocate(state, &state->variable_upper_bound_finite_val, var_bytes));

    fill_finite_bounds_kernel<<<state->num_blocks_dual, THREADS_PER_BLOCK>>>(state->constraint_lower_bound,
                                                                             state->constraint_upper_bound,
                                                                             state->constraint_lower_bound_finite_val,
                                                                             state->constraint_upper_bound_finite_val,
                                                                             n_cons);

    fill_finite_bounds_kernel<<<state->num_blocks_primal, THREADS_PER_BLOCK>>>(state->variable_lower_bound,
                                                                               state->variable_upper_bound,
                                                                               state->variable_lower_bound_finite_val,
                                                                               state->variable_upper_bound_finite_val,
                                                                               n_vars);

    CUDA_CHECK(cudaFree(state->constraint_matrix->row_ind));
    state->constraint_matrix->row_ind = NULL;
    CUDA_CHECK(cudaFree(state->constraint_matrix_t->row_ind));
    state->constraint_matrix_t->row_ind = NULL;
    CUDA_CHECK(cudaFree(state->constraint_matrix->transpose_map));
    state->constraint_matrix->transpose_map = NULL;

    double sum_of_squares = 0.0;
    double max_val = 0.0;
    double val = 0.0;
    for (int i = 0; i < n_vars; ++i)
    {
        if (params->optimality_norm == NORM_TYPE_L_INF)
        {
            val = fabs(working_problem->objective_vector[i]);
            if (val > max_val)
                max_val = val;
        }
        else
        {
            sum_of_squares += working_problem->objective_vector[i] * working_problem->objective_vector[i];
        }
    }

    if (params->optimality_norm == NORM_TYPE_L_INF)
    {
        state->objective_vector_norm = max_val;
    }
    else
    {
        state->objective_vector_norm = sqrt(sum_of_squares);
    }

    sum_of_squares = 0.0;
    max_val = 0.0;
    val = 0.0;
    for (int i = 0; i < n_cons; ++i)
    {
        double lower = working_problem->constraint_lower_bound[i];
        double upper = working_problem->constraint_upper_bound[i];

        if (params->optimality_norm == NORM_TYPE_L_INF)
        {
            if (isfinite(lower) && (lower != upper))
            {
                val = fabs(lower);
                if (val > max_val)
                    max_val = val;
            }
            if (isfinite(upper))
            {
                val = fabs(upper);
                if (val > max_val)
                    max_val = val;
            }
        }
        else
        {
            if (isfinite(lower) && (lower != upper))
            {
                sum_of_squares += lower * lower;
            }
            if (isfinite(upper))
            {
                sum_of_squares += upper * upper;
            }
        }
    }
    if (params->optimality_norm == NORM_TYPE_L_INF)
    {
        state->constraint_bound_norm = max_val;
    }
    else
    {
        state->constraint_bound_norm = sqrt(sum_of_squares);
    }

    state->best_primal_dual_residual_gap = INFINITY;
    state->last_trial_fixed_point_error = INFINITY;
    state->step_size = 0.0;
    state->is_this_major_iteration = false;

    CUDA_CHECK(agent_vector_allocate(state, &state->d_primal_step_size, sizeof(double)));
    CUDA_CHECK(agent_vector_allocate(state, &state->d_dual_step_size, sizeof(double)));
    CUDA_CHECK(agent_vector_allocate(state, &state->d_inner_count, sizeof(int)));

    CUDA_CHECK(cudaMemset(state->d_primal_step_size, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(state->d_dual_step_size, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(state->d_inner_count, 0, sizeof(int)));

    CUDA_CHECK(agent_vector_allocate(state, &state->ones_primal_d, state->num_variables * sizeof(double)));
    CUDA_CHECK(agent_vector_allocate(state, &state->ones_dual_d, state->num_constraints * sizeof(double)));

    fill_ones_kernel<<<state->num_blocks_primal, THREADS_PER_BLOCK>>>(state->ones_primal_d, state->num_variables);
    fill_ones_kernel<<<state->num_blocks_dual, THREADS_PER_BLOCK>>>(state->ones_dual_d, state->num_constraints);

    // --- CUDA Graph Initialization ---
    CUDA_CHECK(cudaStreamCreate(&state->stream));
    CUSPARSE_CHECK(cusparseSetStream(state->sparse_handle, state->stream));
    CUBLAS_CHECK(cublasSetStream(state->blas_handle, state->stream));

    state->spmv_ctx = cupdlpx_spmv_ctx_create(state->sparse_handle,
                                              state->constraint_matrix,
                                              state->constraint_matrix_t,
                                              state->pdhg_primal_solution,
                                              state->primal_product,
                                              state->pdhg_dual_solution,
                                              state->dual_product);

    if (params->verbose)
    {
        printf("---------------------------------------------------------------------"
               "------------------\n");
        printf("%s | %s | %s | %s \n",
               "   runtime    ",
               "    objective     ",
               "  absolute residuals   ",
               "  relative residuals   ");
        printf("%s %s | %s %s | %s %s %s | %s %s %s \n",
               "  iter",
               "  time ",
               " pr obj ",
               "  du obj ",
               " pr res",
               " du res",
               "  gap  ",
               " pr res",
               " du res",
               "  gap  ");
        printf("---------------------------------------------------------------------"
               "------------------\n");
    }

    return state;
}

__global__ void build_row_ind(const int *__restrict__ row_ptr, int num_rows, int *__restrict__ row_ind)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_rows)
        return;

    int s = row_ptr[i];
    int e = row_ptr[i + 1];

    for (int k = s; k < e; ++k)
    {
        row_ind[k] = i;
    }
}

__global__ void build_transpose_map(const int *__restrict__ A_row_ind,
                                    const int *__restrict__ A_col_ind,
                                    const int *__restrict__ At_row_ptr,
                                    const int *__restrict__ At_col_ind,
                                    int nnz,
                                    int *__restrict__ A_to_At)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz)
        return;

    int i = A_row_ind[k];
    int j = A_col_ind[k];

    int start = At_row_ptr[j];
    int end = At_row_ptr[j + 1];

    int pos = -1;
    for (int idx = start; idx < end; ++idx)
    {
        if (At_col_ind[idx] == i)
        {
            pos = idx;
            break;
        }
    }

    if (pos < 0)
        return;

    A_to_At[k] = pos;
}

__global__ void fill_finite_bounds_kernel(const double *__restrict__ lb,
                                          const double *__restrict__ ub,
                                          double *__restrict__ lb_finite,
                                          double *__restrict__ ub_finite,
                                          int num_elements)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_elements)
        return;

    double Li = lb[i];
    double Ui = ub[i];

    lb_finite[i] = isfinite(Li) ? Li : 0.0;
    ub_finite[i] = isfinite(Ui) ? Ui : 0.0;
}

__global__ void compute_next_primal_solution_kernel(double *__restrict__ current_primal,
                                                    double *__restrict__ reflected_primal,
                                                    const double *__restrict__ initial_primal,
                                                    const double *__restrict__ dual_product,
                                                    const double *__restrict__ objective,
                                                    const double *__restrict__ var_lb,
                                                    const double *__restrict__ var_ub,
                                                    int n,
                                                    const double *__restrict__ d_step_size,
                                                    const int *__restrict__ d_base_count,
                                                    int k_offset,
                                                    double reflection_coeff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double step_size = *d_step_size;
    int current_k = *d_base_count + k_offset;
    double weight = (double)current_k / (current_k + 1.0);
    if (i < n)
    {
        double temp = current_primal[i] - step_size * (objective[i] - dual_product[i]);
        double temp_proj = fmax(var_lb[i], fmin(temp, var_ub[i]));
        reflected_primal[i] = 2.0 * temp_proj - current_primal[i];
        double reflected = reflection_coeff * reflected_primal[i] + (1.0 - reflection_coeff) * current_primal[i];
        current_primal[i] = weight * reflected + (1.0 - weight) * initial_primal[i];
    }
}

__global__ void compute_next_primal_solution_major_kernel(double *__restrict__ current_primal,
                                                          double *__restrict__ pdhg_primal,
                                                          double *__restrict__ reflected_primal,
                                                          const double *__restrict__ initial_primal,
                                                          const double *__restrict__ dual_product,
                                                          const double *__restrict__ objective,
                                                          const double *__restrict__ var_lb,
                                                          const double *__restrict__ var_ub,
                                                          int n,
                                                          const double *__restrict__ d_step_size,
                                                          double *__restrict__ dual_slack,
                                                          const int *__restrict__ d_base_count,
                                                          int k_offset,
                                                          double reflection_coeff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double step_size = *d_step_size;
    int current_k = *d_base_count + k_offset;
    double weight = (double)current_k / (current_k + 1.0);
    if (i < n)
    {
        double temp = current_primal[i] - step_size * (objective[i] - dual_product[i]);
        pdhg_primal[i] = fmax(var_lb[i], fmin(temp, var_ub[i]));
        dual_slack[i] = (pdhg_primal[i] - temp) / step_size;
        reflected_primal[i] = 2.0 * pdhg_primal[i] - current_primal[i];
        double reflected = reflection_coeff * reflected_primal[i] + (1.0 - reflection_coeff) * current_primal[i];
        current_primal[i] = weight * reflected + (1.0 - weight) * initial_primal[i];
    }
}

__global__ void compute_next_dual_solution_kernel(double *__restrict__ current_dual,
                                                  const double *__restrict__ initial_dual,
                                                  const double *__restrict__ primal_product,
                                                  const double *__restrict__ const_lb,
                                                  const double *__restrict__ const_ub,
                                                  int n,
                                                  const double *__restrict__ d_step_size,
                                                  const int *__restrict__ d_base_count,
                                                  int k_offset,
                                                  double reflection_coeff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double step_size = *d_step_size;
    int current_k = *d_base_count + k_offset;
    double weight = (double)current_k / (current_k + 1.0);
    if (i < n)
    {
        double temp = current_dual[i] / step_size - primal_product[i];
        double temp_proj = fmax(-const_ub[i], fmin(temp, -const_lb[i]));
        double reflected = reflection_coeff * (2.0 * (temp - temp_proj) * step_size - current_dual[i]) +
            (1.0 - reflection_coeff) * current_dual[i];
        current_dual[i] = weight * reflected + (1.0 - weight) * initial_dual[i];
    }
}

__global__ void compute_next_dual_solution_major_kernel(double *__restrict__ current_dual,
                                                        double *__restrict__ pdhg_dual,
                                                        double *__restrict__ reflected_dual,
                                                        const double *__restrict__ initial_dual,
                                                        const double *__restrict__ primal_product,
                                                        const double *__restrict__ const_lb,
                                                        const double *__restrict__ const_ub,
                                                        int n,
                                                        const double *__restrict__ d_step_size,
                                                        const int *__restrict__ d_base_count,
                                                        int k_offset,
                                                        double reflection_coeff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double step_size = *d_step_size;
    int current_k = *d_base_count + k_offset;
    double weight = (double)current_k / (current_k + 1.0);
    if (i < n)
    {
        double temp = current_dual[i] / step_size - primal_product[i];
        double temp_proj = fmax(-const_ub[i], fmin(temp, -const_lb[i]));
        pdhg_dual[i] = (temp - temp_proj) * step_size;
        reflected_dual[i] = 2.0 * pdhg_dual[i] - current_dual[i];
        double reflected = reflection_coeff * reflected_dual[i] + (1.0 - reflection_coeff) * current_dual[i];
        current_dual[i] = weight * reflected + (1.0 - weight) * initial_dual[i];
    }
}

__global__ void rescale_solution_kernel(double *__restrict__ primal_solution,
                                        double *__restrict__ dual_solution,
                                        const double *__restrict__ variable_rescaling,
                                        const double *__restrict__ constraint_rescaling,
                                        const double objective_vector_rescaling,
                                        const double constraint_bound_rescaling,
                                        int n_vars,
                                        int n_cons)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vars)
    {
        primal_solution[i] = primal_solution[i] / variable_rescaling[i] / constraint_bound_rescaling;
    }
    else if (i < n_vars + n_cons)
    {
        int idx = i - n_vars;
        dual_solution[idx] = dual_solution[idx] / constraint_rescaling[idx] / objective_vector_rescaling;
    }
}

__global__ void compute_delta_solution_kernel(const double *__restrict__ initial_primal,
                                              const double *__restrict__ pdhg_primal,
                                              double *__restrict__ delta_primal,
                                              const double *__restrict__ initial_dual,
                                              const double *__restrict__ pdhg_dual,
                                              double *__restrict__ delta_dual,
                                              int n_vars,
                                              int n_cons)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vars)
    {
        delta_primal[i] = (pdhg_primal[i] - initial_primal[i]);
    }
    else if (i < n_vars + n_cons)
    {
        int idx = i - n_vars;
        delta_dual[idx] = (pdhg_dual[idx] - initial_dual[idx]);
    }
}

void compute_next_primal_solution(pdhg_solver_state_t *state,
                                  const int k_offset,
                                  const double reflection_coefficient,
                                  bool is_major)
{
    if (agent_metric_step(state, k_offset, reflection_coefficient, is_major, true))
        return;
    if (agent_primal_step(state, k_offset, reflection_coefficient, is_major))
        return;
    cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, state->current_dual_solution, state->dual_product);

    double step = state->step_size / state->primal_weight;

    if (is_major)
    {
        compute_next_primal_solution_major_kernel<<<state->num_blocks_primal, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->current_primal_solution,
            state->pdhg_primal_solution,
            state->reflected_primal_solution,
            state->initial_primal_solution,
            state->dual_product,
            state->objective_vector,
            state->variable_lower_bound,
            state->variable_upper_bound,
            state->num_variables,
            state->d_primal_step_size,
            state->dual_slack,
            state->d_inner_count,
            k_offset,
            reflection_coefficient);
    }
    else
    {
        compute_next_primal_solution_kernel<<<state->num_blocks_primal, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->current_primal_solution,
            state->reflected_primal_solution,
            state->initial_primal_solution,
            state->dual_product,
            state->objective_vector,
            state->variable_lower_bound,
            state->variable_upper_bound,
            state->num_variables,
            state->d_primal_step_size,
            state->d_inner_count,
            k_offset,
            reflection_coefficient);
    }
}

void compute_next_dual_solution(pdhg_solver_state_t *state,
                                const int k_offset,
                                const double reflection_coefficient,
                                bool is_major)
{
    if (agent_metric_step(state, k_offset, reflection_coefficient, is_major, false))
        return;
    if (agent_dual_step(state, k_offset, reflection_coefficient, is_major))
        return;
    cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, state->reflected_primal_solution, state->primal_product);

    double step = state->step_size * state->primal_weight;

    if (is_major)
    {
        compute_next_dual_solution_major_kernel<<<state->num_blocks_dual, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->current_dual_solution,
            state->pdhg_dual_solution,
            state->reflected_dual_solution,
            state->initial_dual_solution,
            state->primal_product,
            state->constraint_lower_bound,
            state->constraint_upper_bound,
            state->num_constraints,
            state->d_dual_step_size,
            state->d_inner_count,
            k_offset,
            reflection_coefficient);
    }
    else
    {
        compute_next_dual_solution_kernel<<<state->num_blocks_dual, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->current_dual_solution,
            state->initial_dual_solution,
            state->primal_product,
            state->constraint_lower_bound,
            state->constraint_upper_bound,
            state->num_constraints,
            state->d_dual_step_size,
            state->d_inner_count,
            k_offset,
            reflection_coefficient);
    }
}

static void perform_restart(pdhg_solver_state_t *state, const pdhg_parameters_t *params)
{
    compute_delta_solution_kernel<<<state->num_blocks_primal_dual, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->initial_primal_solution,
        state->pdhg_primal_solution,
        state->delta_primal_solution,
        state->initial_dual_solution,
        state->pdhg_dual_solution,
        state->delta_dual_solution,
        state->num_variables,
        state->num_constraints);

    double primal_dist, dual_dist;
    if (!agent_metric_norms(state, &primal_dist, &dual_dist))
    {
        CUBLAS_CHECK(
            cublasDnrm2_v2_64(state->blas_handle, state->num_variables, state->delta_primal_solution, 1, &primal_dist));
        CUBLAS_CHECK(
            cublasDnrm2_v2_64(state->blas_handle, state->num_constraints, state->delta_dual_solution, 1, &dual_dist));
    }

    double ratio_infeas = state->relative_dual_residual / state->relative_primal_residual;
    const double proportional_gain = params->restart_params.k_p;

    if (primal_dist > 1e-16 && dual_dist > 1e-16 && primal_dist < 1e12 && dual_dist < 1e12 && ratio_infeas > 1e-8 &&
        ratio_infeas < 1e8)
    {
        double error = log(dual_dist) - log(primal_dist) - log(state->primal_weight);
        error -= state->primal_weight_balance * log(ratio_infeas);
        state->primal_weight_error_sum *= params->restart_params.i_smooth;
        state->primal_weight_error_sum += error;
        double delta_error = error - state->primal_weight_last_error;
        state->primal_weight *=
            exp(proportional_gain * error + params->restart_params.k_i * state->primal_weight_error_sum +
                params->restart_params.k_d * delta_error);
        state->primal_weight_last_error = error;
    }
    else
    {
        state->primal_weight = state->best_primal_weight;
        state->primal_weight_error_sum = 0.0;
        state->primal_weight_last_error = 0.0;
    }

    double primal_dual_residual_gap = fabs(log10(state->relative_dual_residual / state->relative_primal_residual));
    if (primal_dual_residual_gap < state->best_primal_dual_residual_gap)
    {
        state->best_primal_dual_residual_gap = primal_dual_residual_gap;
        state->best_primal_weight = state->primal_weight;
    }

    CUDA_CHECK(cudaMemcpy(state->initial_primal_solution,
                          state->pdhg_primal_solution,
                          state->num_variables * sizeof(double),
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(state->current_primal_solution,
                          state->pdhg_primal_solution,
                          state->num_variables * sizeof(double),
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(state->initial_dual_solution,
                          state->pdhg_dual_solution,
                          state->num_constraints * sizeof(double),
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(state->current_dual_solution,
                          state->pdhg_dual_solution,
                          state->num_constraints * sizeof(double),
                          cudaMemcpyDeviceToDevice));

    state->inner_count = 0;
    state->last_trial_fixed_point_error = INFINITY;
}

static void initialize_step_size_and_primal_weight(pdhg_solver_state_t *state, const pdhg_parameters_t *params)
{
    agent_metric_initialize(state, params->verbose);
    agent_pdhg_initialize(state);
    if (state->constraint_matrix->num_nonzeros == 0)
    {
        state->step_size = 1.0;
    }
    else
    {
        const bool use_norm_bound = (state->positive_bounded_matrix ||
            (long long)state->constraint_matrix->num_nonzeros <= 3LL * state->num_variables) && !state->metric &&
            params->has_pock_chambolle_alpha && params->pock_chambolle_alpha == 1.0;
        double max_sv = use_norm_bound ? 1.0 :
            agent_metric_spectral(state, params->sv_max_iter, params->sv_tol);
        if (max_sv == 0.0)
            max_sv = agent_spectral_norm(state, params->sv_max_iter, params->sv_tol);
        state->step_size = 0.998 / max_sv;
    }

    if (params->bound_objective_rescaling)
    {
        state->primal_weight = 1.0;
    }
    else
    {
        state->primal_weight = (state->objective_vector_norm + 1.0) / (state->constraint_bound_norm + 1.0);
    }
    state->best_primal_weight = state->primal_weight;
}

static void compute_fixed_point_error(pdhg_solver_state_t *state)
{
    compute_delta_solution_kernel<<<state->num_blocks_primal_dual, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->pdhg_primal_solution,
        state->reflected_primal_solution,
        state->delta_primal_solution,
        state->pdhg_dual_solution,
        state->reflected_dual_solution,
        state->delta_dual_solution,
        state->num_variables,
        state->num_constraints);

    cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, state->delta_dual_solution, state->dual_product);

    double interaction, movement;

    double primal_norm = 0.0;
    double dual_norm = 0.0;
    double cross_term = 0.0;

    if (!agent_metric_norms(state, &primal_norm, &dual_norm))
    {
        CUBLAS_CHECK(
            cublasDnrm2_v2_64(state->blas_handle, state->num_constraints, state->delta_dual_solution, 1, &dual_norm));
        CUBLAS_CHECK(
            cublasDnrm2_v2_64(state->blas_handle, state->num_variables, state->delta_primal_solution, 1, &primal_norm));
    }
    movement = primal_norm * primal_norm * state->primal_weight + dual_norm * dual_norm / state->primal_weight;

    CUBLAS_CHECK(cublasDdot(state->blas_handle,
                            state->num_variables,
                            state->dual_product,
                            1,
                            state->delta_primal_solution,
                            1,
                            &cross_term));
    interaction = 2 * state->step_size * cross_term;

    state->fixed_point_error = sqrt(movement + interaction);
}

void pdhg_solver_state_free(pdhg_solver_state_t *state)
{
    if (state)
    {
        agent_newton_free(state->newton);
        agent_metric_free(state->metric);
    }
    if (state)
        agent_active_polish_free(state->active_polish);
    if (state == NULL)
    {
        return;
    }

    if (state->spmv_ctx)
        cupdlpx_spmv_ctx_destroy(state->spmv_ctx);
    if (state->sparse_handle)
        CUSPARSE_CHECK(cusparseDestroy(state->sparse_handle));
    if (state->blas_handle)
        CUBLAS_CHECK(cublasDestroy(state->blas_handle));
    if (state->stream)
        CUDA_CHECK(cudaStreamDestroy(state->stream));

    if (state->variable_lower_bound)
        CUDA_CHECK(agent_vector_release(state, state->variable_lower_bound));
    if (state->variable_upper_bound)
        CUDA_CHECK(agent_vector_release(state, state->variable_upper_bound));
    if (state->objective_vector)
        CUDA_CHECK(agent_vector_release(state, state->objective_vector));
    if (state->constraint_matrix->row_ptr)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix->row_ptr));
    if (state->constraint_matrix->col_ind)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix->col_ind));
    if (state->constraint_matrix->row_ind)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix->row_ind));
    if (state->constraint_matrix->val)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix->val));
    if (state->constraint_matrix->transpose_map)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix->transpose_map));
    if (state->constraint_matrix_t->row_ptr)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix_t->row_ptr));
    if (state->constraint_matrix_t->col_ind)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix_t->col_ind));
    if (state->constraint_matrix_t->row_ind)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix_t->row_ind));
    if (state->constraint_matrix_t->val)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix_t->val));
    if (state->constraint_matrix_t->transpose_map)
        CUDA_CHECK(agent_vector_release(state, state->constraint_matrix_t->transpose_map));
    if (state->constraint_lower_bound)
        CUDA_CHECK(agent_vector_release(state, state->constraint_lower_bound));
    if (state->constraint_upper_bound)
        CUDA_CHECK(agent_vector_release(state, state->constraint_upper_bound));
    if (state->constraint_lower_bound_finite_val)
        CUDA_CHECK(agent_vector_release(state, state->constraint_lower_bound_finite_val));
    if (state->constraint_upper_bound_finite_val)
        CUDA_CHECK(agent_vector_release(state, state->constraint_upper_bound_finite_val));
    if (state->variable_lower_bound_finite_val)
        CUDA_CHECK(agent_vector_release(state, state->variable_lower_bound_finite_val));
    if (state->variable_upper_bound_finite_val)
        CUDA_CHECK(agent_vector_release(state, state->variable_upper_bound_finite_val));
    if (state->initial_primal_solution)
        CUDA_CHECK(agent_vector_release(state, state->initial_primal_solution));
    if (state->current_primal_solution)
        CUDA_CHECK(agent_vector_release(state, state->current_primal_solution));
    if (state->pdhg_primal_solution)
        CUDA_CHECK(agent_vector_release(state, state->pdhg_primal_solution));
    if (state->reflected_primal_solution)
        CUDA_CHECK(agent_vector_release(state, state->reflected_primal_solution));
    if (state->dual_product)
        CUDA_CHECK(agent_vector_release(state, state->dual_product));
    if (state->initial_dual_solution)
        CUDA_CHECK(agent_vector_release(state, state->initial_dual_solution));
    if (state->current_dual_solution)
        CUDA_CHECK(agent_vector_release(state, state->current_dual_solution));
    if (state->pdhg_dual_solution)
        CUDA_CHECK(agent_vector_release(state, state->pdhg_dual_solution));
    if (state->reflected_dual_solution)
        CUDA_CHECK(agent_vector_release(state, state->reflected_dual_solution));
    if (state->primal_product)
        CUDA_CHECK(agent_vector_release(state, state->primal_product));
    if (state->constraint_rescaling)
        CUDA_CHECK(agent_vector_release(state, state->constraint_rescaling));
    if (state->variable_rescaling)
        CUDA_CHECK(agent_vector_release(state, state->variable_rescaling));
    if (state->primal_slack)
        CUDA_CHECK(agent_vector_release(state, state->primal_slack));
    if (state->dual_slack)
        CUDA_CHECK(agent_vector_release(state, state->dual_slack));
    if (state->primal_residual)
        CUDA_CHECK(agent_vector_release(state, state->primal_residual));
    if (state->dual_residual)
        CUDA_CHECK(agent_vector_release(state, state->dual_residual));
    if (state->delta_primal_solution)
        CUDA_CHECK(agent_vector_release(state, state->delta_primal_solution));
    if (state->delta_dual_solution)
        CUDA_CHECK(agent_vector_release(state, state->delta_dual_solution));
    if (state->ones_primal_d)
        CUDA_CHECK(agent_vector_release(state, state->ones_primal_d));
    if (state->ones_dual_d)
        CUDA_CHECK(agent_vector_release(state, state->ones_dual_d));
    if (state->d_primal_step_size)
        CUDA_CHECK(agent_vector_release(state, state->d_primal_step_size));
    if (state->d_dual_step_size)
        CUDA_CHECK(agent_vector_release(state, state->d_dual_step_size));
    if (state->d_inner_count)
        CUDA_CHECK(agent_vector_release(state, state->d_inner_count));

    if (state->constraint_matrix)
        free(state->constraint_matrix);
    if (state->constraint_matrix_t)
        free(state->constraint_matrix_t);

    if (state->vector_workspace)
        CUDA_CHECK(cudaFree(state->vector_workspace));
    free(state);
}

void rescale_info_free(rescale_info_t *info)
{
    if (info == NULL)
    {
        return;
    }

    CUDA_CHECK(cudaFree(info->con_rescale));
    CUDA_CHECK(cudaFree(info->var_rescale));

    free(info);
}

static cupdlpx_result_t *create_result_from_state(pdhg_solver_state_t *state, const lp_problem_t *original_problem)
{
    cupdlpx_result_t *results = (cupdlpx_result_t *)safe_calloc(1, sizeof(cupdlpx_result_t));

    // Compute reduced cost
    cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, state->pdhg_dual_solution, state->dual_product);

    compute_and_rescale_reduced_cost_kernel<<<state->num_blocks_primal, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->dual_slack,
        state->objective_vector,
        state->dual_product,
        state->variable_rescaling,
        state->objective_vector_rescaling,
        state->constraint_bound_rescaling,
        state->variable_lower_bound,
        state->variable_upper_bound,
        state->num_variables);

    rescale_solution_kernel<<<state->num_blocks_primal_dual, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->pdhg_primal_solution,
        state->pdhg_dual_solution,
        state->variable_rescaling,
        state->constraint_rescaling,
        state->objective_vector_rescaling,
        state->constraint_bound_rescaling,
        state->num_variables,
        state->num_constraints);

    results->primal_solution = (double *)safe_malloc(state->num_variables * sizeof(double));
    results->dual_solution = (double *)safe_malloc(state->num_constraints * sizeof(double));
    results->reduced_cost = (double *)safe_malloc(state->num_variables * sizeof(double));

    CUDA_CHECK(cudaMemcpy(results->primal_solution,
                          state->pdhg_primal_solution,
                          state->num_variables * sizeof(double),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(results->dual_solution,
                          state->pdhg_dual_solution,
                          state->num_constraints * sizeof(double),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        results->reduced_cost, state->dual_slack, state->num_variables * sizeof(double), cudaMemcpyDeviceToHost));

    results->num_variables = original_problem->num_variables;
    results->num_constraints = original_problem->num_constraints;
    results->num_nonzeros = original_problem->constraint_matrix_num_nonzeros;
    results->total_count = state->total_count;
    results->rescaling_time_sec = state->rescaling_time_sec;
    results->cumulative_time_sec = state->cumulative_time_sec;
    results->relative_primal_residual = state->relative_primal_residual;
    results->relative_dual_residual = state->relative_dual_residual;
    results->primal_objective_value = state->primal_objective_value;
    results->dual_objective_value = state->dual_objective_value;
    results->objective_gap = state->objective_gap;
    results->relative_objective_gap = state->relative_objective_gap;
    results->max_primal_ray_infeasibility = state->max_primal_ray_infeasibility;
    results->max_dual_ray_infeasibility = state->max_dual_ray_infeasibility;
    results->primal_ray_linear_objective = state->primal_ray_linear_objective;
    results->dual_ray_objective = state->dual_ray_objective;
    results->termination_reason = state->termination_reason;
    results->feasibility_polishing_time = state->feasibility_polishing_time;
    results->feasibility_iteration = state->feasibility_iteration;
    // if (presolve_stats != NULL) {
    //     results->presolve_stats = *presolve_stats;
    // } else {
    //     memset(&(results->presolve_stats), 0, sizeof(PresolveStats));
    // }

    return results;
}
