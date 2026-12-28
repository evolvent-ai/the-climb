#include "agent_newton.h"
#include "utils.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
struct NewtonContext {
    double *storage;
    double *base_primal, *base_dual, *base_reduced;
    double *best_primal, *best_dual, *best_reduced;
    double *old_primal, *old_dual;
    double *primal_residual, *dual_residual;
    double *column_mask, *row_mask;
    double *primal_direction, *dual_direction;
    double *primal_rhs, *dual_rhs;
    double *rhs, *diagonal, *solution, *residual, *direction, *product, *preconditioned;
    double *scalars;
    cudaGraphExec_t graph[2] = {nullptr, nullptr};
};

NewtonContext *create_context(pdhg_solver_state_t *state)
{
    NewtonContext *context = new NewtonContext;
    const size_t columns = ((size_t)state->num_variables + 31) / 32 * 32;
    const size_t rows = ((size_t)state->num_constraints + 31) / 32 * 32;
    const size_t maximum = std::max(columns, rows);
    CUDA_CHECK(cudaMalloc(&context->storage, (9 * columns + 7 * rows + 7 * maximum + 8) * sizeof(double)));
    double *cursor = context->storage;
#define SLICE(name, count) context->name = cursor; cursor += count
    SLICE(base_primal, columns);
    SLICE(base_dual, rows);
    SLICE(base_reduced, columns);
    SLICE(best_primal, columns);
    SLICE(best_dual, rows);
    SLICE(best_reduced, columns);
    SLICE(old_primal, columns);
    SLICE(old_dual, rows);
    SLICE(primal_residual, columns);
    SLICE(dual_residual, rows);
    SLICE(column_mask, columns);
    SLICE(row_mask, rows);
    SLICE(primal_direction, columns);
    SLICE(dual_direction, rows);
    SLICE(primal_rhs, columns);
    SLICE(dual_rhs, rows);
    SLICE(rhs, maximum);
    SLICE(diagonal, maximum);
    SLICE(solution, maximum);
    SLICE(residual, maximum);
    SLICE(direction, maximum);
    SLICE(product, maximum);
    SLICE(preconditioned, maximum);
    SLICE(scalars, 8);
#undef SLICE
    return context;
}

double certificate_error(const pdhg_solver_state_t *state)
{
    if (!std::isfinite(state->relative_primal_residual) ||
        !std::isfinite(state->relative_stationarity) || !std::isfinite(state->relative_objective_gap))
        return INFINITY;
    return std::max(state->relative_primal_residual,
        std::max(state->relative_stationarity, state->relative_objective_gap));
}

__global__ void primal_equation(int columns, const double *primal, const double *objective,
    const double *transpose, const double *lower, const double *upper, double step,
    double gamma, bool classify, double *residual, double *mask, double *direction)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns)
        return;
    const double argument = primal[column] - step * (objective[column] - transpose[column]);
    residual[column] = primal[column] - fmax(lower[column], fmin(upper[column], argument));
    if (classify)
    {
        const bool free_column = argument > lower[column] && argument < upper[column];
        mask[column] = free_column ? 1.0 : 0.0;
        direction[column] = free_column ? 0.0 : -residual[column] / (1.0 + gamma);
    }
}

__global__ void dual_equation(int rows, const double *dual, const double *activity,
    const double *lower, const double *upper, double step, double gamma, bool classify,
    double *residual, double *mask, double *direction)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const double argument = activity[row] - dual[row] / step;
    residual[row] = step * (activity[row] - fmax(lower[row], fmin(upper[row], argument)));
    if (classify)
    {
        const bool active_row = argument <= lower[row] || argument >= upper[row];
        mask[row] = active_row ? 1.0 : 0.0;
        direction[row] = active_row ? 0.0 : -residual[row] / (1.0 + gamma);
    }
}

double evaluate(pdhg_solver_state_t *state, NewtonContext *context, double gamma, bool classify)
{
    const int columns = state->num_variables;
    const int rows = state->num_constraints;
    const double primal_step = state->step_size / state->primal_weight;
    const double dual_step = state->step_size * state->primal_weight;
    cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, state->pdhg_dual_solution, state->dual_product);
    cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, state->pdhg_primal_solution, state->primal_product);
    primal_equation<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
        state->pdhg_primal_solution, state->objective_vector, state->dual_product,
        state->variable_lower_bound, state->variable_upper_bound, primal_step, gamma, classify,
        context->primal_residual, context->column_mask, context->primal_direction);
    dual_equation<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
        state->pdhg_dual_solution, state->primal_product, state->constraint_lower_bound,
        state->constraint_upper_bound, dual_step, gamma, classify,
        context->dual_residual, context->row_mask, context->dual_direction);
    double primal_norm, dual_norm;
    CUBLAS_CHECK(cublasDnrm2(state->blas_handle, columns, context->primal_residual, 1, &primal_norm));
    CUBLAS_CHECK(cublasDnrm2(state->blas_handle, rows, context->dual_residual, 1, &dual_norm));
    return primal_norm * primal_norm / primal_step + dual_norm * dual_norm / dual_step;
}

__global__ void build_reduced_rhs(int size, const double *residual, const double *product,
    const double *mask, double scale, double *rhs)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        rhs[index] = mask[index] * (-residual[index] + scale * product[index]);
}

__global__ void normal_rhs(int size, const double *rhs, const double *product,
    const double *mask, double gamma, double scale, double *output)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        output[index] = mask[index] * (gamma * rhs[index] + scale * product[index]);
}

__global__ void diagonal_kernel(int rows, const int *pointers, const int *indices, const double *values,
    const double *input_mask, const double *output_mask, double step, double gamma, double *diagonal)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int lane = threadIdx.x % 16;
    const unsigned active = __ballot_sync(0xffffffff, row < rows);
    if (row >= rows)
        return;
    double sum = 0.0;
    for (int entry = pointers[row] + lane; entry < pointers[row + 1]; entry += 16)
        sum += values[entry] * values[entry] * input_mask[indices[entry]];
    for (int distance = 8; distance; distance >>= 1)
        sum += __shfl_down_sync(active, sum, distance, 16);
    if (lane == 0)
        diagonal[row] = output_mask[row] == 0.0 ? 1.0 : fmax(step * step * sum + gamma * gamma, 1e-30);
}

__global__ void mask_vector(int size, double *vector, const double *mask)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        vector[index] *= mask[index];
}

__global__ void normal_finish(int size, double *product, const double *direction,
    const double *mask, const double *scalars)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        product[index] = scalars[3] * product[index] * mask[index] + scalars[4] * direction[index];
}

__global__ void cg_initialize(int size, const double *rhs, const double *diagonal,
    double *solution, double *residual, double *direction, double *preconditioned)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
    {
        solution[index] = 0.0;
        residual[index] = rhs[index];
        preconditioned[index] = rhs[index] / diagonal[index];
        direction[index] = preconditioned[index];
    }
}

__global__ void cg_update(int size, double *solution, double *residual, double *preconditioned,
    const double *direction, const double *product, const double *diagonal,
    const double *scalars, int previous)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size)
        return;
    const double alpha = scalars[2] > 1e-290 ? scalars[previous] / scalars[2] : 0.0;
    solution[index] += alpha * direction[index];
    residual[index] -= alpha * product[index];
    preconditioned[index] = residual[index] / diagonal[index];
}

__global__ void cg_direction(int size, double *direction, const double *preconditioned,
    const double *scalars, int previous)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
    {
        const double beta = scalars[previous] > 1e-290 ? scalars[1 - previous] / scalars[previous] : 0.0;
        direction[index] = preconditioned[index] + beta * direction[index];
    }
}

void cg_step(pdhg_solver_state_t *state, NewtonContext *context, bool primal, int previous)
{
    const int size = primal ? state->num_variables : state->num_constraints;
    if (primal)
    {
        cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, context->direction, state->primal_product);
        mask_vector<<<(state->num_constraints + 255) / 256, 256, 0, state->stream>>>(
            state->num_constraints, state->primal_product, context->row_mask);
        cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, state->primal_product, context->product);
    }
    else
    {
        cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, context->direction, state->dual_product);
        mask_vector<<<(state->num_variables + 255) / 256, 256, 0, state->stream>>>(
            state->num_variables, state->dual_product, context->column_mask);
        cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, state->dual_product, context->product);
    }
    normal_finish<<<(size + 255) / 256, 256, 0, state->stream>>>(size, context->product,
        context->direction, primal ? context->column_mask : context->row_mask, context->scalars);
    CUBLAS_CHECK(cublasDdot(state->blas_handle, size, context->direction, 1,
        context->product, 1, context->scalars + 2));
    cg_update<<<(size + 255) / 256, 256, 0, state->stream>>>(size, context->solution,
        context->residual, context->preconditioned, context->direction, context->product,
        context->diagonal, context->scalars, previous);
    CUBLAS_CHECK(cublasDdot(state->blas_handle, size, context->residual, 1,
        context->preconditioned, 1, context->scalars + 1 - previous));
    cg_direction<<<(size + 255) / 256, 256, 0, state->stream>>>(size,
        context->direction, context->preconditioned, context->scalars, previous);
}

int solve_normal(pdhg_solver_state_t *state, NewtonContext *context, bool primal, double gamma)
{
    const int size = primal ? state->num_variables : state->num_constraints;
    const double coefficients[2] = {state->step_size * state->step_size, gamma * gamma};
    CUDA_CHECK(cudaMemcpyAsync(context->scalars + 3, coefficients, sizeof(coefficients),
        cudaMemcpyHostToDevice, state->stream));
    const cu_sparse_matrix_csr_t *matrix = primal ? state->constraint_matrix_t : state->constraint_matrix;
    diagonal_kernel<<<(size * 16 + 255) / 256, 256, 0, state->stream>>>(size,
        matrix->row_ptr, matrix->col_ind, matrix->val,
        primal ? context->row_mask : context->column_mask,
        primal ? context->column_mask : context->row_mask, state->step_size, gamma, context->diagonal);
    cg_initialize<<<(size + 255) / 256, 256, 0, state->stream>>>(size, context->rhs,
        context->diagonal, context->solution, context->residual, context->direction, context->preconditioned);
    CUBLAS_CHECK(cublasSetPointerMode(state->blas_handle, CUBLAS_POINTER_MODE_DEVICE));
    CUBLAS_CHECK(cublasDdot(state->blas_handle, size, context->residual, 1,
        context->preconditioned, 1, context->scalars));
    double initial;
    CUDA_CHECK(cudaMemcpyAsync(&initial, context->scalars, sizeof(double), cudaMemcpyDeviceToHost, state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    int iterations = 0;
    if (initial > 1e-290)
    {
        cudaGraphExec_t &executable = context->graph[primal ? 1 : 0];
        if (!executable)
        {
            cg_step(state, context, primal, 0);
            cg_step(state, context, primal, 1);
            iterations = 2;
            CUDA_CHECK(cudaStreamBeginCapture(state->stream, cudaStreamCaptureModeGlobal));
            for (int iteration = 0; iteration < 16; ++iteration)
                cg_step(state, context, primal, iteration % 2);
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamEndCapture(state->stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        const int limit = 256;
        const double tolerance = state->positive_bounded_matrix ? 1e-5 : 1e-3;
        while (iterations < limit)
        {
            CUDA_CHECK(cudaGraphLaunch(executable, state->stream));
            iterations += 16;
            double residual;
            CUDA_CHECK(cudaMemcpyAsync(&residual, context->scalars, sizeof(double), cudaMemcpyDeviceToHost, state->stream));
            CUDA_CHECK(cudaStreamSynchronize(state->stream));
            if (!std::isfinite(residual) || residual <= initial * tolerance * tolerance)
                break;
        }
    }
    CUBLAS_CHECK(cublasSetPointerMode(state->blas_handle, CUBLAS_POINTER_MODE_HOST));
    return iterations;
}

__global__ void recover_direction(int size, const double *rhs, const double *product,
    const double *mask, double gamma, double scale, double *direction)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size && mask[index] != 0.0)
        direction[index] = (rhs[index] + scale * product[index]) / gamma;
}

__global__ void insert_direction(int size, const double *solution, const double *mask, double *direction)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size && mask[index] != 0.0)
        direction[index] = solution[index];
}

__global__ void trial_point(int size, const double *old, const double *direction,
    const double *lower, const double *upper, double step, bool primal, double *value)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size)
        return;
    double trial = old[index] + step * direction[index];
    if (primal)
        trial = fmax(lower[index], fmin(upper[index], trial));
    else
    {
        if (!isfinite(lower[index])) trial = fmin(trial, 0.0);
        if (!isfinite(upper[index])) trial = fmax(trial, 0.0);
    }
    value[index] = trial;
}
}

void agent_newton_free(void *pointer)
{
    NewtonContext *context = (NewtonContext *)pointer;
    if (!context)
        return;
    for (cudaGraphExec_t graph : context->graph)
        if (graph)
            CUDA_CHECK(cudaGraphExecDestroy(graph));
    CUDA_CHECK(cudaFree(context->storage));
    delete context;
}

bool agent_newton_polish(pdhg_solver_state_t *state, const pdhg_parameters_t *params)
{
    const auto started = std::chrono::steady_clock::now();
    if (!state->newton)
        state->newton = create_context(state);
    NewtonContext *context = (NewtonContext *)state->newton;
    const pdhg_solver_state_t base_state = *state;
    pdhg_solver_state_t best_state = base_state;
    const double base_error = certificate_error(state);
    double best_error = base_error;
    bool improved = false;
    const int columns = state->num_variables;
    const int rows = state->num_constraints;
    const double primal_step = state->step_size / state->primal_weight;
    const double dual_step = state->step_size * state->primal_weight;
    const double target = std::min(params->termination_criteria.eps_optimal_relative,
        params->termination_criteria.eps_feasible_relative);
    CUDA_CHECK(cudaMemcpyAsync(context->base_primal, state->pdhg_primal_solution,
        columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
    CUDA_CHECK(cudaMemcpyAsync(context->base_dual, state->pdhg_dual_solution,
        rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
    CUDA_CHECK(cudaMemcpyAsync(context->base_reduced, state->dual_slack,
        columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
    double gamma = 1e-4;
    const int rounds = 24;
    double reference_merit = INFINITY;
    const double time_limit = 1.5;
    bool success = false;
    for (int round = 0; round < rounds; ++round)
    {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() > time_limit)
            break;
        const double merit = evaluate(state, context, gamma, true);
        if (round == 0)
            reference_merit = merit;
        CUDA_CHECK(cudaMemcpyAsync(context->old_primal, state->pdhg_primal_solution,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(context->old_dual, state->pdhg_dual_solution,
            rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, context->dual_direction, state->dual_product);
        build_reduced_rhs<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
            context->primal_residual, state->dual_product, context->column_mask,
            primal_step, context->primal_rhs);
        cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, context->primal_direction, state->primal_product);
        build_reduced_rhs<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
            context->dual_residual, state->primal_product, context->row_mask,
            -dual_step, context->dual_rhs);
        double free_columns, active_rows;
        CUBLAS_CHECK(cublasDasum(state->blas_handle, columns, context->column_mask, 1, &free_columns));
        CUBLAS_CHECK(cublasDasum(state->blas_handle, rows, context->row_mask, 1, &active_rows));
        const bool primal_normal = free_columns <= active_rows;
        int iterations;
        if (primal_normal)
        {
            cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, context->dual_rhs, state->dual_product);
            normal_rhs<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
                context->primal_rhs, state->dual_product, context->column_mask,
                gamma, primal_step, context->rhs);
            iterations = solve_normal(state, context, true, gamma);
            insert_direction<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
                context->solution, context->column_mask, context->primal_direction);
            cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, context->solution, state->primal_product);
            recover_direction<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
                context->dual_rhs, state->primal_product, context->row_mask,
                gamma, -dual_step, context->dual_direction);
        }
        else
        {
            cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, context->primal_rhs, state->primal_product);
            normal_rhs<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
                context->dual_rhs, state->primal_product, context->row_mask,
                gamma, -dual_step, context->rhs);
            iterations = solve_normal(state, context, false, gamma);
            insert_direction<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
                context->solution, context->row_mask, context->dual_direction);
            cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, context->solution, state->dual_product);
            recover_direction<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
                context->primal_rhs, state->dual_product, context->column_mask,
                gamma, primal_step, context->primal_direction);
        }
        double trial_merit = INFINITY;
        double fraction = 1.0;
        bool accepted = false;
        for (; fraction >= 1.0 / 64.0; fraction *= 0.5)
        {
            trial_point<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
                context->old_primal, context->primal_direction, state->variable_lower_bound,
                state->variable_upper_bound, fraction, true, state->pdhg_primal_solution);
            trial_point<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
                context->old_dual, context->dual_direction, state->constraint_lower_bound,
                state->constraint_upper_bound, fraction, false, state->pdhg_dual_solution);
            trial_merit = evaluate(state, context, gamma, false);
            if (std::isfinite(trial_merit) &&
                (trial_merit <= 1000.0 * reference_merit || trial_merit < merit * (1.0 - 1e-3 * fraction)))
            {
                accepted = true;
                break;
            }
        }
        if (!accepted)
        {
            CUDA_CHECK(cudaMemcpyAsync(state->pdhg_primal_solution, context->old_primal,
                columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
            CUDA_CHECK(cudaMemcpyAsync(state->pdhg_dual_solution, context->old_dual,
                rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(context->old_primal, state->pdhg_primal_solution,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(context->old_dual, state->pdhg_dual_solution,
            rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        trial_point<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
            context->old_primal, context->primal_direction, state->variable_lower_bound,
            state->variable_upper_bound, 0.0, true, state->pdhg_primal_solution);
        trial_point<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
            context->old_dual, context->dual_direction, state->constraint_lower_bound,
            state->constraint_upper_bound, 0.0, false, state->pdhg_dual_solution);
        compute_residual(state, params->optimality_norm);
        const double error = certificate_error(state);
        if (params->verbose)
            fprintf(stderr, "Newton %d cg=%d free=%.0f active=%.0f gamma=%.3g fraction=%.3g merit %.3g -> %.3g error=%.3g accepted=%d\n",
                round, iterations, free_columns, active_rows, gamma, fraction, merit, trial_merit, error, (int)accepted);
        if (std::isfinite(error) && error <= target)
        {
            success = true;
            break;
        }
        if (accepted && error < std::min(best_error, 0.25 * base_error) &&
            trial_merit < 0.01 * reference_merit)
        {
            best_error = error;
            best_state = *state;
            improved = true;
            CUDA_CHECK(cudaMemcpyAsync(context->best_primal, state->pdhg_primal_solution,
                columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
            CUDA_CHECK(cudaMemcpyAsync(context->best_dual, state->pdhg_dual_solution,
                rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
            CUDA_CHECK(cudaMemcpyAsync(context->best_reduced, state->dual_slack,
                columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(state->pdhg_primal_solution, context->old_primal,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(state->pdhg_dual_solution, context->old_dual,
            rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        gamma *= accepted && trial_merit < 0.1 * merit && trial_merit < reference_merit ?
            0.2 : (accepted ? 1.0 : 10.0);
        gamma = std::max(1e-9, std::min(1.0, gamma));
    }
    if (!success && improved)
    {
        CUDA_CHECK(cudaMemcpyAsync(state->pdhg_primal_solution, context->best_primal,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(state->pdhg_dual_solution, context->best_dual,
            rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(state->dual_slack, context->best_reduced,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        *state = best_state;
        success = true;
        if (params->verbose)
            fprintf(stderr, "Newton warm restart error %.3g -> %.3g\n", base_error, best_error);
    }
    if (success)
    {
        CUDA_CHECK(cudaMemcpyAsync(state->current_primal_solution, state->pdhg_primal_solution,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(state->initial_primal_solution, state->pdhg_primal_solution,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(state->current_dual_solution, state->pdhg_dual_solution,
            rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(state->initial_dual_solution, state->pdhg_dual_solution,
            rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        state->inner_count = 0;
        state->last_trial_fixed_point_error = INFINITY;
    }
    else
    {
        CUDA_CHECK(cudaMemcpyAsync(state->pdhg_primal_solution, context->base_primal,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(state->pdhg_dual_solution, context->base_dual,
            rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(state->dual_slack, context->base_reduced,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        *state = base_state;
    }
    return success;
}

