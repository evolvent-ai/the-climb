#include "agent_polish.h"
#include "utils.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

struct ActivePolish {
    double *storage;
    double *old_primal;
    double *old_dual;
    double *old_reduced;
    double *trial_primal;
    double *trial_dual;
    double *column_mask;
    double *row_mask;
    double *row_target;
    double *column_diagonal;
    double *row_diagonal;
    double *rhs;
    double *solution;
    double *residual;
    double *direction;
    double *product;
    double *preconditioned;
    double *scalars;
    double regularization;
    cudaGraphExec_t primal_graph = nullptr;
    cudaGraphExec_t dual_graph = nullptr;
};

static ActivePolish *create_context(pdhg_solver_state_t *state)
{
    ActivePolish *context = new ActivePolish;
    const size_t columns = ((size_t)state->num_variables + 31) / 32 * 32;
    const size_t rows = ((size_t)state->num_constraints + 31) / 32 * 32;
    const size_t maximum = std::max(columns, rows);
    CUDA_CHECK(cudaMalloc(&context->storage, (5 * columns + 5 * rows + 6 * maximum + 8) * sizeof(double)));
    double *cursor = context->storage;
#define SLICE(name, count) context->name = cursor; cursor += count
    SLICE(old_primal, columns);
    SLICE(old_dual, rows);
    SLICE(old_reduced, columns);
    SLICE(trial_primal, columns);
    SLICE(trial_dual, rows);
    SLICE(column_mask, columns);
    SLICE(row_mask, rows);
    SLICE(row_target, rows);
    SLICE(column_diagonal, columns);
    SLICE(row_diagonal, rows);
    SLICE(rhs, maximum);
    SLICE(solution, maximum);
    SLICE(residual, maximum);
    SLICE(direction, maximum);
    SLICE(product, maximum);
    SLICE(preconditioned, maximum);
    SLICE(scalars, 8);
#undef SLICE
    context->regularization = 1e-12;
    return context;
}

void agent_active_polish_free(void *pointer)
{
    ActivePolish *context = (ActivePolish *)pointer;
    if (!context)
        return;
    if (context->primal_graph)
        CUDA_CHECK(cudaGraphExecDestroy(context->primal_graph));
    if (context->dual_graph)
        CUDA_CHECK(cudaGraphExecDestroy(context->dual_graph));
    CUDA_CHECK(cudaFree(context->storage));
    delete context;
}

__global__ void classify_columns(int columns, const double *primal, const double *objective,
    const double *transpose_product, const double *lower, const double *upper,
    double step, double *mask, double *trial)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns)
        return;
    const double projected_argument = primal[column] - step * (objective[column] - transpose_product[column]);
    const bool free = projected_argument > lower[column] && projected_argument < upper[column];
    mask[column] = free ? 1.0 : 0.0;
    trial[column] = free ? primal[column] : fmax(lower[column], fmin(upper[column], projected_argument));
}

__global__ void classify_rows(int rows, const double *dual, const double *activity,
    const double *lower, const double *upper,
    double step, double *mask, double *target, double *trial)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const double shifted = dual[row] / step - activity[row];
    bool lower_active = shifted > -lower[row];
    bool upper_active = shifted < -upper[row];
    if (lower[row] == upper[row] || lower_active)
    {
        mask[row] = 1.0;
        target[row] = lower[row];
        trial[row] = lower[row] == upper[row] ? dual[row] : fmax(0.0, dual[row]);
    }
    else if (upper_active)
    {
        mask[row] = 1.0;
        target[row] = upper[row];
        trial[row] = fmin(0.0, dual[row]);
    }
    else
    {
        mask[row] = 0.0;
        target[row] = 0.0;
        trial[row] = 0.0;
    }
}

__global__ void masked_diagonal(int rows, const int *pointers, const int *indices, const double *values,
    const double *input_mask, const double *output_mask, double regularization, double *diagonal)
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
        diagonal[row] = output_mask[row] == 0.0 ? 1.0 : fmax(sum + regularization, 1e-16);
}

__global__ void mask_vector(int size, double *vector, const double *mask)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        vector[index] *= mask[index];
}

__global__ void masked_difference(int size, const double *target, double *value, const double *mask)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        value[index] = (target[index] - value[index]) * mask[index];
}

__global__ void normal_finish(int size, double *product, const double *direction,
    const double *mask, double regularization)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        product[index] = product[index] * mask[index] + regularization * direction[index];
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
    const double denominator = scalars[2];
    const double alpha = denominator > 1e-290 ? scalars[previous] / denominator : 0.0;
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

static void cg_step(pdhg_solver_state_t *state, ActivePolish *context, bool primal, int previous)
{
    const int size = primal ? state->num_variables : state->num_constraints;
    const int blocks = (size + 255) / 256;
    const double *diagonal = primal ? context->column_diagonal : context->row_diagonal;
    const double *mask = primal ? context->column_mask : context->row_mask;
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
    normal_finish<<<blocks, 256, 0, state->stream>>>(size, context->product,
        context->direction, mask, context->regularization);
    CUBLAS_CHECK(cublasDdot(state->blas_handle, size, context->direction, 1,
        context->product, 1, context->scalars + 2));
    cg_update<<<blocks, 256, 0, state->stream>>>(size, context->solution, context->residual,
        context->preconditioned, context->direction, context->product, diagonal, context->scalars, previous);
    CUBLAS_CHECK(cublasDdot(state->blas_handle, size, context->residual, 1,
        context->preconditioned, 1, context->scalars + 1 - previous));
    cg_direction<<<blocks, 256, 0, state->stream>>>(size, context->direction,
        context->preconditioned, context->scalars, previous);
}

static int solve_normal(pdhg_solver_state_t *state, ActivePolish *context, bool primal)
{
    const int size = primal ? state->num_variables : state->num_constraints;
    const double *diagonal = primal ? context->column_diagonal : context->row_diagonal;
    cg_initialize<<<(size + 255) / 256, 256, 0, state->stream>>>(size, context->rhs, diagonal,
        context->solution, context->residual, context->direction, context->preconditioned);
    CUBLAS_CHECK(cublasSetPointerMode(state->blas_handle, CUBLAS_POINTER_MODE_DEVICE));
    CUBLAS_CHECK(cublasDdot(state->blas_handle, size, context->residual, 1,
        context->preconditioned, 1, context->scalars));
    double initial;
    CUDA_CHECK(cudaMemcpyAsync(&initial, context->scalars, sizeof(double), cudaMemcpyDeviceToHost, state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    if (!(initial > 1e-290))
    {
        CUBLAS_CHECK(cublasSetPointerMode(state->blas_handle, CUBLAS_POINTER_MODE_HOST));
        return 0;
    }
    cg_step(state, context, primal, 0);
    cg_step(state, context, primal, 1);
    cudaGraphExec_t &executable = primal ? context->primal_graph : context->dual_graph;
    if (!executable)
    {
        CUDA_CHECK(cudaStreamBeginCapture(state->stream, cudaStreamCaptureModeGlobal));
        for (int iteration = 0; iteration < 32; ++iteration)
            cg_step(state, context, primal, iteration % 2);
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamEndCapture(state->stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    int iterations = 2;
    const int limit = 258;
    const double tolerance = 1e-10;
    while (iterations < limit)
    {
        CUDA_CHECK(cudaGraphLaunch(executable, state->stream));
        iterations += 32;
        double residual;
        CUDA_CHECK(cudaMemcpyAsync(&residual, context->scalars, sizeof(double), cudaMemcpyDeviceToHost, state->stream));
        CUDA_CHECK(cudaStreamSynchronize(state->stream));
        if (!std::isfinite(residual) || residual <= initial * tolerance * tolerance)
            break;
    }
    CUBLAS_CHECK(cublasSetPointerMode(state->blas_handle, CUBLAS_POINTER_MODE_HOST));
    return iterations;
}

__global__ void finish_trial(int size, double *trial, const double *correction,
    const double *lower, const double *upper, bool primal)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size)
        return;
    double value = trial[index] + correction[index];
    if (primal)
        value = fmax(lower[index], fmin(upper[index], value));
    else
    {
        if (!isfinite(lower[index])) value = fmin(value, 0.0);
        if (!isfinite(upper[index])) value = fmax(value, 0.0);
    }
    trial[index] = value;
}

__global__ void interpolate_trial(int size, double *output, const double *old,
    const double *trial, double fraction)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        output[index] = old[index] + fraction * (trial[index] - old[index]);
}

static double certificate_error(const pdhg_solver_state_t *state)
{
    if (!std::isfinite(state->relative_primal_residual) || !std::isfinite(state->relative_stationarity) ||
        !std::isfinite(state->relative_objective_gap))
        return INFINITY;
    return std::max(state->relative_primal_residual,
        std::max(state->relative_stationarity, state->relative_objective_gap));
}

bool agent_active_polish(pdhg_solver_state_t *state, const pdhg_parameters_t *params)
{
    if (!state->active_polish)
        state->active_polish = create_context(state);
    ActivePolish *context = (ActivePolish *)state->active_polish;
    bool improved = false;
    const int columns = state->num_variables;
    const int rows = state->num_constraints;
    const double tolerance = std::min(params->termination_criteria.eps_optimal_relative,
        params->termination_criteria.eps_feasible_relative);
    // Keep a projected active-set correction only if it meets the requested precision.
    {
        const pdhg_solver_state_t saved = *state;
        const double old_error = certificate_error(state);
        CUDA_CHECK(cudaMemcpyAsync(context->old_primal, state->pdhg_primal_solution,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(context->old_dual, state->pdhg_dual_solution,
            rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        CUDA_CHECK(cudaMemcpyAsync(context->old_reduced, state->dual_slack,
            columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        classify_columns<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
            context->old_primal, state->objective_vector, state->dual_product,
            state->variable_lower_bound, state->variable_upper_bound,
            state->step_size / state->primal_weight,
            context->column_mask, context->trial_primal);
        classify_rows<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
            context->old_dual, state->primal_product, state->constraint_lower_bound,
            state->constraint_upper_bound,
            state->step_size * state->primal_weight,
            context->row_mask, context->row_target, context->trial_dual);
        const cu_sparse_matrix_csr_t *matrix = state->constraint_matrix_t;
        masked_diagonal<<<(columns * 16 + 255) / 256, 256, 0, state->stream>>>(columns,
            matrix->row_ptr, matrix->col_ind, matrix->val, context->row_mask,
            context->column_mask, context->regularization, context->column_diagonal);
        matrix = state->constraint_matrix;
        masked_diagonal<<<(rows * 16 + 255) / 256, 256, 0, state->stream>>>(rows,
            matrix->row_ptr, matrix->col_ind, matrix->val, context->column_mask,
            context->row_mask, context->regularization, context->row_diagonal);
        double free_columns = 0.0, active_rows = 0.0;
        CUBLAS_CHECK(cublasDasum(state->blas_handle, columns, context->column_mask, 1, &free_columns));
        CUBLAS_CHECK(cublasDasum(state->blas_handle, rows, context->row_mask, 1, &active_rows));
        const bool column_normal = free_columns <= active_rows;
        if (params->verbose)
            fprintf(stderr, "Active set: free=%.0f active=%.0f\n", free_columns, active_rows);
        cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, context->trial_primal, state->primal_product);
        masked_difference<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
            context->row_target, state->primal_product, context->row_mask);
        if (column_normal)
        {
            cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, state->primal_product, context->rhs);
            mask_vector<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns, context->rhs, context->column_mask);
        }
        else
            CUDA_CHECK(cudaMemcpyAsync(context->rhs, state->primal_product,
                rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        int cg_iterations = solve_normal(state, context, column_normal);
        double *primal_correction = context->solution;
        if (!column_normal)
        {
            cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, context->solution, context->product);
            mask_vector<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns, context->product, context->column_mask);
            primal_correction = context->product;
        }
        finish_trial<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
            context->trial_primal, primal_correction, state->variable_lower_bound, state->variable_upper_bound, true);
        cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, context->trial_dual, state->dual_product);
        masked_difference<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
            state->objective_vector, state->dual_product, context->column_mask);
        if (column_normal)
            CUDA_CHECK(cudaMemcpyAsync(context->rhs, state->dual_product,
                columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        else
        {
            cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, state->dual_product, context->rhs);
            mask_vector<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows, context->rhs, context->row_mask);
        }
        cg_iterations += solve_normal(state, context, column_normal);
        double *dual_correction = context->solution;
        if (column_normal)
        {
            cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, context->solution, context->product);
            mask_vector<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows, context->product, context->row_mask);
            dual_correction = context->product;
        }
        finish_trial<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
            context->trial_dual, dual_correction, state->constraint_lower_bound, state->constraint_upper_bound, false);
        for (double fraction = 1.0; fraction >= 0.25; fraction *= 0.5)
        {
            interpolate_trial<<<(columns + 255) / 256, 256, 0, state->stream>>>(columns,
                state->pdhg_primal_solution, context->old_primal, context->trial_primal, fraction);
            interpolate_trial<<<(rows + 255) / 256, 256, 0, state->stream>>>(rows,
                state->pdhg_dual_solution, context->old_dual, context->trial_dual, fraction);
            compute_residual(state, params->optimality_norm);
            const double error = certificate_error(state);
            if (params->verbose)
                fprintf(stderr, "Active polish cg=%d step=%.2g error %.3g -> %.3g\n",
                    cg_iterations, fraction, old_error, error);
            if (std::isfinite(error) && error < tolerance)
            {
                improved = true;
                break;
            }
        }
        if (!improved)
        {
            CUDA_CHECK(cudaMemcpyAsync(state->pdhg_primal_solution, context->old_primal,
                columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
            CUDA_CHECK(cudaMemcpyAsync(state->pdhg_dual_solution, context->old_dual,
                rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
            CUDA_CHECK(cudaMemcpyAsync(state->dual_slack, context->old_reduced,
                columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
            *state = saved;
            return false;
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(state->initial_primal_solution, state->pdhg_primal_solution,
        columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
    CUDA_CHECK(cudaMemcpyAsync(state->current_primal_solution, state->pdhg_primal_solution,
        columns * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
    CUDA_CHECK(cudaMemcpyAsync(state->initial_dual_solution, state->pdhg_dual_solution,
        rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
    CUDA_CHECK(cudaMemcpyAsync(state->current_dual_solution, state->pdhg_dual_solution,
        rows * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
    state->inner_count = 0;
    state->last_trial_fixed_point_error = INFINITY;
    return true;
}
