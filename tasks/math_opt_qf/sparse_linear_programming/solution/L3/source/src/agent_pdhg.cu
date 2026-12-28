#include "agent_pdhg.h"
#include <random>
#include <vector>
#include "utils.h"
#include <cstdlib>

double agent_spectral_norm(pdhg_solver_state_t *state, int limit, double tolerance)
{
    const int rows = state->num_constraints;
    const int columns = state->num_variables;
    const size_t row_stride = ((size_t)rows + 31) / 32 * 32;
    const size_t column_stride = ((size_t)columns + 31) / 32 * 32;
    double *storage;
    CUDA_CHECK(cudaMalloc(&storage, (2 * row_stride + column_stride) * sizeof(double)));
    double *eigenvector = storage;
    double *input = eigenvector + row_stride;
    double *transpose = input + row_stride;
    // Reproducible starting vector for power iteration.
    std::mt19937 generator(1);
    std::normal_distribution<double> distribution(0.0, 1.0);
    std::vector<double> initial(rows);
    for (double &value : initial)
        value = distribution(generator);
    CUDA_CHECK(cudaMemcpyAsync(eigenvector, initial.data(), rows * sizeof(double),
        cudaMemcpyHostToDevice, state->stream));
    double eigenvalue = 1.0;
    const double one = 1.0;
    for (int iteration = 0; iteration < limit; ++iteration)
    {
        CUDA_CHECK(cudaMemcpyAsync(input, eigenvector, rows * sizeof(double),
            cudaMemcpyDeviceToDevice, state->stream));
        double norm;
        CUBLAS_CHECK(cublasDnrm2(state->blas_handle, rows, input, 1, &norm));
        if (!(norm > 0.0))
            break;
        const double reciprocal = 1.0 / norm;
        CUBLAS_CHECK(cublasDscal(state->blas_handle, rows, &reciprocal, input, 1));
        cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, input, transpose);
        cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, transpose, eigenvector);
        CUBLAS_CHECK(cublasDdot(state->blas_handle, rows, input, 1, eigenvector, 1, &eigenvalue));
        const double negative = -eigenvalue;
        CUBLAS_CHECK(cublasDscal(state->blas_handle, rows, &negative, input, 1));
        CUBLAS_CHECK(cublasDaxpy(state->blas_handle, rows, &one, eigenvector, 1, input, 1));
        CUBLAS_CHECK(cublasDnrm2(state->blas_handle, rows, input, 1, &norm));
        if (norm < tolerance)
            break;
    }
    CUDA_CHECK(cudaFree(storage));
    return std::sqrt(eigenvalue);
}

__global__ void check_column_lengths(int columns, const int *pointers, int *flag)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column < columns && pointers[column + 1] - pointers[column] > 2)
        atomicExch(flag, 1);
}

void agent_pdhg_initialize(pdhg_solver_state_t *state)
{
    const int nonzeros = state->constraint_matrix->num_nonzeros;
    if (state->metric || nonzeros < 1000000 || nonzeros > 2LL * state->num_variables ||
        state->num_constraints <= 4096 || state->num_variables <= 4096)
        return;
    int *device_flag;
    CUDA_CHECK(cudaMalloc(&device_flag, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(device_flag, 0, sizeof(int), state->stream));
    check_column_lengths<<<(state->num_variables + 255) / 256, 256, 0, state->stream>>>(
        state->num_variables, state->constraint_matrix_t->row_ptr, device_flag);
    int flag = 0;
    CUDA_CHECK(cudaMemcpyAsync(&flag, device_flag, sizeof(int), cudaMemcpyDeviceToHost, state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    CUDA_CHECK(cudaFree(device_flag));
    state->fuse_sparse_columns = flag == 0;
}

template <int Width, bool Major, bool Primal>
__global__ void agent_projected_spmv(
    int rows, const int *__restrict__ row_ptr, const int *__restrict__ col_ind,
    const double *__restrict__ matrix, const double *__restrict__ input,
    double *__restrict__ current, double *__restrict__ projected, double *__restrict__ reflected,
    const double *__restrict__ anchor, const double *__restrict__ objective,
    const double *__restrict__ lower, const double *__restrict__ upper,
    double *__restrict__ reduced, const double *__restrict__ step_pointer,
    const int *__restrict__ count_pointer, int offset, double reflection)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = thread / Width;
    const int lane = threadIdx.x % Width;
    const unsigned mask = __ballot_sync(0xffffffff, row < rows);
    if (row >= rows)
        return;
    double product = 0.0;
    for (int entry = row_ptr[row] + lane; entry < row_ptr[row + 1]; entry += Width)
        product += matrix[entry] * input[col_ind[entry]];
    for (int distance = Width / 2; distance; distance >>= 1)
        product += __shfl_down_sync(mask, product, distance, Width);
    if (lane == 0)
    {
        const double step = *step_pointer;
        const int count = *count_pointer + offset;
        const double weight = (double)count / (count + 1.0);
        const double previous = current[row];
        double next;
        if (Primal)
        {
            const double temporary = previous - step * (objective[row] - product);
            next = fmax(lower[row], fmin(temporary, upper[row]));
            if (Major)
                reduced[row] = (next - temporary) / step;
        }
        else
        {
            const double temporary = previous / step - product;
            next = (temporary - fmax(-upper[row], fmin(temporary, -lower[row]))) * step;
        }
        const double extrapolated = 2.0 * next - previous;
        if (Primal || Major)
            reflected[row] = extrapolated;
        if (Major)
            projected[row] = next;
        current[row] = weight * (reflection * extrapolated + (1.0 - reflection) * previous) +
            (1.0 - weight) * anchor[row];
    }
}

template <int Width, bool Major, bool Primal>
static void launch_step(pdhg_solver_state_t *state, int offset, double reflection)
{
    const cu_sparse_matrix_csr_t *matrix = Primal ? state->constraint_matrix_t : state->constraint_matrix;
    const int blocks = (int)(((long long)matrix->num_rows * Width + 255) / 256);
    agent_projected_spmv<Width, Major, Primal><<<blocks, 256, 0, state->stream>>>(
        matrix->num_rows, matrix->row_ptr, matrix->col_ind, matrix->val,
        Primal ? state->current_dual_solution : state->reflected_primal_solution,
        Primal ? state->current_primal_solution : state->current_dual_solution,
        Primal ? state->pdhg_primal_solution : state->pdhg_dual_solution,
        Primal ? state->reflected_primal_solution : state->reflected_dual_solution,
        Primal ? state->initial_primal_solution : state->initial_dual_solution,
        state->objective_vector,
        Primal ? state->variable_lower_bound : state->constraint_lower_bound,
        Primal ? state->variable_upper_bound : state->constraint_upper_bound,
        state->dual_slack,
        Primal ? state->d_primal_step_size : state->d_dual_step_size,
        state->d_inner_count, offset, reflection);
}

template <bool Major, bool Primal>
static void dispatch_step(pdhg_solver_state_t *state, int offset, double reflection)
{
    const cu_sparse_matrix_csr_t *matrix = Primal ? state->constraint_matrix_t : state->constraint_matrix;
    const double average = (double)matrix->num_nonzeros / matrix->num_rows;
    const int width = average <= 4.0 ? 2 : average <= 12.0 ? 8 : average <= 80.0 ? 16 : 32;
    switch (width)
    {
        case 2: launch_step<2, Major, Primal>(state, offset, reflection); break;
        case 8: launch_step<8, Major, Primal>(state, offset, reflection); break;
        case 16: launch_step<16, Major, Primal>(state, offset, reflection); break;
        default: launch_step<32, Major, Primal>(state, offset, reflection); break;
    }
}

bool agent_primal_step(pdhg_solver_state_t *state, int offset, double reflection, bool major)
{
    const bool enabled = (state->constraint_matrix->num_nonzeros < 1000000 || state->fuse_sparse_columns) &&
        state->num_constraints > 4096 && state->num_variables > 4096;
    if (!enabled)
        return false;
    if (major)
        dispatch_step<true, true>(state, offset, reflection);
    else
        dispatch_step<false, true>(state, offset, reflection);
    return true;
}

bool agent_dual_step(pdhg_solver_state_t *state, int offset, double reflection, bool major)
{
    const bool enabled = state->constraint_matrix->num_nonzeros < 1000000 &&
        state->num_constraints > 4096 && state->num_variables > 4096;
    if (!enabled)
        return false;
    if (major)
        dispatch_step<true, false>(state, offset, reflection);
    else
        dispatch_step<false, false>(state, offset, reflection);
    return true;
}
