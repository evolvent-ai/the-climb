#include "agent_dense.h"
#include "agent_dense_cpu.h"

#include <cuda_runtime.h>
#include <cusolverDn.h>
#include "agent_cusolver.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

bool agent_dense_candidate(int columns, int rows, int nonzeros)
{
    // Limit the cost of a dense Schur complement for a wide sparse matrix.
    return rows > 0 && rows <= 8192 && columns > 4LL * rows &&
        (long long)columns + rows <= 1500000 && nonzeros <= 50000000;
}

struct AgentDense {
    AgentDenseCpu *cpu = nullptr;
    int rows = 0;
    int columns = 0;
    int workspace_size = 0;
    bool verbose = false;
    cusolverDnHandle_t handle = nullptr;
    int *row_pointers = nullptr;
    int *column_indices = nullptr;
    int *column_pointers = nullptr;
    int *row_indices = nullptr;
    int *info = nullptr;
    double *matrix = nullptr;
    double *transpose = nullptr;
    double *normal = nullptr;
    double *inverse = nullptr;
    double *scale = nullptr;
    double *rhs = nullptr;
    double *dual = nullptr;
    double *workspace = nullptr;
    decltype(&cusolverDnCreate) create = nullptr;
    decltype(&cusolverDnDestroy) destroy = nullptr;
    decltype(&cusolverDnDpotrf_bufferSize) buffer_size = nullptr;
    decltype(&cusolverDnDpotrf) potrf = nullptr;
    decltype(&cusolverDnDpotrs) potrs = nullptr;

    ~AgentDense()
    {
        agent_dense_cpu_destroy(cpu);
        if (handle && destroy) destroy(handle);
        if (row_pointers) cudaFree(row_pointers);
        if (column_indices) cudaFree(column_indices);
        if (column_pointers) cudaFree(column_pointers);
        if (row_indices) cudaFree(row_indices);
        if (info) cudaFree(info);
        if (matrix) cudaFree(matrix);
        if (transpose) cudaFree(transpose);
        if (normal) cudaFree(normal);
        if (inverse) cudaFree(inverse);
        if (scale) cudaFree(scale);
        if (rhs) cudaFree(rhs);
        if (dual) cudaFree(dual);
        if (workspace) cudaFree(workspace);
    }
};

__global__ void dense_initialize(int columns, int rows, const double *diagonal,
    double regularization, double *inverse, double *normal)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < columns)
        inverse[index] = 1.0 / (diagonal[index] + regularization);
    const size_t count = (size_t)rows * rows;
    for (size_t entry = index; entry < count; entry += (size_t)gridDim.x * blockDim.x)
        normal[entry] = entry % (rows + 1) == 0 ?
            diagonal[columns + entry / (rows + 1)] + regularization : 0.0;
}

__global__ void dense_outer_products(int columns, int rows, const int *pointers,
    const int *indices, const double *values, const double *inverse, double *normal)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = thread / 32;
    const int lane = threadIdx.x % 32;
    if (column >= columns)
        return;
    const int begin = pointers[column];
    const int count = pointers[column + 1] - begin;
    const double weight = inverse[column];
    for (int pair = lane; pair < count * count; pair += 32)
    {
        const int first = begin + pair / count;
        const int second = begin + pair % count;
        const int row = indices[first];
        const int other = indices[second];
        if (row >= other)
            atomicAdd(normal + row + (size_t)other * rows, values[first] * values[second] * weight);
    }
}

__global__ void dense_extract_scale(int rows, const double *normal, double *scale)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
        scale[row] = rsqrt(fmax(normal[(size_t)row * (rows + 1)], 1e-100));
}

__global__ void dense_scale_matrix(int rows, const double *scale, double *normal)
{
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < (size_t)rows * rows)
        normal[index] *= scale[index % rows] * scale[index / rows];
}

__global__ void dense_schur_rhs(int columns, int rows, const int *pointers,
    const int *indices, const double *matrix, const double *inverse, const double *scale,
    const double *rhs, double *dual)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = thread / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    double product = 0.0;
    for (int entry = pointers[row] + lane; entry < pointers[row + 1]; entry += 32)
    {
        const int column = indices[entry];
        product += matrix[entry] * inverse[column] * rhs[column];
    }
    for (int offset = 16; offset; offset /= 2)
        product += __shfl_down_sync(0xffffffff, product, offset);
    if (lane == 0)
        dual[row] = (product - rhs[columns + row]) * scale[row];
}

__global__ void dense_unscale_dual(int rows, const double *scale, double *dual)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
        dual[row] *= scale[row];
}

__global__ void dense_recover_primal(int columns, const int *pointers, const int *indices,
    const double *matrix, const double *inverse, const double *dual, double *rhs)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = thread / 32;
    const int lane = threadIdx.x % 32;
    if (column >= columns)
        return;
    double product = 0.0;
    for (int entry = pointers[column] + lane; entry < pointers[column + 1]; entry += 32)
        product += matrix[entry] * dual[indices[entry]];
    for (int offset = 16; offset; offset /= 2)
        product += __shfl_down_sync(0xffffffff, product, offset);
    if (lane == 0)
        rhs[column] = inverse[column] * (rhs[column] - product);
}

void agent_dense_destroy(AgentDense *factor)
{
    delete factor;
}

AgentDense *agent_dense_create(int columns, int rows, const int *row_pointers,
    const int *column_indices, const double *matrix, bool verbose)
{
    AgentDenseCpu *cpu = agent_dense_cpu_create(columns, rows, row_pointers, column_indices, matrix, verbose);
    if (cpu)
    {
        AgentDense *factor = new AgentDense;
        factor->cpu = cpu;
        factor->rows = rows;
        factor->columns = columns;
        factor->verbose = verbose;
        return factor;
    }
    void *library = agent_cusolver_library();
    if (!library)
        return nullptr;
    AgentDense *factor = new AgentDense;
    factor->rows = rows;
    factor->columns = columns;
    factor->verbose = verbose;
#define LOAD_DENSE(member, name) factor->member = (decltype(factor->member))dlsym(library, name)
    LOAD_DENSE(create, "cusolverDnCreate");
    LOAD_DENSE(destroy, "cusolverDnDestroy");
    LOAD_DENSE(buffer_size, "cusolverDnDpotrf_bufferSize");
    LOAD_DENSE(potrf, "cusolverDnDpotrf");
    LOAD_DENSE(potrs, "cusolverDnDpotrs");
#undef LOAD_DENSE
    auto fail = [&]() -> AgentDense * { delete factor; return nullptr; };
    if (!factor->create || !factor->destroy || !factor->buffer_size || !factor->potrf || !factor->potrs)
        return fail();
    if (factor->create(&factor->handle) != CUSOLVER_STATUS_SUCCESS)
        return fail();
    const int nonzeros = row_pointers[rows];
    std::vector<int> column_pointers(columns + 1, 0), row_indices(nonzeros);
    std::vector<double> transpose(nonzeros);
    for (int entry = 0; entry < nonzeros; ++entry)
        ++column_pointers[column_indices[entry] + 1];
    for (int column = 0; column < columns; ++column)
        column_pointers[column + 1] += column_pointers[column];
    std::vector<int> next = column_pointers;
    for (int row = 0; row < rows; ++row)
        for (int entry = row_pointers[row]; entry < row_pointers[row + 1]; ++entry)
        {
            const int position = next[column_indices[entry]]++;
            row_indices[position] = row;
            transpose[position] = matrix[entry];
        }
    if (cudaMalloc(&factor->row_pointers, (rows + 1) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&factor->column_indices, nonzeros * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&factor->column_pointers, (columns + 1) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&factor->row_indices, nonzeros * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&factor->matrix, nonzeros * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->transpose, nonzeros * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->normal, (size_t)rows * rows * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->inverse, columns * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->scale, rows * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->rhs, (columns + rows) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->dual, rows * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->info, sizeof(int)) != cudaSuccess)
        return fail();
    cudaMemcpy(factor->row_pointers, row_pointers, (rows + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(factor->column_indices, column_indices, nonzeros * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(factor->column_pointers, column_pointers.data(), (columns + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(factor->row_indices, row_indices.data(), nonzeros * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(factor->matrix, matrix, nonzeros * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(factor->transpose, transpose.data(), nonzeros * sizeof(double), cudaMemcpyHostToDevice);
    if (factor->buffer_size(factor->handle, CUBLAS_FILL_MODE_LOWER, rows, factor->normal,
        rows, &factor->workspace_size) != CUSOLVER_STATUS_SUCCESS)
        return fail();
    if (cudaMalloc(&factor->workspace, factor->workspace_size * sizeof(double)) != cudaSuccess)
        return fail();
    if (verbose)
        fprintf(stderr, "IPM dense Schur: rows=%d columns=%d nnz=%d\n", rows, columns, nonzeros);
    return factor;
}

bool agent_dense_factor(AgentDense *factor, const double *primal_diagonal,
    const double *dual_diagonal, double regularization)
{
    if (factor->cpu)
        return agent_dense_cpu_factor(factor->cpu, primal_diagonal, dual_diagonal, regularization);
    const int rows = factor->rows;
    const int columns = factor->columns;
    if (cudaMemcpy(factor->rhs, primal_diagonal, columns * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(factor->rhs + columns, dual_diagonal, rows * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    dense_initialize<<<(std::max(columns, rows) + 255) / 256, 256>>>(columns, rows, factor->rhs,
        regularization, factor->inverse, factor->normal);
    dense_outer_products<<<(columns + 7) / 8, 256>>>(columns, rows, factor->column_pointers,
        factor->row_indices, factor->transpose, factor->inverse, factor->normal);
    dense_extract_scale<<<(rows + 255) / 256, 256>>>(rows, factor->normal, factor->scale);
    dense_scale_matrix<<<((size_t)rows * rows + 255) / 256, 256>>>(rows, factor->scale, factor->normal);
    if (factor->potrf(factor->handle, CUBLAS_FILL_MODE_LOWER, rows, factor->normal, rows,
        factor->workspace, factor->workspace_size, factor->info) != CUSOLVER_STATUS_SUCCESS)
        return false;
    int info = 0;
    if (cudaMemcpy(&info, factor->info, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    if (info && factor->verbose)
        fprintf(stderr, "IPM dense factor failed: %d\n", info);
    return info == 0;
}

bool agent_dense_solve(AgentDense *factor, double *right_hand_side)
{
    if (factor->cpu)
        return agent_dense_cpu_solve(factor->cpu, right_hand_side);
    const int rows = factor->rows;
    const int columns = factor->columns;
    if (cudaMemcpy(factor->rhs, right_hand_side, (columns + rows) * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    dense_schur_rhs<<<(rows + 7) / 8, 256>>>(columns, rows, factor->row_pointers,
        factor->column_indices, factor->matrix, factor->inverse, factor->scale, factor->rhs, factor->dual);
    if (factor->potrs(factor->handle, CUBLAS_FILL_MODE_LOWER, rows, 1, factor->normal,
        rows, factor->dual, rows, factor->info) != CUSOLVER_STATUS_SUCCESS)
        return false;
    dense_unscale_dual<<<(rows + 255) / 256, 256>>>(rows, factor->scale, factor->dual);
    dense_recover_primal<<<(columns + 7) / 8, 256>>>(columns, factor->column_pointers,
        factor->row_indices, factor->transpose, factor->inverse, factor->dual, factor->rhs);
    cudaMemcpy(factor->rhs + columns, factor->dual, rows * sizeof(double), cudaMemcpyDeviceToDevice);
    if (cudaMemcpy(right_hand_side, factor->rhs, (columns + rows) * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (int index = 0; index < columns + rows; ++index)
        if (!std::isfinite(right_hand_side[index]))
            return false;
    return true;
}
