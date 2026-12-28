#include "agent_super.h"
#include "utils.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
struct Supernode {
    int first, width, dimension, parent;
    int row_begin, map_begin;
    size_t value_begin, factor_begin;
};

struct SolveJob {
    int identifier, offset;
};

struct SuperLevel {
    std::vector<int> tiny;
    std::vector<int> small[5];
    std::vector<int> large;
    int all_begin = 0, all_count = 0;
    int small_begin[5] = {0, 0, 0, 0, 0};
    int tiny_begin = 0, tiny_count = 0;
    int regular_begin = 0, regular_count = 0, split_begin = 0, split_count = 0;
    int forward_begin = 0, forward_count = 0, backward_begin = 0, backward_count = 0;
};

double super_clock()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__global__ void initialize_fronts(int count, const size_t *map, const double *input, double *fronts)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        atomicAdd(fronts + map[index], input[index]);
}

__global__ void tiny_factor_fronts(int count, const int *schedule, const Supernode *nodes,
    const int *maps, const double *signs, double *fronts, double *factors, double *diagonal, int *failure)
{
    const int scheduled = blockIdx.x * blockDim.x + threadIdx.x;
    if (scheduled >= count)
        return;
    const Supernode node = nodes[schedule[scheduled]];
    const double *front = fronts + node.value_begin;
    double pivot = front[0];
    const double sign = signs[node.first];
    if (!isfinite(pivot))
    {
        atomicExch(failure, 1);
        pivot = sign;
    }
    if (pivot * sign < 1e-14)
        pivot = sign * 1e-14;
    diagonal[node.first] = pivot;
    factors[node.factor_begin] = pivot;
    double multiplier[16];
    for (int row = 1; row < node.dimension; ++row)
    {
        multiplier[row] = front[row] / pivot;
        factors[node.factor_begin + row] = multiplier[row];
    }
    if (node.parent < 0)
        return;
    const Supernode parent = nodes[node.parent];
    double *destination = fronts + parent.value_begin;
    for (int column = 1; column < node.dimension; ++column)
        for (int row = column; row < node.dimension; ++row)
            atomicAdd(destination + maps[node.map_begin + row - 1] +
                (size_t)maps[node.map_begin + column - 1] * parent.dimension,
                front[row + column * node.dimension] - multiplier[row] * pivot * multiplier[column]);
}

__global__ void tiny_forward_solve(int count, const int *schedule, const Supernode *nodes,
    const int *rows, const double *factors, double *rhs)
{
    const int scheduled = blockIdx.x * blockDim.x + threadIdx.x;
    if (scheduled >= count)
        return;
    const Supernode node = nodes[schedule[scheduled]];
    const double value = rhs[node.first];
    for (int row = 1; row < node.dimension; ++row)
        atomicAdd(rhs + rows[node.row_begin + row], -factors[node.factor_begin + row] * value);
}

__global__ void tiny_backward_solve(int count, const int *schedule, const Supernode *nodes,
    const int *rows, const double *factors, const double *diagonal, double *rhs)
{
    const int scheduled = blockIdx.x * blockDim.x + threadIdx.x;
    if (scheduled >= count)
        return;
    const Supernode node = nodes[schedule[scheduled]];
    double contribution = 0.0;
    for (int row = 1; row < node.dimension; ++row)
        contribution += factors[node.factor_begin + row] * rhs[rows[node.row_begin + row]];
    rhs[node.first] = rhs[node.first] / diagonal[node.first] - contribution;
}

template<bool Complete>
__global__ void factor_fronts(int count, const int *schedule, const Supernode *nodes,
    const int *maps, const double *signs, double *fronts, double *factors, double *diagonal, int *failure)
{
    const int scheduled = blockIdx.x;
    if (scheduled >= count)
        return;
    const Supernode node = nodes[schedule[scheduled]];
    const int dimension = Complete ? node.dimension : node.width;
    const int local_size = dimension * dimension;
    double *front = fronts + node.value_begin;
    extern __shared__ double shared[];
    for (int index = threadIdx.x; index < local_size; index += blockDim.x)
    {
        const int row = index % dimension, column = index / dimension;
        shared[index] = row >= column ? front[row + column * node.dimension] : 0.0;
    }
    __syncthreads();
    for (int pivot = 0; pivot < node.width; ++pivot)
    {
        if (threadIdx.x == 0)
        {
            double value = shared[pivot + pivot * dimension];
            const double sign = signs[node.first + pivot];
            if (!isfinite(value))
            {
                atomicExch(failure, 1);
                value = sign;
            }
            if (value * sign < 1e-14)
                value = sign * 1e-14;
            shared[pivot + pivot * dimension] = value;
            diagonal[node.first + pivot] = value;
        }
        __syncthreads();
        const double pivot_value = shared[pivot + pivot * dimension];
        for (int row = pivot + 1 + threadIdx.x; row < dimension; row += blockDim.x)
            shared[row + pivot * dimension] /= pivot_value;
        __syncthreads();
        for (int index = threadIdx.x; index < local_size; index += blockDim.x)
        {
            const int row = index % dimension, column = index / dimension;
            if (column > pivot && row >= column)
                shared[index] -= shared[row + pivot * dimension] * pivot_value * shared[column + pivot * dimension];
        }
        __syncthreads();
    }
    for (int index = threadIdx.x; index < local_size; index += blockDim.x)
    {
        const int row = index % dimension, column = index / dimension;
        if (row >= column)
        {
            front[row + column * node.dimension] = shared[index];
            if (column < node.width)
                factors[node.factor_begin + row + (size_t)column * node.dimension] = shared[index];
        }
    }
    if (Complete && node.parent >= 0)
    {
        const Supernode parent = nodes[node.parent];
        double *destination = fronts + parent.value_begin;
        const int remaining = dimension - node.width;
        for (int index = threadIdx.x; index < remaining * remaining; index += blockDim.x)
        {
            const int row = index % remaining, column = index / remaining;
            if (row >= column)
                atomicAdd(destination + maps[node.map_begin + row] +
                    (size_t)maps[node.map_begin + column] * parent.dimension,
                    shared[row + node.width + (column + node.width) * dimension]);
        }
    }
}

__global__ void scale_off_diagonal(Supernode node, double *fronts, double *factors, const double *diagonal)
{
    const int remaining = node.dimension - node.width;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= remaining * node.width)
        return;
    const int row = index % remaining, column = index / remaining;
    double *front = fronts + node.value_begin;
    const double value = front[row + node.width + (size_t)column * node.dimension];
    front[row + node.width + (size_t)column * node.dimension] = value / diagonal[node.first + column];
    factors[node.factor_begin + row + node.width + (size_t)column * node.dimension] = value / diagonal[node.first + column];
    front[column + (size_t)(row + node.width) * node.dimension] = value;
}

__global__ void scatter_update(Supernode node, Supernode parent, const int *maps, double *fronts)
{
    const int remaining = node.dimension - node.width;
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (size_t)remaining * remaining)
        return;
    const int row = index % remaining, column = index / remaining;
    if (row < column)
        return;
    atomicAdd(fronts + parent.value_begin + maps[node.map_begin + row] +
        (size_t)maps[node.map_begin + column] * parent.dimension,
        fronts[node.value_begin + row + node.width + (size_t)(column + node.width) * node.dimension]);
}

template<bool Shuffle, bool Update = true>
__global__ void forward_solve(int count, const int *schedule, const Supernode *nodes,
    const int *rows, const double *fronts, double *rhs)
{
    const int scheduled = blockIdx.x;
    if (scheduled >= count)
        return;
    const Supernode node = nodes[schedule[scheduled]];
    const double *front = fronts + node.factor_begin;
    extern __shared__ double local[];
    for (int column = threadIdx.x; column < node.width; column += blockDim.x)
        local[column] = rhs[node.first + column];
    __syncthreads();
    if (Shuffle && node.width <= 64)
    {
        if (threadIdx.x < 32)
        {
            const int lane = threadIdx.x;
            double first = lane < node.width ? local[lane] : 0.0;
            double second = lane + 32 < node.width ? local[lane + 32] : 0.0;
            for (int pivot = 0; pivot < node.width; ++pivot)
            {
                const double value = __shfl_sync(0xffffffff, pivot < 32 ? first : second, pivot % 32);
                if (lane > pivot && lane < node.width)
                    first -= front[lane + (size_t)pivot * node.dimension] * value;
                if (lane + 32 > pivot && lane + 32 < node.width)
                    second -= front[lane + 32 + (size_t)pivot * node.dimension] * value;
            }
            if (lane < node.width)
                local[lane] = first;
            if (lane + 32 < node.width)
                local[lane + 32] = second;
        }
        __syncthreads();
    }
    else
        for (int pivot = 0; pivot < node.width; ++pivot)
        {
            const double value = local[pivot];
            for (int row = pivot + 1 + threadIdx.x; row < node.width; row += blockDim.x)
                local[row] -= front[row + (size_t)pivot * node.dimension] * value;
            __syncthreads();
        }
    for (int column = threadIdx.x; column < node.width; column += blockDim.x)
        rhs[node.first + column] = local[column];
    if (Update)
        for (int row = node.width + threadIdx.x; row < node.dimension; row += blockDim.x)
        {
            double contribution = 0.0;
            for (int column = 0; column < node.width; ++column)
                contribution += front[row + (size_t)column * node.dimension] * local[column];
            atomicAdd(rhs + rows[node.row_begin + row], -contribution);
        }
}

template<bool Shuffle, bool Contribute = true>
__global__ void backward_solve(int count, const int *schedule, const Supernode *nodes,
    const int *rows, const double *fronts, const double *diagonal, double *rhs)
{
    const int scheduled = blockIdx.x;
    if (scheduled >= count)
        return;
    const Supernode node = nodes[schedule[scheduled]];
    const double *front = fronts + node.factor_begin;
    extern __shared__ double local[];
    const int lane = threadIdx.x % 32;
    const int group = threadIdx.x / 32;
    if (Contribute)
        for (int column = group; column < node.width; column += blockDim.x / 32)
        {
            double contribution = 0.0;
            for (int row = node.width + lane; row < node.dimension; row += 32)
                contribution += front[row + (size_t)column * node.dimension] * rhs[rows[node.row_begin + row]];
            for (int distance = 16; distance; distance >>= 1)
                contribution += __shfl_down_sync(0xffffffff, contribution, distance);
            if (lane == 0)
                local[column] = rhs[node.first + column] / diagonal[node.first + column] - contribution;
        }
    else
        for (int column = threadIdx.x; column < node.width; column += blockDim.x)
            local[column] = rhs[node.first + column];
    __syncthreads();
    if (Shuffle && node.width <= 64)
    {
        if (threadIdx.x < 32)
        {
            const int lane = threadIdx.x;
            double first = lane < node.width ? local[lane] : 0.0;
            double second = lane + 32 < node.width ? local[lane + 32] : 0.0;
            for (int pivot = node.width - 1; pivot >= 0; --pivot)
            {
                const double value = __shfl_sync(0xffffffff, pivot < 32 ? first : second, pivot % 32);
                if (lane < pivot)
                    first -= front[pivot + (size_t)lane * node.dimension] * value;
                if (lane + 32 < pivot)
                    second -= front[pivot + (size_t)(lane + 32) * node.dimension] * value;
            }
            if (lane < node.width)
                local[lane] = first;
            if (lane + 32 < node.width)
                local[lane + 32] = second;
        }
        __syncthreads();
    }
    else
        for (int pivot = node.width - 1; pivot >= 0; --pivot)
        {
            const double value = local[pivot];
            for (int row = threadIdx.x; row < pivot; row += blockDim.x)
                local[row] -= front[pivot + (size_t)row * node.dimension] * value;
            __syncthreads();
        }
    for (int column = threadIdx.x; column < node.width; column += blockDim.x)
        rhs[node.first + column] = local[column];
}

__global__ void forward_tiles(const SolveJob *jobs, const Supernode *nodes,
    const int *rows, const double *factors, double *rhs)
{
    const SolveJob job = jobs[blockIdx.x];
    const Supernode node = nodes[job.identifier];
    const int row = job.offset + threadIdx.x;
    if (row >= node.dimension)
        return;
    const double *front = factors + node.factor_begin;
    double contribution = 0.0;
    for (int column = 0; column < node.width; ++column)
        contribution += front[row + (size_t)column * node.dimension] * rhs[node.first + column];
    atomicAdd(rhs + rows[node.row_begin + row], -contribution);
}

__global__ void backward_columns(const SolveJob *jobs, const Supernode *nodes,
    const int *rows, const double *factors, const double *diagonal, double *rhs)
{
    const SolveJob job = jobs[blockIdx.x];
    const Supernode node = nodes[job.identifier];
    const double *front = factors + node.factor_begin;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    double contribution = 0.0;
    for (int row = node.width + threadIdx.x; row < node.dimension; row += blockDim.x)
        contribution += front[row + (size_t)job.offset * node.dimension] * rhs[rows[node.row_begin + row]];
    for (int distance = 16; distance; distance >>= 1)
        contribution += __shfl_down_sync(0xffffffff, contribution, distance);
    __shared__ double partial[8];
    if (lane == 0)
        partial[warp] = contribution;
    __syncthreads();
    if (warp == 0)
    {
        contribution = lane < 8 ? partial[lane] : 0.0;
        for (int distance = 16; distance; distance >>= 1)
            contribution += __shfl_down_sync(0xffffffff, contribution, distance);
        if (lane == 0)
            rhs[node.first + job.offset] = rhs[node.first + job.offset] /
                diagonal[node.first + job.offset] - contribution;
    }
}

}

struct AgentSuper {
    int size = 0, nonzeros = 0, maximum_width = 64;
    bool verbose = false;
    size_t storage_size = 0, factor_size = 0;
    std::vector<Supernode> nodes;
    std::vector<SuperLevel> levels;
    Supernode *device_nodes = nullptr;
    SolveJob *device_solve_jobs = nullptr;
    int *device_rows = nullptr, *device_maps = nullptr, *device_schedule = nullptr, *device_failure = nullptr;
    size_t *device_source_map = nullptr;
    double *device_fronts = nullptr, *device_factors = nullptr, *device_input = nullptr, *device_rhs = nullptr;
    double *device_diagonal = nullptr, *device_signs = nullptr;
    double *host_rhs = nullptr, *host_input = nullptr;
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<cudaStream_t> branch_streams;
    std::vector<cublasHandle_t> branch_handles;
    std::vector<cudaEvent_t> branch_done;
    cudaEvent_t fork_event = nullptr;
    cudaGraphExec_t factor_graph = nullptr, solve_graph = nullptr;

    ~AgentSuper()
    {
        if (factor_graph) cudaGraphExecDestroy(factor_graph);
        if (solve_graph) cudaGraphExecDestroy(solve_graph);
        for (cublasHandle_t branch : branch_handles) cublasDestroy(branch);
        for (cudaStream_t branch : branch_streams) cudaStreamDestroy(branch);
        for (cudaEvent_t event : branch_done) cudaEventDestroy(event);
        if (fork_event) cudaEventDestroy(fork_event);
        if (handle) cublasDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
        cudaFree(device_nodes);
        cudaFree(device_solve_jobs);
        cudaFree(device_rows);
        cudaFree(device_maps);
        cudaFree(device_schedule);
        cudaFree(device_failure);
        cudaFree(device_source_map);
        cudaFree(device_fronts);
        cudaFree(device_factors);
        cudaFree(device_input);
        cudaFree(device_rhs);
        cudaFree(device_diagonal);
        cudaFree(device_signs);
        if (host_rhs) cudaFreeHost(host_rhs);
        if (host_input) cudaFreeHost(host_input);
    }
};

namespace {
void factor_commands(AgentSuper *factor)
{
    CUDA_CHECK(cudaMemsetAsync(factor->device_fronts, 0, factor->storage_size * sizeof(double), factor->stream));
    CUDA_CHECK(cudaMemsetAsync(factor->device_failure, 0, sizeof(int), factor->stream));
    initialize_fronts<<<(factor->nonzeros + 255) / 256, 256, 0, factor->stream>>>(factor->nonzeros,
        factor->device_source_map, factor->device_input, factor->device_fronts);
    const double one = 1.0, negative = -1.0;
    for (int depth = (int)factor->levels.size() - 1; depth >= 0; --depth)
    {
        const SuperLevel &level = factor->levels[depth];
        const int branches = level.large.size() > 1 ?
            std::min((int)factor->branch_streams.size(), (int)level.large.size()) : 0;
        if (branches)
        {
            CUDA_CHECK(cudaEventRecord(factor->fork_event, factor->stream));
            for (int branch = 0; branch < branches; ++branch)
                CUDA_CHECK(cudaStreamWaitEvent(factor->branch_streams[branch], factor->fork_event, 0));
        }
        if (level.tiny_count)
            tiny_factor_fronts<<<(level.tiny_count + 255) / 256, 256, 0, factor->stream>>>(
                level.tiny_count, factor->device_schedule + level.tiny_begin, factor->device_nodes,
                factor->device_maps, factor->device_signs, factor->device_fronts,
                factor->device_factors, factor->device_diagonal, factor->device_failure);
        for (int bin = 0; bin < 5; ++bin)
            if (!level.small[bin].empty())
            {
                const int count = (int)level.small[bin].size();
                const int dimension = 8 << bin;
                factor_fronts<true><<<count, 256, dimension * dimension * sizeof(double), factor->stream>>>(
                    count, factor->device_schedule + level.small_begin[bin], factor->device_nodes,
                    factor->device_maps, factor->device_signs, factor->device_fronts,
                    factor->device_factors, factor->device_diagonal, factor->device_failure);
            }
        int branch_index = 0;
        for (int identifier : level.large)
        {
            const cudaStream_t execution_stream = branches ?
                factor->branch_streams[branch_index % branches] : factor->stream;
            const cublasHandle_t execution_handle = branches ?
                factor->branch_handles[branch_index % branches] : factor->handle;
            ++branch_index;
            const Supernode node = factor->nodes[identifier];
            const int remaining = node.dimension - node.width;
            factor_fronts<false><<<1, 256, node.width * node.width * sizeof(double), execution_stream>>>(1,
                factor->device_schedule + factor->size + identifier, factor->device_nodes,
                factor->device_maps, factor->device_signs, factor->device_fronts,
                factor->device_factors, factor->device_diagonal, factor->device_failure);
            if (remaining == 0)
                continue;
            double *front = factor->device_fronts + node.value_begin;
            CUBLAS_CHECK(cublasDtrsm(execution_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                CUBLAS_OP_T, CUBLAS_DIAG_UNIT, remaining, node.width, &one,
                front, node.dimension, front + node.width, node.dimension));
            scale_off_diagonal<<<(remaining * node.width + 255) / 256, 256, 0, execution_stream>>>(
                node, factor->device_fronts, factor->device_factors, factor->device_diagonal);
            CUBLAS_CHECK(cublasDgemm(execution_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                remaining, remaining, node.width, &negative, front + node.width, node.dimension,
                front + (size_t)node.width * node.dimension, node.dimension, &one,
                front + node.width + (size_t)node.width * node.dimension, node.dimension));
            if (node.parent >= 0)
                scatter_update<<<((size_t)remaining * remaining + 255) / 256, 256, 0, execution_stream>>>(node,
                    factor->nodes[node.parent], factor->device_maps, factor->device_fronts);
        }
        for (int branch = 0; branch < branches; ++branch)
        {
            CUDA_CHECK(cudaEventRecord(factor->branch_done[branch], factor->branch_streams[branch]));
            CUDA_CHECK(cudaStreamWaitEvent(factor->stream, factor->branch_done[branch], 0));
        }
    }
}

void solve_commands(AgentSuper *factor)
{
    const bool split = factor->storage_size >= 256000000;
    for (int depth = (int)factor->levels.size() - 1; depth >= 0; --depth)
    {
        const SuperLevel &level = factor->levels[depth];
        if (level.tiny_count)
            tiny_forward_solve<<<(level.tiny_count + 255) / 256, 256, 0, factor->stream>>>(
                level.tiny_count, factor->device_schedule + level.tiny_begin, factor->device_nodes,
                factor->device_rows, factor->device_factors, factor->device_rhs);
        const int count = split ? level.regular_count : level.all_count - level.tiny_count;
        const int begin = split ? level.regular_begin : level.all_begin + level.tiny_count;
        if (count)
            forward_solve<true><<<count, 256, factor->maximum_width * sizeof(double), factor->stream>>>(
                count, factor->device_schedule + begin, factor->device_nodes,
                factor->device_rows, factor->device_factors, factor->device_rhs);
        if (split && level.split_count)
        {
            forward_solve<true, false><<<level.split_count, 256, factor->maximum_width * sizeof(double), factor->stream>>>(
                level.split_count, factor->device_schedule + level.split_begin, factor->device_nodes,
                factor->device_rows, factor->device_factors, factor->device_rhs);
            forward_tiles<<<level.forward_count, 256, 0, factor->stream>>>(
                factor->device_solve_jobs + level.forward_begin, factor->device_nodes,
                factor->device_rows, factor->device_factors, factor->device_rhs);
        }
    }
    for (const SuperLevel &level : factor->levels)
    {
        if (level.tiny_count)
            tiny_backward_solve<<<(level.tiny_count + 255) / 256, 256, 0, factor->stream>>>(
                level.tiny_count, factor->device_schedule + level.tiny_begin, factor->device_nodes,
                factor->device_rows, factor->device_factors, factor->device_diagonal, factor->device_rhs);
        const int count = split ? level.regular_count : level.all_count - level.tiny_count;
        const int begin = split ? level.regular_begin : level.all_begin + level.tiny_count;
        if (count)
            backward_solve<true><<<count, 256, factor->maximum_width * sizeof(double), factor->stream>>>(
                count, factor->device_schedule + begin, factor->device_nodes,
                factor->device_rows, factor->device_factors, factor->device_diagonal, factor->device_rhs);
        if (split && level.split_count)
        {
            backward_columns<<<level.backward_count, 256, 0, factor->stream>>>(
                factor->device_solve_jobs + level.backward_begin, factor->device_nodes,
                factor->device_rows, factor->device_factors, factor->device_diagonal, factor->device_rhs);
            backward_solve<true, false><<<level.split_count, 256, factor->maximum_width * sizeof(double), factor->stream>>>(
                level.split_count, factor->device_schedule + level.split_begin, factor->device_nodes,
                factor->device_rows, factor->device_factors, factor->device_diagonal, factor->device_rhs);
        }
    }
}

template<class Value>
void upload(Value **destination, const std::vector<Value> &source)
{
    CUDA_CHECK(cudaMalloc(destination, std::max((size_t)1, source.size()) * sizeof(Value)));
    if (!source.empty())
        CUDA_CHECK(cudaMemcpy(*destination, source.data(), source.size() * sizeof(Value), cudaMemcpyHostToDevice));
}
}

void agent_super_destroy(AgentSuper *factor)
{
    delete factor;
}

AgentSuper *agent_super_create(int size, const int *matrix_pointers, const int *matrix_rows,
    const double *matrix_values, const int *lower_pointers, const int *lower_rows, bool verbose)
{
    const double start = super_clock();
    AgentSuper *factor = new AgentSuper;
    size_t free_memory = 0, total_memory = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_memory, &total_memory));
    const size_t storage_limit = std::min((size_t)6000000000ULL, (free_memory / sizeof(double)) * 3 / 4);
    factor->size = size;
    factor->nonzeros = matrix_pointers[size];
    factor->verbose = verbose;
    std::vector<int> column_node(size), rows;
    rows.reserve(lower_pointers[size] + size);
    for (int first = 0; first < size;)
    {
        int end = first + 1;
        while (end < size && end - first < factor->maximum_width)
        {
            const int previous_begin = lower_pointers[end - 1];
            const int previous_end = lower_pointers[end];
            const int current_end = lower_pointers[end + 1];
            if (previous_end - previous_begin != current_end - previous_end + 1 ||
                lower_rows[previous_begin] != end ||
                !std::equal(lower_rows + previous_begin + 1, lower_rows + previous_end,
                    lower_rows + previous_end))
                break;
            ++end;
        }
        Supernode node;
        node.first = first;
        node.width = end - first;
        node.dimension = 1 + lower_pointers[first + 1] - lower_pointers[first];
        node.parent = -1;
        node.row_begin = (int)rows.size();
        node.map_begin = 0;
        node.value_begin = factor->storage_size;
        node.factor_begin = factor->factor_size;
        factor->storage_size += (size_t)node.dimension * node.dimension;
        factor->factor_size += (size_t)node.dimension * node.width;
        if (factor->storage_size > storage_limit)
        {
            if (verbose) fprintf(stderr, "Supernodal storage limit %zu\n", factor->storage_size);
            delete factor;
            return nullptr;
        }
        rows.push_back(first);
        rows.insert(rows.end(), lower_rows + lower_pointers[first], lower_rows + lower_pointers[first + 1]);
        for (int column = first; column < end; ++column)
            column_node[column] = (int)factor->nodes.size();
        factor->nodes.push_back(node);
        first = end;
    }
    std::vector<int> depth(factor->nodes.size()), maps;
    const int small_limit = 128;
    const int tiny_limit = 8;
    for (int identifier = (int)factor->nodes.size() - 1; identifier >= 0; --identifier)
    {
        Supernode &node = factor->nodes[identifier];
        if (node.dimension > node.width)
        {
            node.parent = column_node[rows[node.row_begin + node.width]];
            depth[identifier] = depth[node.parent] + 1;
        }
        if ((int)factor->levels.size() <= depth[identifier])
            factor->levels.resize(depth[identifier] + 1);
        SuperLevel &level = factor->levels[depth[identifier]];
        if (node.width == 1 && node.dimension <= tiny_limit)
            level.tiny.push_back(identifier);
        else if (node.dimension <= small_limit)
        {
            const int bin = node.dimension <= 8 ? 0 : node.dimension <= 16 ? 1 : node.dimension <= 32 ? 2 :
                node.dimension <= 64 ? 3 : 4;
            level.small[bin].push_back(identifier);
        }
        else
            level.large.push_back(identifier);
    }
    std::vector<int> schedule(size + factor->nodes.size());
    int scheduled = 0;
    for (SuperLevel &level : factor->levels)
    {
        level.all_begin = scheduled;
        level.tiny_begin = scheduled;
        for (int identifier : level.tiny)
            schedule[scheduled++] = identifier;
        level.tiny_count = scheduled - level.tiny_begin;
        for (int bin = 0; bin < 5; ++bin)
        {
            level.small_begin[bin] = scheduled;
            for (int identifier : level.small[bin])
                schedule[scheduled++] = identifier;
        }
        for (int identifier : level.large)
            schedule[scheduled++] = identifier;
        level.all_count = scheduled - level.all_begin;
    }
    for (size_t identifier = 0; identifier < factor->nodes.size(); ++identifier)
        schedule[size + identifier] = (int)identifier;
    const int split_threshold = 1024;
    const int split_width = 8;
    auto is_split = [&](int identifier) {
        const Supernode &node = factor->nodes[identifier];
        return node.dimension - node.width >= split_threshold && node.width >= split_width;
    };
    std::vector<SolveJob> solve_jobs;
    for (SuperLevel &level : factor->levels)
    {
        level.regular_begin = (int)schedule.size();
        for (int position = level.all_begin + level.tiny_count; position < level.all_begin + level.all_count; ++position)
            if (!is_split(schedule[position]))
                schedule.push_back(schedule[position]);
        level.regular_count = (int)schedule.size() - level.regular_begin;
        level.split_begin = (int)schedule.size();
        for (int position = level.all_begin + level.tiny_count; position < level.all_begin + level.all_count; ++position)
            if (is_split(schedule[position]))
                schedule.push_back(schedule[position]);
        level.split_count = (int)schedule.size() - level.split_begin;
        level.forward_begin = (int)solve_jobs.size();
        for (int position = level.split_begin; position < level.split_begin + level.split_count; ++position)
        {
            const int identifier = schedule[position];
            const Supernode &node = factor->nodes[identifier];
            for (int row = node.width; row < node.dimension; row += 256)
                solve_jobs.push_back({identifier, row});
        }
        level.forward_count = (int)solve_jobs.size() - level.forward_begin;
        level.backward_begin = (int)solve_jobs.size();
        for (int position = level.split_begin; position < level.split_begin + level.split_count; ++position)
        {
            const int identifier = schedule[position];
            for (int column = 0; column < factor->nodes[identifier].width; ++column)
                solve_jobs.push_back({identifier, column});
        }
        level.backward_count = (int)solve_jobs.size() - level.backward_begin;
    }
    for (Supernode &node : factor->nodes)
    {
        node.map_begin = (int)maps.size();
        if (node.parent < 0)
            continue;
        const Supernode &parent = factor->nodes[node.parent];
        int parent_position = 0;
        for (int local = node.width; local < node.dimension; ++local)
        {
            const int global = rows[node.row_begin + local];
            while (parent_position < parent.dimension && rows[parent.row_begin + parent_position] < global)
                ++parent_position;
            if (parent_position == parent.dimension || rows[parent.row_begin + parent_position] != global)
            {
                delete factor;
                return nullptr;
            }
            maps.push_back(parent_position);
        }
    }
    std::vector<size_t> source_map(factor->nonzeros);
    std::vector<double> signs(size, 1.0);
    for (int column = 0; column < size; ++column)
        for (int entry = matrix_pointers[column]; entry < matrix_pointers[column + 1]; ++entry)
        {
            const int low = matrix_rows[entry];
            const Supernode &node = factor->nodes[column_node[low]];
            auto begin = rows.begin() + node.row_begin;
            auto location = std::lower_bound(begin, begin + node.dimension, column);
            if (location == begin + node.dimension || *location != column)
            {
                delete factor;
                return nullptr;
            }
            source_map[entry] = node.value_begin + (size_t)(low - node.first) * node.dimension +
                (size_t)(location - begin);
            if (low == column)
                signs[column] = matrix_values[entry] >= 0.0 ? 1.0 : -1.0;
        }
    if (verbose)
        fprintf(stderr, "Supernodal symbolic n=%d nodes=%zu levels=%zu values=%zu rows=%zu time=%.3f\n",
            size, factor->nodes.size(), factor->levels.size(), factor->storage_size, rows.size(), super_clock() - start);
    CUDA_CHECK(cudaStreamCreate(&factor->stream));
    if (small_limit > 64)
        CUDA_CHECK(cudaFuncSetAttribute(factor_fronts<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            128 * 128 * sizeof(double)));
    CUBLAS_CHECK(cublasCreate(&factor->handle));
    CUBLAS_CHECK(cublasSetStream(factor->handle, factor->stream));
    const int stream_count = factor->storage_size >= 100000000 ? 4 : 1;
    if (stream_count > 1)
    {
        CUDA_CHECK(cudaEventCreateWithFlags(&factor->fork_event, cudaEventDisableTiming));
        factor->branch_streams.resize(stream_count);
        factor->branch_handles.resize(stream_count);
        factor->branch_done.resize(stream_count);
        for (int branch = 0; branch < stream_count; ++branch)
        {
            CUDA_CHECK(cudaStreamCreateWithFlags(&factor->branch_streams[branch], cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&factor->branch_done[branch], cudaEventDisableTiming));
            CUBLAS_CHECK(cublasCreate(&factor->branch_handles[branch]));
            CUBLAS_CHECK(cublasSetStream(factor->branch_handles[branch], factor->branch_streams[branch]));
        }
    }
    upload(&factor->device_nodes, factor->nodes);
    upload(&factor->device_solve_jobs, solve_jobs);
    upload(&factor->device_rows, rows);
    upload(&factor->device_maps, maps);
    upload(&factor->device_schedule, schedule);
    upload(&factor->device_source_map, source_map);
    upload(&factor->device_signs, signs);
    if (cudaMalloc(&factor->device_fronts, factor->storage_size * sizeof(double)) != cudaSuccess)
    {
        delete factor;
        cudaGetLastError();
        return nullptr;
    }
    CUDA_CHECK(cudaMalloc(&factor->device_factors, factor->factor_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&factor->device_input, factor->nonzeros * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&factor->device_rhs, size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&factor->device_diagonal, size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&factor->device_failure, sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&factor->host_rhs, size * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&factor->host_input, factor->nonzeros * sizeof(double)));
    if (!agent_super_update(factor, matrix_values))
    {
        delete factor;
        return nullptr;
    }
    if (verbose)
        fprintf(stderr, "Supernodal ready %.3f\n", super_clock() - start);
    return factor;
}

bool agent_super_update(AgentSuper *factor, const double *matrix_values)
{
    memcpy(factor->host_input, matrix_values, factor->nonzeros * sizeof(double));
    CUDA_CHECK(cudaMemcpyAsync(factor->device_input, factor->host_input, factor->nonzeros * sizeof(double),
        cudaMemcpyHostToDevice, factor->stream));
    if (!factor->factor_graph)
    {
        factor_commands(factor);
        CUDA_CHECK(cudaStreamSynchronize(factor->stream));
        CUDA_CHECK(cudaStreamBeginCapture(factor->stream, cudaStreamCaptureModeGlobal));
        factor_commands(factor);
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamEndCapture(factor->stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&factor->factor_graph, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    else
        CUDA_CHECK(cudaGraphLaunch(factor->factor_graph, factor->stream));
    int failure = 0;
    CUDA_CHECK(cudaMemcpyAsync(&failure, factor->device_failure, sizeof(int), cudaMemcpyDeviceToHost, factor->stream));
    CUDA_CHECK(cudaStreamSynchronize(factor->stream));
    return failure == 0;
}

bool agent_super_solve(AgentSuper *factor, double *right_hand_side)
{
    memcpy(factor->host_rhs, right_hand_side, factor->size * sizeof(double));
    CUDA_CHECK(cudaMemcpyAsync(factor->device_rhs, factor->host_rhs, factor->size * sizeof(double),
        cudaMemcpyHostToDevice, factor->stream));
    if (!factor->solve_graph)
    {
        CUDA_CHECK(cudaStreamBeginCapture(factor->stream, cudaStreamCaptureModeGlobal));
        solve_commands(factor);
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamEndCapture(factor->stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&factor->solve_graph, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaGraphLaunch(factor->solve_graph, factor->stream));
    CUDA_CHECK(cudaMemcpyAsync(factor->host_rhs, factor->device_rhs, factor->size * sizeof(double),
        cudaMemcpyDeviceToHost, factor->stream));
    CUDA_CHECK(cudaStreamSynchronize(factor->stream));
    memcpy(right_hand_side, factor->host_rhs, factor->size * sizeof(double));
    for (int index = 0; index < factor->size; ++index)
        if (!std::isfinite(right_hand_side[index]))
            return false;
    return true;
}
