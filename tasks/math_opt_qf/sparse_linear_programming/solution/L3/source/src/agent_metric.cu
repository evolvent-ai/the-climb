#include "agent_metric.h"
#include "utils.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {
struct BlockMetric {
    int size, pairs = 0;
    int *partner;
    double *storage, *diagonal, *off, *inverse, *inverse_off, *root, *root_off, *temp;
};

struct MetricContext {
    BlockMetric primal, dual;
};

__global__ void summarize_rows(int rows, const int *pointers, const int *indices,
    const double *values, int *keys, double *norms)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int lane = threadIdx.x % 16;
    const unsigned active = __ballot_sync(0xffffffff, row < rows);
    if (row >= rows)
        return;
    double norm = 0.0, maximum = -1.0;
    int key = -1;
    for (int entry = pointers[row] + lane; entry < pointers[row + 1]; entry += 16)
    {
        norm += values[entry] * values[entry];
        const double magnitude = fabs(values[entry]);
        if (magnitude > maximum || (magnitude == maximum && indices[entry] < key))
        {
            maximum = magnitude;
            key = indices[entry];
        }
    }
    for (int distance = 8; distance; distance >>= 1)
    {
        norm += __shfl_down_sync(active, norm, distance, 16);
        const double other_maximum = __shfl_down_sync(active, maximum, distance, 16);
        const int other_key = __shfl_down_sync(active, key, distance, 16);
        if (other_maximum > maximum || (other_maximum == maximum && other_key < key))
        {
            maximum = other_maximum;
            key = other_key;
        }
    }
    if (lane == 0)
    {
        keys[row] = key;
        norms[row] = norm;
    }
}

__global__ void pair_products(int count, const int *first_rows, const int *second_rows,
    const int *pointers, const int *indices, const double *values, double *products)
{
    const int pair = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int lane = threadIdx.x % 16;
    const unsigned active = __ballot_sync(0xffffffff, pair < count);
    if (pair >= count)
        return;
    int first = first_rows[pair], second = second_rows[pair];
    if (pointers[first + 1] - pointers[first] > pointers[second + 1] - pointers[second])
    {
        const int swap = first;
        first = second;
        second = swap;
    }
    double inner = 0.0;
    for (int entry = pointers[first] + lane; entry < pointers[first + 1]; entry += 16)
    {
        int lower = pointers[second], upper = pointers[second + 1];
        const int column = indices[entry];
        while (lower < upper)
        {
            const int middle = lower + (upper - lower) / 2;
            if (indices[middle] < column)
                lower = middle + 1;
            else
                upper = middle;
        }
        if (lower < pointers[second + 1] && indices[lower] == column)
            inner += values[entry] * values[lower];
    }
    for (int distance = 8; distance; distance >>= 1)
        inner += __shfl_down_sync(active, inner, distance, 16);
    if (lane == 0)
        products[pair] = inner;
}

void build_metric(BlockMetric &metric, const cu_sparse_matrix_csr_t *matrix)
{
    const int rows = matrix->num_rows;
    const int nonzeros = matrix->num_nonzeros;
    metric.size = rows;
    std::vector<int> partner(rows);
    std::iota(partner.begin(), partner.end(), 0);
    std::vector<double> diagonal(rows, 1.0), off(rows, 0.0);
    {
        std::vector<int> row_keys(rows);
        std::vector<double> norms(rows);
        int *device_keys;
        double *device_norms;
        CUDA_CHECK(cudaMalloc(&device_keys, rows * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&device_norms, rows * sizeof(double)));
        summarize_rows<<<(rows * 16 + 255) / 256, 256>>>(rows, matrix->row_ptr,
            matrix->col_ind, matrix->val, device_keys, device_norms);
        CUDA_CHECK(cudaMemcpy(row_keys.data(), device_keys, rows * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(norms.data(), device_norms, rows * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(device_keys));
        CUDA_CHECK(cudaFree(device_norms));
        std::vector<std::pair<int, int>> keys(rows);
        if ((long long)matrix->num_cols <= 8LL * rows)
        {
            std::vector<int> offsets((size_t)matrix->num_cols + 2, 0);
            for (int key : row_keys)
                ++offsets[(size_t)(key + 1) + 1];
            for (size_t key = 1; key < offsets.size(); ++key)
                offsets[key] += offsets[key - 1];
            for (int row = 0; row < rows; ++row)
                keys[offsets[row_keys[row] + 1]++] = {row_keys[row], row};
        }
        else
        {
            for (int row = 0; row < rows; ++row)
                keys[row] = {row_keys[row], row};
            std::sort(keys.begin(), keys.end());
        }
        std::vector<int> first_rows, second_rows, starts(rows + 1);
        first_rows.reserve(2 * rows);
        second_rows.reserve(2 * rows);
        for (int first = 0; first < rows;)
        {
            int end = first + 1;
            while (end < rows && keys[end].first == keys[first].first)
                ++end;
            for (int position = first; position < end; ++position)
            {
                starts[position] = (int)first_rows.size();
                if (keys[first].first >= 0)
                    for (int other = position + 1; other < std::min(end, position + 33); ++other)
                    {
                        first_rows.push_back(keys[position].second);
                        second_rows.push_back(keys[other].second);
                    }
            }
            first = end;
        }
        const int candidate_count = (int)first_rows.size();
        starts[rows] = candidate_count;
        std::vector<double> products(candidate_count);
        if (candidate_count)
        {
            int *device_rows;
            double *device_products;
            CUDA_CHECK(cudaMalloc(&device_rows, 2 * (size_t)candidate_count * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&device_products, candidate_count * sizeof(double)));
            CUDA_CHECK(cudaMemcpy(device_rows, first_rows.data(), candidate_count * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(device_rows + candidate_count, second_rows.data(),
                candidate_count * sizeof(int), cudaMemcpyHostToDevice));
            pair_products<<<(candidate_count * 16 + 255) / 256, 256>>>(candidate_count,
                device_rows, device_rows + candidate_count, matrix->row_ptr,
                matrix->col_ind, matrix->val, device_products);
            CUDA_CHECK(cudaMemcpy(products.data(), device_products, candidate_count * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(device_rows));
            CUDA_CHECK(cudaFree(device_products));
        }
        const double threshold = 0.95;
        const double floor = 0.03;
        for (int first = 0; first < rows;)
        {
            int end = first + 1;
            while (end < rows && keys[end].first == keys[first].first)
                ++end;
            for (int position = first; position < end && keys[first].first >= 0; ++position)
            {
                const int row = keys[position].second;
                if (partner[row] != row || norms[row] == 0.0)
                    continue;
                double best = threshold;
                double best_inner = 0.0;
                int mate = -1;
                for (int entry = starts[position]; entry < starts[position + 1]; ++entry)
                {
                    const int candidate = second_rows[entry];
                    if (partner[candidate] != candidate || norms[candidate] == 0.0)
                        continue;
                    const double inner = products[entry];
                    const double correlation = std::abs(inner) / std::sqrt(norms[row] * norms[candidate]);
                    if (correlation > best)
                    {
                        best = correlation;
                        best_inner = inner;
                        mate = candidate;
                    }
                }
                if (mate >= 0)
                {
                    const double correlation = best_inner / std::sqrt(norms[row] * norms[mate]);
                    const double denominator = std::max(floor, 1.0 - correlation * correlation);
                    const double ratio = std::sqrt(norms[mate] / norms[row]);
                    const double regularized = std::copysign(std::sqrt(std::max(0.0, 1.0 - denominator)), correlation);
                    diagonal[row] = ratio / denominator;
                    diagonal[mate] = 1.0 / (ratio * denominator);
                    off[row] = off[mate] = -regularized / denominator;
                    partner[row] = mate;
                    partner[mate] = row;
                    ++metric.pairs;
                }
            }
            first = end;
        }
    }
    std::vector<double> inverse(rows), inverse_off(rows), root(rows), root_off(rows);
    for (int row = 0; row < rows; ++row)
    {
        const double determinant = diagonal[row] * diagonal[partner[row]] - off[row] * off[row];
        inverse[row] = diagonal[partner[row]] / determinant;
        inverse_off[row] = -off[row] / determinant;
        const double root_det = std::sqrt(determinant);
        const double divisor = std::sqrt(diagonal[row] + diagonal[partner[row]] + 2.0 * root_det);
        root[row] = (diagonal[row] + root_det) / divisor;
        root_off[row] = off[row] / divisor;
    }
    CUDA_CHECK(cudaMalloc(&metric.partner, rows * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&metric.storage, 7 * (size_t)rows * sizeof(double)));
    metric.diagonal = metric.storage;
    metric.off = metric.diagonal + rows;
    metric.inverse = metric.off + rows;
    metric.inverse_off = metric.inverse + rows;
    metric.root = metric.inverse_off + rows;
    metric.root_off = metric.root + rows;
    metric.temp = metric.root_off + rows;
    CUDA_CHECK(cudaMemcpy(metric.partner, partner.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(metric.diagonal, diagonal.data(), rows * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(metric.off, off.data(), rows * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(metric.inverse, inverse.data(), rows * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(metric.inverse_off, inverse_off.data(), rows * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(metric.root, root.data(), rows * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(metric.root_off, root_off.data(), rows * sizeof(double), cudaMemcpyHostToDevice));
}

__global__ void apply_block(int size, const int *partner, const double *diagonal,
    const double *off, const double *input, double *output)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        output[index] = diagonal[index] * input[index] + off[index] * input[partner[index]];
}

struct Pair {
    double first, second;
};

__device__ void consider(Pair value, Pair argument, double first, double second, double cross,
    double &best, Pair &answer)
{
    const double delta_first = value.first - argument.first;
    const double delta_second = value.second - argument.second;
    const double cost = first * delta_first * delta_first + second * delta_second * delta_second +
        2.0 * cross * delta_first * delta_second;
    if (cost < best)
    {
        best = cost;
        answer = value;
    }
}

__device__ Pair project_pair(Pair argument, Pair lower, Pair upper, double first, double second, double cross)
{
    if (argument.first >= lower.first && argument.first <= upper.first &&
        argument.second >= lower.second && argument.second <= upper.second)
        return argument;
    Pair answer = {fmax(lower.first, fmin(upper.first, argument.first)),
        fmax(lower.second, fmin(upper.second, argument.second))};
    double best = INFINITY;
    if (isfinite(lower.first))
        consider({lower.first, fmax(lower.second, fmin(upper.second,
            argument.second - cross / second * (lower.first - argument.first)))},
            argument, first, second, cross, best, answer);
    if (isfinite(upper.first))
        consider({upper.first, fmax(lower.second, fmin(upper.second,
            argument.second - cross / second * (upper.first - argument.first)))},
            argument, first, second, cross, best, answer);
    if (isfinite(lower.second))
        consider({fmax(lower.first, fmin(upper.first,
            argument.first - cross / first * (lower.second - argument.second))), lower.second},
            argument, first, second, cross, best, answer);
    if (isfinite(upper.second))
        consider({fmax(lower.first, fmin(upper.first,
            argument.first - cross / first * (upper.second - argument.second))), upper.second},
            argument, first, second, cross, best, answer);
    return answer;
}

template<bool Primal, bool Major>
__global__ void projected_step(int size, const int *partner, const double *diagonal, const double *off,
    const double *inverse, const double *inverse_off, double *current, double *projected,
    double *reflected, const double *anchor, const double *product, const double *objective,
    const double *lower, const double *upper, double *reduced, const double *step_pointer,
    const int *count_pointer, int offset, double reflection)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size)
        return;
    const int mate = partner[index];
    if (mate < index)
        return;
    const double step = *step_pointer;
    const int iteration = *count_pointer + offset;
    const double weight = (double)iteration / (iteration + 1.0);
    Pair old = {current[index], current[mate]};
    Pair point;
    Pair gradient = {Primal ? objective[index] - product[index] : product[index],
        Primal ? objective[mate] - product[mate] : product[mate]};
    if (mate == index)
    {
        if (Primal)
            point.first = fmax(lower[index], fmin(upper[index], old.first - step * gradient.first));
        else
        {
            const double argument = old.first / step - product[index];
            point.first = step * (argument - fmax(-upper[index], fmin(-lower[index], argument)));
        }
        point.second = point.first;
    }
    else if (Primal)
    {
        Pair argument = {old.first - step * (diagonal[index] * gradient.first + off[index] * gradient.second),
            old.second - step * (diagonal[mate] * gradient.second + off[index] * gradient.first)};
        point = project_pair(argument, {lower[index], lower[mate]}, {upper[index], upper[mate]},
            inverse[index], inverse[mate], inverse_off[index]);
    }
    else
    {
        Pair argument = {product[index] - (inverse[index] * old.first + inverse_off[index] * old.second) / step,
            product[mate] - (inverse[mate] * old.second + inverse_off[index] * old.first) / step};
        Pair activity = project_pair(argument, {lower[index], lower[mate]}, {upper[index], upper[mate]},
            diagonal[index], diagonal[mate], off[index]);
        Pair residual = {product[index] - activity.first, product[mate] - activity.second};
        point.first = old.first - step * (diagonal[index] * residual.first + off[index] * residual.second);
        point.second = old.second - step * (diagonal[mate] * residual.second + off[index] * residual.first);
        if (!isfinite(lower[index])) point.first = fmin(point.first, 0.0);
        if (!isfinite(upper[index])) point.first = fmax(point.first, 0.0);
        if (!isfinite(lower[mate])) point.second = fmin(point.second, 0.0);
        if (!isfinite(upper[mate])) point.second = fmax(point.second, 0.0);
    }
    if (Primal && Major)
    {
        Pair delta = {point.first - old.first, point.second - old.second};
        reduced[index] = gradient.first + (inverse[index] * delta.first + inverse_off[index] * delta.second) / step;
        reduced[mate] = gradient.second + (inverse[mate] * delta.second + inverse_off[index] * delta.first) / step;
    }
    if (Major)
    {
        projected[index] = point.first;
        projected[mate] = point.second;
    }
    if (Primal || Major)
    {
        reflected[index] = 2.0 * point.first - old.first;
        reflected[mate] = 2.0 * point.second - old.second;
    }
    current[index] = weight * (old.first + 2.0 * reflection * (point.first - old.first)) + (1.0 - weight) * anchor[index];
    current[mate] = weight * (old.second + 2.0 * reflection * (point.second - old.second)) + (1.0 - weight) * anchor[mate];
}

template<bool Primal, bool Major>
void launch_step(pdhg_solver_state_t *state, BlockMetric &metric, int offset, double reflection)
{
    projected_step<Primal, Major><<<(metric.size + 255) / 256, 256, 0, state->stream>>>(metric.size,
        metric.partner, metric.diagonal, metric.off, metric.inverse, metric.inverse_off,
        Primal ? state->current_primal_solution : state->current_dual_solution,
        Primal ? state->pdhg_primal_solution : state->pdhg_dual_solution,
        Primal ? state->reflected_primal_solution : state->reflected_dual_solution,
        Primal ? state->initial_primal_solution : state->initial_dual_solution,
        Primal ? state->dual_product : state->primal_product, state->objective_vector,
        Primal ? state->variable_lower_bound : state->constraint_lower_bound,
        Primal ? state->variable_upper_bound : state->constraint_upper_bound,
        state->dual_slack, Primal ? state->d_primal_step_size : state->d_dual_step_size,
        state->d_inner_count, offset, reflection);
}
}

void agent_metric_initialize(pdhg_solver_state_t *state, bool verbose)
{
    if (state->primal_weight_balance <= 0.0 || state->constraint_matrix->num_nonzeros <= 1000000 ||
        state->num_variables <= 10000 || state->num_constraints <= 10000)
        return;
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    MetricContext *context = new MetricContext;
    build_metric(context->primal, state->constraint_matrix_t);
    build_metric(context->dual, state->constraint_matrix);
    if (verbose)
        fprintf(stderr, "Block metrics: primal=%d dual=%d\n", context->primal.pairs, context->dual.pairs);
    if (context->primal.pairs + context->dual.pairs == 0)
    {
        agent_metric_free(context);
        return;
    }
    state->metric = context;
}

void agent_metric_free(void *pointer)
{
    MetricContext *context = (MetricContext *)pointer;
    if (!context)
        return;
    CUDA_CHECK(cudaFree(context->primal.storage));
    CUDA_CHECK(cudaFree(context->primal.partner));
    CUDA_CHECK(cudaFree(context->dual.storage));
    CUDA_CHECK(cudaFree(context->dual.partner));
    delete context;
}

double agent_metric_spectral(pdhg_solver_state_t *state, int limit, double tolerance)
{
    if (!state->metric)
        return 0.0;
    MetricContext *context = (MetricContext *)state->metric;
    BlockMetric &primal = context->primal;
    BlockMetric &dual = context->dual;
    const size_t primal_stride = ((size_t)primal.size + 31) / 32 * 32;
    const size_t dual_stride = ((size_t)dual.size + 31) / 32 * 32;
    double *storage;
    CUDA_CHECK(cudaMalloc(&storage, (3 * dual_stride + 2 * primal_stride) * sizeof(double)));
    double *eigenvector = storage;
    double *input = eigenvector + dual_stride;
    double *weighted = input + dual_stride;
    double *transpose = weighted + dual_stride;
    double *weighted_transpose = transpose + primal_stride;
    // Seed the spectral estimate independently of all LP data.
    std::mt19937 generator(1783);
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    std::vector<double> initial(dual.size);
    for (double &value : initial)
        value = distribution(generator);
    CUDA_CHECK(cudaMemcpy(eigenvector, initial.data(), dual.size * sizeof(double), cudaMemcpyHostToDevice));
    double eigenvalue = 1.0;
    const double one = 1.0;
    for (int iteration = 0; iteration < limit; ++iteration)
    {
        CUDA_CHECK(cudaMemcpyAsync(input, eigenvector, dual.size * sizeof(double), cudaMemcpyDeviceToDevice, state->stream));
        double norm;
        CUBLAS_CHECK(cublasDnrm2(state->blas_handle, dual.size, input, 1, &norm));
        const double reciprocal = 1.0 / norm;
        CUBLAS_CHECK(cublasDscal(state->blas_handle, dual.size, &reciprocal, input, 1));
        apply_block<<<(dual.size + 255) / 256, 256, 0, state->stream>>>(dual.size,
            dual.partner, dual.root, dual.root_off, input, weighted);
        cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, weighted, transpose);
        apply_block<<<(primal.size + 255) / 256, 256, 0, state->stream>>>(primal.size,
            primal.partner, primal.diagonal, primal.off, transpose, weighted_transpose);
        cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, weighted_transpose, weighted);
        apply_block<<<(dual.size + 255) / 256, 256, 0, state->stream>>>(dual.size,
            dual.partner, dual.root, dual.root_off, weighted, eigenvector);
        CUBLAS_CHECK(cublasDdot(state->blas_handle, dual.size, input, 1, eigenvector, 1, &eigenvalue));
        const double negative = -eigenvalue;
        CUBLAS_CHECK(cublasDscal(state->blas_handle, dual.size, &negative, input, 1));
        CUBLAS_CHECK(cublasDaxpy(state->blas_handle, dual.size, &one, eigenvector, 1, input, 1));
        CUBLAS_CHECK(cublasDnrm2(state->blas_handle, dual.size, input, 1, &norm));
        if (norm < tolerance)
            break;
    }
    CUDA_CHECK(cudaFree(storage));
    return std::sqrt(eigenvalue);
}

bool agent_metric_step(pdhg_solver_state_t *state, int offset, double reflection, bool major, bool primal)
{
    if (!state->metric)
        return false;
    MetricContext *context = (MetricContext *)state->metric;
    if (primal)
    {
        cupdlpx_spmv_ATx(state->sparse_handle, state->spmv_ctx, state->current_dual_solution, state->dual_product);
        if (major) launch_step<true, true>(state, context->primal, offset, reflection);
        else launch_step<true, false>(state, context->primal, offset, reflection);
    }
    else
    {
        cupdlpx_spmv_Ax(state->sparse_handle, state->spmv_ctx, state->reflected_primal_solution, state->primal_product);
        if (major) launch_step<false, true>(state, context->dual, offset, reflection);
        else launch_step<false, false>(state, context->dual, offset, reflection);
    }
    return true;
}

bool agent_metric_norms(pdhg_solver_state_t *state, double *primal_norm, double *dual_norm)
{
    if (!state->metric)
        return false;
    MetricContext *context = (MetricContext *)state->metric;
    for (int side = 0; side < 2; ++side)
    {
        BlockMetric &metric = side == 0 ? context->primal : context->dual;
        const double *delta = side == 0 ? state->delta_primal_solution : state->delta_dual_solution;
        apply_block<<<(metric.size + 255) / 256, 256, 0, state->stream>>>(metric.size,
            metric.partner, metric.inverse, metric.inverse_off, delta, metric.temp);
        double norm;
        CUBLAS_CHECK(cublasDdot(state->blas_handle, metric.size, delta, 1, metric.temp, 1, &norm));
        *(side == 0 ? primal_norm : dual_norm) = std::sqrt(std::max(0.0, norm));
    }
    return true;
}
