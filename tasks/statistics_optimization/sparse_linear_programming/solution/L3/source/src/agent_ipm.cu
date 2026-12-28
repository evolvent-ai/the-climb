#include "agent_ipm.h"
#include "agent_refactor.h"
#include "agent_dense.h"
#include "agent_super.h"
#include "agent_parallel.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>
#include "agent_cusolver.h"
#include <cusolverSp.h>

namespace {
using Vector = std::vector<double>;
using Indices = std::vector<int>;

double wall_time()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double interval_project(double value, double lower, double upper)
{
    return std::max(lower, std::min(upper, value));
}

double cone_project(double value, double lower, double upper)
{
    if (!std::isfinite(lower))
        value = std::min(value, 0.0);
    if (!std::isfinite(upper))
        value = std::max(value, 0.0);
    return value;
}

struct IndexBitmap {
    std::vector<std::vector<unsigned long long>> levels;

    explicit IndexBitmap(int size)
    {
        size_t count = size;
        do
        {
            count = (count + 63) / 64;
            levels.emplace_back(count, 0ULL);
        } while (count > 1);
    }

    void insert(int index)
    {
        for (auto &level : levels)
        {
            const int word = index / 64;
            const auto previous = level[word];
            level[word] |= 1ULL << (index % 64);
            if (previous)
                break;
            index = word;
        }
    }

    void erase(int index)
    {
        for (auto &level : levels)
        {
            const int word = index / 64;
            level[word] &= ~(1ULL << (index % 64));
            if (level[word])
                break;
            index = word;
        }
    }

    int first() const
    {
        if (!levels.back()[0])
            return -1;
        int index = 0;
        for (auto level = levels.rbegin(); level != levels.rend(); ++level)
            index = index * 64 + __builtin_ctzll((*level)[index]);
        return index;
    }
};

// The augmented Newton system has diagonal blocks D_x and -D_s.
// Use a row Schur complement for wide matrices and sparse LDL otherwise.
struct SparseFactor {
    int size;
    int columns;
    Indices permutation, inverse, pointers, indices, diagonal_positions;
    Indices parent, marks, counts, pattern, lower_pointers, lower_rows;
    Vector coefficients, values, lower_values, diagonal, workspace, scaling, solution_workspace;
    double work_estimate = 0.0;
    AgentRefactor *gpu_refactor = nullptr;
    AgentDense *dense_factor = nullptr;
    AgentSuper *super_factor = nullptr;
    bool refactor_attempted = false;
    bool verbose_log = false;
    AgentParallel *execution = nullptr;

    template<class Function>
    void each(int count, const Function &function)
    {
        if (execution)
            execution->each(count, function);
        else
            for (int index = 0; index < count; ++index)
                function(index);
    }

    ~SparseFactor()
    {
        agent_refactor_destroy(gpu_refactor);
        agent_dense_destroy(dense_factor);
        agent_super_destroy(super_factor);
    }

    bool initialize(int num_columns, int num_rows, const int *row_ptr,
                    const int *col_ind, const Vector &matrix, bool verbose)
    {
        columns = num_columns;
        verbose_log = verbose;
        size = num_columns + num_rows;
        if (agent_dense_candidate(num_columns, num_rows, (int)matrix.size()))
        {
            dense_factor = agent_dense_create(num_columns, num_rows, row_ptr, col_ind, matrix.data(), verbose);
            if (dense_factor)
                return true;
        }
        std::vector<Indices> graph(size), elements(size), memberships(size);
        for (int row = 0; row < num_rows; ++row)
            for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry)
            {
                if (matrix[entry] == 0.0)
                    continue;
                const int column = col_ind[entry];
                graph[column].push_back(columns + row);
                graph[columns + row].push_back(column);
            }
        const double ordering_start = wall_time();
        // Eliminate low-degree nodes before ordering a large sparse core.
        const bool compress = size > 100000;
        const int compression = compress ? 8 : 0;
        using HeapEntry = std::pair<int, int>;
        std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> heap;
        if (!compress)
            for (int node = 0; node < size; ++node)
                heap.emplace((int)graph[node].size(), node);
        std::vector<bool> removed(size, false);
        Indices neighbors, degrees(size), seen(size, -1), degree_seen(size, -1);
        int degree_stamp = 0;
        for (int node = 0; node < size; ++node)
            degrees[node] = (int)graph[node].size();
        long long graph_work = 0;
        std::vector<IndexBitmap> degree_bits;
        if (compress)
        {
            degree_bits.reserve(compression + 1);
            for (int degree = 0; degree <= compression; ++degree)
                degree_bits.emplace_back(size);
            for (int node = 0; node < size; ++node)
                if (degrees[node] <= compression)
                    degree_bits[degrees[node]].insert(node);
        }
        while (compression && (int)permutation.size() < size)
        {
            int degree = 0, node = -1;
            while (degree <= compression && (node = degree_bits[degree].first()) < 0)
                ++degree;
            if (degree > compression)
                break;
            degree_bits[degree].erase(node);
            if (removed[node] || degree != degrees[node])
                continue;
            neighbors = graph[node];
            removed[node] = true;
            permutation.push_back(node);
            for (int neighbor : neighbors)
            {
                auto &adjacent = graph[neighbor];
                auto location = std::find(adjacent.begin(), adjacent.end(), node);
                if (location != adjacent.end())
                {
                    *location = adjacent.back();
                    adjacent.pop_back();
                }
            }
            for (size_t first = 0; first < neighbors.size(); ++first)
                for (size_t second = first + 1; second < neighbors.size(); ++second)
                {
                    auto &adjacent = graph[neighbors[first]];
                    if (std::find(adjacent.begin(), adjacent.end(), neighbors[second]) == adjacent.end())
                    {
                        adjacent.push_back(neighbors[second]);
                        graph[neighbors[second]].push_back(neighbors[first]);
                    }
                }
            for (int neighbor : neighbors)
            {
                if (degrees[neighbor] <= compression)
                    degree_bits[degrees[neighbor]].erase(neighbor);
                degrees[neighbor] = (int)graph[neighbor].size();
                if (degrees[neighbor] <= compression)
                    degree_bits[degrees[neighbor]].insert(neighbor);
            }
            graph[node].clear();
        }
        if (compress && (int)permutation.size() < size)
        {
            void *library = agent_cusolver_library();
            if (library)
            {
                auto create = (decltype(&cusolverSpCreate))dlsym(library, "cusolverSpCreate");
                auto destroy = (decltype(&cusolverSpDestroy))dlsym(library, "cusolverSpDestroy");
                auto metis = (decltype(&cusolverSpXcsrmetisndHost))dlsym(library, "cusolverSpXcsrmetisndHost");
                if (create && destroy && metis)
                {
                    cusolverSpHandle_t handle = nullptr;
                    cusparseMatDescr_t description = nullptr;
                    if (create(&handle) == CUSOLVER_STATUS_SUCCESS &&
                        cusparseCreateMatDescr(&description) == CUSPARSE_STATUS_SUCCESS)
                    {
                        Indices core_nodes, core_index(size, -1);
                        for (int node = 0; node < size; ++node)
                            if (!removed[node])
                            {
                                core_index[node] = (int)core_nodes.size();
                                core_nodes.push_back(node);
                            }
                        const int core_size = (int)core_nodes.size();
                        Indices graph_ptr(core_size + 1, 0), graph_columns;
                        for (int row = 0; row < core_size; ++row)
                        {
                            const int node = core_nodes[row];
                            Indices adjacent = graph[node];
                            adjacent.push_back(node);
                            for (int &neighbor : adjacent)
                                neighbor = core_index[neighbor];
                            std::sort(adjacent.begin(), adjacent.end());
                            graph_columns.insert(graph_columns.end(), adjacent.begin(), adjacent.end());
                            graph_ptr[row + 1] = (int)graph_columns.size();
                        }
                        Indices core_permutation(core_size);
                        cusolverStatus_t status = metis(handle, core_size, (int)graph_columns.size(), description,
                                graph_ptr.data(), graph_columns.data(), nullptr, core_permutation.data());
                        if (status == CUSOLVER_STATUS_SUCCESS)
                            for (int node : core_permutation)
                                permutation.push_back(core_nodes[node]);
                        if (verbose)
                            fprintf(stderr, "IPM core ordering: size=%d status=%d\n", core_size, (int)status);
                        cusparseDestroyMatDescr(description);
                    }
                    if (handle)
                        destroy(handle);
                }
            }
        }
        if (compress && (int)permutation.size() < size)
        {
            std::vector<HeapEntry> entries;
            for (int node = 0; node < size; ++node)
                if (!removed[node])
                    entries.emplace_back(degrees[node], node);
            heap = decltype(heap)(std::greater<HeapEntry>(), std::move(entries));
        }
        while ((int)permutation.size() < size)
        {
            const HeapEntry candidate = heap.top();
            heap.pop();
            const int node = candidate.second;
            if (removed[node] || candidate.first != degrees[node])
                continue;
            const int remaining = size - (int)permutation.size();
            neighbors.clear();
            const int stamp = (int)permutation.size();
            seen[node] = stamp;
            auto add_neighbor = [&](int neighbor) {
                if (!removed[neighbor] && seen[neighbor] != stamp)
                {
                    seen[neighbor] = stamp;
                    neighbors.push_back(neighbor);
                }
            };
            for (int neighbor : graph[node])
                add_neighbor(neighbor);
            for (int element : memberships[node])
                for (int neighbor : elements[element])
                    add_neighbor(neighbor);
            permutation.push_back(node);
            removed[node] = true;
            if ((int)neighbors.size() == remaining - 1)
            {
                for (int tail = 0; tail < size; ++tail)
                    if (!removed[tail])
                        permutation.push_back(tail);
                break;
            }
            std::sort(neighbors.begin(), neighbors.end());
            for (int element : memberships[node])
                elements[element].clear();
            elements[node] = neighbors;
            for (int neighbor : neighbors)
            {
                auto &adjacent = graph[neighbor];
                adjacent.erase(std::remove_if(adjacent.begin(), adjacent.end(), [&](int other) {
                    return removed[other] || seen[other] == stamp;
                }), adjacent.end());
                auto &incident = memberships[neighbor];
                incident.erase(std::remove_if(incident.begin(), incident.end(), [&](int element) {
                    return elements[element].empty();
                }), incident.end());
                incident.push_back(node);
                int degree = 0;
                ++degree_stamp;
                degree_seen[neighbor] = degree_stamp;
                for (int other : adjacent)
                    if (degree_seen[other] != degree_stamp)
                    {
                        degree_seen[other] = degree_stamp;
                        ++degree;
                    }
                for (int element : incident)
                {
                    for (int other : elements[element])
                        if (degree_seen[other] != degree_stamp)
                        {
                            degree_seen[other] = degree_stamp;
                            ++degree;
                        }
                    graph_work += elements[element].size();
                }
                degrees[neighbor] = degree;
                heap.emplace(degrees[neighbor], neighbor);
                graph_work += incident.size() + adjacent.size();
            }
            graph[node].clear();
            memberships[node].clear();
            if (graph_work > 3000000000LL || wall_time() - ordering_start > 10.0)
            {
                if (verbose)
                    fprintf(stderr, "IPM ordering limit: nodes=%zu work=%lld\n", permutation.size(), graph_work);
                return false;
            }
        }
        graph.clear();
        elements.clear();
        memberships.clear();
        inverse.resize(size);
        for (int node = 0; node < size; ++node)
            inverse[permutation[node]] = node;
        pointers.assign(size + 1, 0);
        for (int row = 0; row < num_rows; ++row)
            for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry)
            {
                const int mapped_row = inverse[columns + row];
                const int mapped_column = inverse[col_ind[entry]];
                ++pointers[std::max(mapped_row, mapped_column) + 1];
            }
        for (int node = 0; node < size; ++node)
        {
            ++pointers[node + 1];
            pointers[node + 1] += pointers[node];
        }
        indices.resize(pointers[size]);
        coefficients.assign(pointers[size], 0.0);
        values.resize(pointers[size]);
        Indices next = pointers;
        diagonal_positions.resize(size);
        for (int node = 0; node < size; ++node)
        {
            const int position = next[node]++;
            indices[position] = node;
            diagonal_positions[node] = position;
        }
        for (int row = 0; row < num_rows; ++row)
            for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry)
            {
                const int mapped_row = inverse[columns + row];
                const int mapped_column = inverse[col_ind[entry]];
                const int position = next[std::max(mapped_row, mapped_column)]++;
                indices[position] = std::min(mapped_row, mapped_column);
                coefficients[position] = matrix[entry];
            }
        parent.assign(size, -1);
        marks.assign(size, -1);
        counts.assign(size, 0);
        for (int column = 0; column < size; ++column)
        {
            marks[column] = column;
            for (int entry = pointers[column]; entry < pointers[column + 1]; ++entry)
            {
                int row = indices[entry];
                while (marks[row] != column)
                {
                    if (parent[row] < 0)
                        parent[row] = column;
                    ++counts[row];
                    marks[row] = column;
                    row = parent[row];
                }
            }
        }
        lower_pointers.resize(size + 1, 0);
        long long lower_nonzeros = 0;
        const long long fill_limit = 128000000;
        const double work_limit = 2e11;
        for (int node = 0; node < size; ++node)
        {
            lower_nonzeros += counts[node];
            work_estimate += (double)counts[node] * counts[node];
            if (lower_nonzeros > fill_limit || work_estimate > work_limit)
            {
                if (verbose)
                    fprintf(stderr, "IPM symbolic limit: fill=%lld work=%.3g\n", lower_nonzeros, work_estimate);
                return false;
            }
            lower_pointers[node + 1] = (int)lower_nonzeros;
        }
        lower_rows.resize(lower_nonzeros);
        lower_values.resize(lower_nonzeros);
        diagonal.resize(size);
        workspace.resize(size);
        pattern.resize(size);
        scaling.resize(size);
        if (verbose)
            fprintf(stderr, "IPM symbolic: size=%d fill=%lld work=%.3g time=%.3f\n",
                    size, lower_nonzeros, work_estimate, wall_time() - ordering_start);
        return true;
    }

    bool factor(const Vector &primal_diagonal, const Vector &dual_diagonal, double regularization)
    {
        if (dense_factor)
            return agent_dense_factor(dense_factor, primal_diagonal.data(), dual_diagonal.data(), regularization);
        each(size, [&](int node)
        {
            const int original = permutation[node];
            const double entry = original < columns ? primal_diagonal[original] + regularization :
                -dual_diagonal[original - columns] - regularization;
            scaling[node] = 1.0 / std::sqrt(std::max(std::abs(entry), 1.0));
            values[diagonal_positions[node]] = entry * scaling[node] * scaling[node];
        });
        each(size, [&](int column) {
            for (int entry = pointers[column]; entry < pointers[column + 1]; ++entry)
                if (indices[entry] != column)
                    values[entry] = coefficients[entry] * scaling[column] * scaling[indices[entry]];
        });
        if (super_factor)
            return agent_super_update(super_factor, values.data());
        if (gpu_refactor)
        {
            if (agent_refactor_update(gpu_refactor, values.data()))
                return true;
            agent_refactor_destroy(gpu_refactor);
            gpu_refactor = nullptr;
        }
        if (!refactor_attempted && work_estimate > 1e8)
        {
            std::fill(counts.begin(), counts.end(), 0);
            std::fill(marks.begin(), marks.end(), -1);
            std::fill(lower_values.begin(), lower_values.end(), 0.0);
            std::fill(diagonal.begin(), diagonal.end(), 1.0);
            for (int column = 0; column < size; ++column)
            {
                marks[column] = column;
                for (int entry = pointers[column]; entry < pointers[column + 1]; ++entry)
                {
                    int row = indices[entry];
                    while (marks[row] != column)
                    {
                        lower_rows[lower_pointers[row] + counts[row]++] = column;
                        marks[row] = column;
                        row = parent[row];
                    }
                }
            }
            refactor_attempted = true;
            super_factor = agent_super_create(size, pointers.data(), indices.data(), values.data(),
                lower_pointers.data(), lower_rows.data(), verbose_log);
            if (super_factor)
                return true;
            gpu_refactor = agent_refactor_create(size, pointers.data(), indices.data(), values.data(),
                lower_pointers.data(), lower_rows.data(), lower_values.data(), diagonal.data(), verbose_log);
            if (gpu_refactor)
                return true;
        }
        if (work_estimate > 1.2e10)
            return false;
        return numeric_factor();
    }

    bool numeric_factor()
    {
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(marks.begin(), marks.end(), -1);
        std::fill(workspace.begin(), workspace.end(), 0.0);
        for (int column = 0; column < size; ++column)
        {
            int top = size;
            marks[column] = column;
            for (int entry = pointers[column]; entry < pointers[column + 1]; ++entry)
            {
                int row = indices[entry];
                workspace[row] += values[entry];
                int length = 0;
                while (marks[row] != column)
                {
                    pattern[length++] = row;
                    marks[row] = column;
                    row = parent[row];
                }
                while (length)
                    pattern[--top] = pattern[--length];
            }
            double pivot = workspace[column];
            workspace[column] = 0.0;
            for (; top < size; ++top)
            {
                const int row = pattern[top];
                const double entry_value = workspace[row];
                workspace[row] = 0.0;
                const int end = lower_pointers[row] + counts[row];
                for (int entry = lower_pointers[row]; entry < end; ++entry)
                    workspace[lower_rows[entry]] -= lower_values[entry] * entry_value;
                const double multiplier = entry_value / diagonal[row];
                pivot -= multiplier * entry_value;
                lower_rows[end] = column;
                lower_values[end] = multiplier;
                ++counts[row];
            }
            const double sign = permutation[column] < columns ? 1.0 : -1.0;
            if (!std::isfinite(pivot))
                return false;
            if (sign * pivot < 1e-14)
                pivot = sign * 1e-14;
            diagonal[column] = pivot;
        }
        return true;
    }

    void solve(Vector &right_hand_side)
    {
        if (dense_factor)
        {
            if (!agent_dense_solve(dense_factor, right_hand_side.data()))
                std::fill(right_hand_side.begin(), right_hand_side.end(), std::numeric_limits<double>::quiet_NaN());
            return;
        }
        Vector &solution = solution_workspace;
        if ((int)solution.size() != size)
            solution.resize(size);
        each(size, [&](int node) {
            solution[node] = right_hand_side[permutation[node]] * scaling[node];
        });
        if (super_factor)
        {
            if (agent_super_solve(super_factor, solution.data()))
            {
                each(size, [&](int node) {
                    right_hand_side[permutation[node]] = solution[node] * scaling[node];
                });
                return;
            }
            agent_super_destroy(super_factor);
            super_factor = nullptr;
            gpu_refactor = agent_refactor_create(size, pointers.data(), indices.data(), values.data(),
                lower_pointers.data(), lower_rows.data(), lower_values.data(), diagonal.data(), verbose_log);
            if (!gpu_refactor && (work_estimate > 1.2e10 || !numeric_factor()))
            {
                std::fill(right_hand_side.begin(), right_hand_side.end(), std::numeric_limits<double>::quiet_NaN());
                return;
            }
            each(size, [&](int node) {
                solution[node] = right_hand_side[permutation[node]] * scaling[node];
            });
        }
        if (gpu_refactor)
        {
            if (agent_refactor_solve(gpu_refactor, solution.data()))
            {
                each(size, [&](int node) {
                    right_hand_side[permutation[node]] = solution[node] * scaling[node];
                });
                return;
            }
            agent_refactor_destroy(gpu_refactor);
            gpu_refactor = nullptr;
            if (work_estimate > 1.2e10 || !numeric_factor())
            {
                std::fill(right_hand_side.begin(), right_hand_side.end(), std::numeric_limits<double>::quiet_NaN());
                return;
            }
            each(size, [&](int node) {
                solution[node] = right_hand_side[permutation[node]] * scaling[node];
            });
        }
        for (int column = 0; column < size; ++column)
            for (int entry = lower_pointers[column]; entry < lower_pointers[column + 1]; ++entry)
                solution[lower_rows[entry]] -= lower_values[entry] * solution[column];
        for (int node = 0; node < size; ++node)
            solution[node] /= diagonal[node];
        for (int column = size - 1; column >= 0; --column)
            for (int entry = lower_pointers[column]; entry < lower_pointers[column + 1]; ++entry)
                solution[column] -= lower_values[entry] * solution[lower_rows[entry]];
        each(size, [&](int node) {
            right_hand_side[permutation[node]] = solution[node] * scaling[node];
        });
    }
};

struct BoundedVector {
    Vector value, lower, upper, lower_gap, upper_gap, lower_dual, upper_dual, gradient, diagonal;
    Vector direction, lower_direction, upper_direction;
    Vector affine, lower_affine, upper_affine;
    Vector right_hand_side, lower_rhs, upper_rhs;
    std::vector<unsigned char> fixed;
    AgentParallel &execution;

    BoundedVector(int size, AgentParallel &executor) : value(size), lower(size), upper(size), lower_gap(size), upper_gap(size), lower_dual(size),
        upper_dual(size), gradient(size), diagonal(size), direction(size), lower_direction(size),
        upper_direction(size), affine(size), lower_affine(size), upper_affine(size),
        right_hand_side(size), lower_rhs(size), upper_rhs(size), fixed(size), execution(executor) {}

    void initialize(double initial_distance = 1.0)
    {
        execution.each((int)value.size(), [&](int index)
        {
            fixed[index] = lower[index] == upper[index];
            if (fixed[index])
            {
                value[index] = lower[index];
                return;
            }
            if (std::isfinite(lower[index]) && std::isfinite(upper[index]))
                value[index] = 0.5 * (lower[index] + upper[index]);
            else if (std::isfinite(lower[index]))
                value[index] = lower[index] + initial_distance;
            else if (std::isfinite(upper[index]))
                value[index] = upper[index] - initial_distance;
            else
                value[index] = 0.0;
            lower_dual[index] = std::isfinite(lower[index]) ? 1.0 : 0.0;
            upper_dual[index] = std::isfinite(upper[index]) ? 1.0 : 0.0;
            lower_gap[index] = value[index] - lower[index];
            upper_gap[index] = upper[index] - value[index];
        });
    }

    double complementarity(int &count) const
    {
        std::array<double, 32> partials{};
        std::array<int, 32> counts{};
        execution.run((int)value.size(), [&](int begin, int end, int worker) {
            double local_total = 0.0;
            int local_count = 0;
            for (int index = begin; index < end; ++index)
            {
                if (fixed[index])
                    continue;
                if (std::isfinite(lower[index]))
                {
                    local_total += lower_gap[index] * lower_dual[index];
                    ++local_count;
                }
                if (std::isfinite(upper[index]))
                {
                    local_total += upper_gap[index] * upper_dual[index];
                    ++local_count;
                }
            }
            partials[worker] = local_total;
            counts[worker] = local_count;
        });
        double total = 0.0;
        for (int worker = 0; worker < execution.count(); ++worker)
        {
            total += partials[worker];
            count += counts[worker];
        }
        return total;
    }

    void prepare(double centering, bool correction)
    {
        execution.each((int)value.size(), [&](int index)
        {
            diagonal[index] = 0.0;
            right_hand_side[index] = -gradient[index];
            if (fixed[index])
                return;
            if (std::isfinite(lower[index]))
            {
                const double gap = std::max(lower_gap[index], 1e-100);
                lower_rhs[index] = centering - gap * lower_dual[index];
                if (correction)
                    lower_rhs[index] -= affine[index] * lower_affine[index];
                right_hand_side[index] += lower_rhs[index] / gap;
                diagonal[index] += lower_dual[index] / gap;
            }
            if (std::isfinite(upper[index]))
            {
                const double gap = std::max(upper_gap[index], 1e-100);
                upper_rhs[index] = centering - gap * upper_dual[index];
                if (correction)
                    upper_rhs[index] += affine[index] * upper_affine[index];
                right_hand_side[index] -= upper_rhs[index] / gap;
                diagonal[index] += upper_dual[index] / gap;
            }
        });
    }

    void finish_direction()
    {
        execution.each((int)value.size(), [&](int index)
        {
            if (fixed[index])
                return;
            if (std::isfinite(lower[index]))
                lower_direction[index] = (lower_rhs[index] - lower_dual[index] * direction[index]) /
                    std::max(lower_gap[index], 1e-100);
            if (std::isfinite(upper[index]))
                upper_direction[index] = (upper_rhs[index] + upper_dual[index] * direction[index]) /
                    std::max(upper_gap[index], 1e-100);
        });
    }

    void step_limit(double &primal_step, double &dual_step) const
    {
        std::array<double, 32> primal_limits, dual_limits;
        primal_limits.fill(primal_step);
        dual_limits.fill(dual_step);
        execution.run((int)value.size(), [&](int begin, int end, int worker) {
            double primal_limit = primal_limits[worker];
            double dual_limit = dual_limits[worker];
            for (int index = begin; index < end; ++index)
            {
                if (fixed[index])
                    continue;
                if (std::isfinite(lower[index]))
                {
                    if (direction[index] < 0.0)
                        primal_limit = std::min(primal_limit, -lower_gap[index] / direction[index]);
                    if (lower_direction[index] < 0.0)
                        dual_limit = std::min(dual_limit, -lower_dual[index] / lower_direction[index]);
                }
                if (std::isfinite(upper[index]))
                {
                    if (direction[index] > 0.0)
                        primal_limit = std::min(primal_limit, upper_gap[index] / direction[index]);
                    if (upper_direction[index] < 0.0)
                        dual_limit = std::min(dual_limit, -upper_dual[index] / upper_direction[index]);
                }
            }
            primal_limits[worker] = primal_limit;
            dual_limits[worker] = dual_limit;
        });
        for (int worker = 0; worker < execution.count(); ++worker)
        {
            primal_step = std::min(primal_step, primal_limits[worker]);
            dual_step = std::min(dual_step, dual_limits[worker]);
        }
    }

    double trial_complementarity(double primal_step, double dual_step) const
    {
        std::array<double, 32> partials{};
        execution.run((int)value.size(), [&](int begin, int end, int worker) {
            double local_total = 0.0;
            for (int index = begin; index < end; ++index)
            {
                if (fixed[index])
                    continue;
                if (std::isfinite(lower[index]))
                    local_total += (lower_gap[index] + primal_step * direction[index]) *
                        (lower_dual[index] + dual_step * lower_direction[index]);
                if (std::isfinite(upper[index]))
                    local_total += (upper_gap[index] - primal_step * direction[index]) *
                        (upper_dual[index] + dual_step * upper_direction[index]);
            }
            partials[worker] = local_total;
        });
        double total = 0.0;
        for (int worker = 0; worker < execution.count(); ++worker)
            total += partials[worker];
        return total;
    }

    void save_affine()
    {
        affine = direction;
        lower_affine = lower_direction;
        upper_affine = upper_direction;
    }

    void update(double primal_step, double dual_step)
    {
        execution.each((int)value.size(), [&](int index)
        {
            if (fixed[index])
                return;
            value[index] += primal_step * direction[index];
            lower_gap[index] += primal_step * direction[index];
            upper_gap[index] -= primal_step * direction[index];
            lower_dual[index] += dual_step * lower_direction[index];
            upper_dual[index] += dual_step * upper_direction[index];
        });
    }
};
}

struct CertificateWorkspace {
    Vector transpose;
    long double row_denominator, variable_denominator, objective_denominator;

    explicit CertificateWorkspace(const lp_problem_t *problem) : transpose(problem->num_variables)
    {
        long double row_norm = 0.0, variable_norm = 0.0, objective_norm = 0.0;
        for (int row = 0; row < problem->num_constraints; ++row)
        {
            const double lower = problem->constraint_lower_bound[row];
            const double upper = problem->constraint_upper_bound[row];
            if (std::isfinite(lower)) row_norm += (long double)lower * lower;
            if (std::isfinite(upper)) row_norm += (long double)upper * upper;
        }
        for (int column = 0; column < problem->num_variables; ++column)
        {
            const double lower = problem->variable_lower_bound[column];
            const double upper = problem->variable_upper_bound[column];
            const double objective = problem->objective_vector[column];
            if (std::isfinite(lower)) variable_norm += (long double)lower * lower;
            if (std::isfinite(upper)) variable_norm += (long double)upper * upper;
            objective_norm += (long double)objective * objective;
        }
        row_denominator = 1.0 + std::sqrt(row_norm);
        variable_denominator = 1.0 + std::sqrt(variable_norm);
        objective_denominator = 1.0 + std::sqrt(objective_norm);
    }
};

static double certify_cached(const lp_problem_t *problem, cupdlpx_result_t *result, CertificateWorkspace &workspace)
{
    const int columns = problem->num_variables;
    const int rows = problem->num_constraints;
    Vector &transpose = workspace.transpose;
    std::fill(transpose.begin(), transpose.end(), 0.0);
    long double primal_error = 0.0, variable_error = 0.0, stationarity = 0.0;
    long double primal_objective = problem->objective_constant;
    long double dual_objective = problem->objective_constant;
    for (int row = 0; row < rows; ++row)
    {
        const double lower = problem->constraint_lower_bound[row];
        const double upper = problem->constraint_upper_bound[row];
        double &dual = result->dual_solution[row];
        if (!std::isfinite(dual))
            return INFINITY;
        dual = cone_project(dual, lower, upper);
        double activity = 0.0;
        for (int entry = problem->constraint_matrix_row_pointers[row];
             entry < problem->constraint_matrix_row_pointers[row + 1]; ++entry)
        {
            const int column = problem->constraint_matrix_col_indices[entry];
            const double coefficient = problem->constraint_matrix_values[entry];
            activity += coefficient * result->primal_solution[column];
            transpose[column] += coefficient * dual;
        }
        if (!std::isfinite(activity))
            return INFINITY;
        const double violation = activity - interval_project(activity, lower, upper);
        primal_error += (long double)violation * violation;
        dual_objective += dual > 0.0 ? (long double)dual * lower :
            (dual < 0.0 ? (long double)dual * upper : 0.0);
    }
    for (int column = 0; column < columns; ++column)
    {
        const double lower = problem->variable_lower_bound[column];
        const double upper = problem->variable_upper_bound[column];
        const double value = result->primal_solution[column];
        const double objective = problem->objective_vector[column];
        if (!std::isfinite(value) || !std::isfinite(transpose[column]))
            return INFINITY;
        const double reduced = cone_project(objective - transpose[column], lower, upper);
        result->reduced_cost[column] = reduced;
        const double residual = objective - transpose[column] - reduced;
        stationarity += (long double)residual * residual;
        const double violation = value - interval_project(value, lower, upper);
        variable_error += (long double)violation * violation;
        primal_objective += (long double)objective * value;
        dual_objective += reduced > 0.0 ? (long double)reduced * lower :
            (reduced < 0.0 ? (long double)reduced * upper : 0.0);
    }
    result->relative_primal_residual = std::max((double)(std::sqrt(primal_error) / workspace.row_denominator),
        (double)(std::sqrt(variable_error) / workspace.variable_denominator));
    result->relative_dual_residual = (double)(std::sqrt(stationarity) / workspace.objective_denominator);
    result->primal_objective_value = (double)primal_objective;
    result->dual_objective_value = (double)dual_objective;
    result->relative_objective_gap = (double)(std::abs(primal_objective - dual_objective) /
        (1.0 + std::abs(primal_objective) + std::abs(dual_objective)));
    if (!std::isfinite(result->relative_primal_residual) || !std::isfinite(result->relative_dual_residual) ||
        !std::isfinite(result->relative_objective_gap))
        return INFINITY;
    return std::max(result->relative_primal_residual,
        std::max(result->relative_dual_residual, result->relative_objective_gap));
}

double agent_certify(const lp_problem_t *problem, cupdlpx_result_t *result)
{
    CertificateWorkspace workspace(problem);
    return certify_cached(problem, result, workspace);
}

cupdlpx_result_t *agent_ipm_solve(const lp_problem_t *problem, const pdhg_parameters_t *params,
    const lp_problem_t *original, const cupdlpx_presolve_info_t *presolve, bool *postsolved)
{
    *postsolved = false;
    const double start_time = wall_time();
    const int columns = problem->num_variables;
    const int rows = problem->num_constraints;
    const int nonzeros = problem->constraint_matrix_num_nonzeros;
    const bool dense_requested = agent_dense_candidate(columns, rows, nonzeros);
    if ((long long)columns + rows > 3000000 || nonzeros > (dense_requested ? 50000000 : 6000000))
        return nullptr;
    for (int column = 0; column < columns; ++column)
        if (problem->variable_lower_bound[column] == problem->variable_upper_bound[column])
            return nullptr;
    for (int row = 0; row < rows; ++row)
        if (!std::isfinite(problem->constraint_lower_bound[row]) &&
            !std::isfinite(problem->constraint_upper_bound[row]))
            return nullptr;
    const int *row_ptr = problem->constraint_matrix_row_pointers;
    const int *col_ind = problem->constraint_matrix_col_indices;
    Vector matrix(problem->constraint_matrix_values, problem->constraint_matrix_values + nonzeros);
    Vector row_scaling(rows, 1.0), column_scaling(columns, 1.0);
    Vector row_maximum(rows), column_maximum(columns);
    for (int iteration = 0; iteration < 10; ++iteration)
    {
        std::fill(row_maximum.begin(), row_maximum.end(), 0.0);
        std::fill(column_maximum.begin(), column_maximum.end(), 0.0);
        for (int row = 0; row < rows; ++row)
            for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry)
            {
                row_maximum[row] = std::max(row_maximum[row], std::abs(matrix[entry]));
                column_maximum[col_ind[entry]] = std::max(column_maximum[col_ind[entry]], std::abs(matrix[entry]));
            }
        for (int row = 0; row < rows; ++row)
        {
            row_maximum[row] = 1.0 / std::sqrt(std::max(row_maximum[row], 1e-8));
            row_scaling[row] *= row_maximum[row];
        }
        for (int column = 0; column < columns; ++column)
        {
            column_maximum[column] = 1.0 / std::sqrt(std::max(column_maximum[column], 1e-8));
            column_scaling[column] *= column_maximum[column];
        }
        for (int row = 0; row < rows; ++row)
            for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry)
                matrix[entry] *= row_maximum[row] * column_maximum[col_ind[entry]];
    }
    AgentParallel execution(columns + rows > 100000 ? 4 : 1);
    BoundedVector primal(columns, execution), slack(rows, execution);
    Vector objective(columns), dual(rows, 0.0), dual_direction(rows), residual(rows), dual_diagonal(rows);
    double bound_scale = 1.0, cost_scale = 1.0;
    for (int column = 0; column < columns; ++column)
    {
        primal.lower[column] = problem->variable_lower_bound[column] / column_scaling[column];
        primal.upper[column] = problem->variable_upper_bound[column] / column_scaling[column];
        objective[column] = problem->objective_vector[column] * column_scaling[column];
        cost_scale = std::max(cost_scale, std::abs(objective[column]));
        if (std::isfinite(primal.lower[column]))
            bound_scale = std::max(bound_scale, std::abs(primal.lower[column]));
        if (std::isfinite(primal.upper[column]))
            bound_scale = std::max(bound_scale, std::abs(primal.upper[column]));
    }
    for (int row = 0; row < rows; ++row)
    {
        slack.lower[row] = problem->constraint_lower_bound[row] * row_scaling[row];
        slack.upper[row] = problem->constraint_upper_bound[row] * row_scaling[row];
        if (std::isfinite(slack.lower[row]))
            bound_scale = std::max(bound_scale, std::abs(slack.lower[row]));
        if (std::isfinite(slack.upper[row]))
            bound_scale = std::max(bound_scale, std::abs(slack.upper[row]));
    }
    for (int column = 0; column < columns; ++column)
    {
        primal.lower[column] /= bound_scale;
        primal.upper[column] /= bound_scale;
        objective[column] /= cost_scale;
    }
    for (int row = 0; row < rows; ++row)
    {
        slack.lower[row] /= bound_scale;
        slack.upper[row] /= bound_scale;
    }
    const double initial_distance = dense_requested ? 0.1 : 1.0;
    primal.initialize(initial_distance);
    slack.initialize(initial_distance);
    SparseFactor factor;
    if (!factor.initialize(columns, rows, row_ptr, col_ind, matrix, params->verbose))
        return nullptr;
    factor.execution = &execution;
    cupdlpx_result_t *result = (cupdlpx_result_t *)calloc(1, sizeof(cupdlpx_result_t));
    result->num_variables = columns;
    result->num_constraints = rows;
    result->num_nonzeros = nonzeros;
    result->primal_solution = (double *)malloc(columns * sizeof(double));
    result->dual_solution = (double *)malloc(rows * sizeof(double));
    result->reduced_cost = (double *)malloc(columns * sizeof(double));
    const double target = 0.5 * std::min(params->termination_criteria.eps_optimal_relative,
        params->termination_criteria.eps_feasible_relative);
    const double time_limit = std::min(params->termination_criteria.time_sec_limit, 40.0);
    const double stop_time = start_time + time_limit;
    double error = INFINITY;
    double previous_error = INFINITY;
    int stagnant_iterations = 0;
    bool success = false;
    double regularization = factor.work_estimate > 1e8 ? 1e-8 : 1e-7;
    double best_error = INFINITY;
    Vector best_primal(columns), best_dual(rows);
    Vector system_rhs(columns + rows), saved_rhs(columns + rows), correction(columns + rows);
    CertificateWorkspace certificate_workspace(problem);
    // Check the unscaled solution before each predictor-corrector step.
    // Both directions and their refinement solves reuse the same factor.
    for (int iteration = 0; iteration < 120; ++iteration)
    {
        for (int column = 0; column < columns; ++column)
            result->primal_solution[column] = primal.value[column] * column_scaling[column] * bound_scale;
        for (int row = 0; row < rows; ++row)
            result->dual_solution[row] = dual[row] * row_scaling[row] * cost_scale;
        error = certify_cached(problem, result, certificate_workspace);
        stagnant_iterations = std::isfinite(error) && error >= 0.8 * previous_error ?
            stagnant_iterations + 1 : 0;
        previous_error = error;
        if (std::isfinite(error) && error < best_error)
        {
            best_error = error;
            std::copy(result->primal_solution, result->primal_solution + columns, best_primal.begin());
            std::copy(result->dual_solution, result->dual_solution + rows, best_dual.begin());
        }
        result->total_count = iteration;
        int complementarity_count = 0;
        double complementarity = primal.complementarity(complementarity_count);
        complementarity += slack.complementarity(complementarity_count);
        const double mean_complementarity = complementarity / std::max(1, complementarity_count);
        if (params->verbose)
            fprintf(stderr, "IPM %d %.3f err=%.3g pr=%.3g du=%.3g gap=%.3g mu=%.3g\n", iteration,
                wall_time() - start_time, error, result->relative_primal_residual,
                result->relative_dual_residual, result->relative_objective_gap, mean_complementarity);
        if (std::isfinite(error) && error <= target)
        {
            if (presolve)
            {
                cupdlpx_result_t expanded = *result;
                expanded.primal_solution = (double *)malloc(columns * sizeof(double));
                expanded.dual_solution = (double *)malloc(rows * sizeof(double));
                expanded.reduced_cost = (double *)malloc(columns * sizeof(double));
                memcpy(expanded.primal_solution, result->primal_solution, columns * sizeof(double));
                memcpy(expanded.dual_solution, result->dual_solution, rows * sizeof(double));
                memcpy(expanded.reduced_cost, result->reduced_cost, columns * sizeof(double));
                pslp_postsolve(presolve, &expanded, original);
                expanded.num_variables = original->num_variables;
                expanded.num_constraints = original->num_constraints;
                expanded.num_nonzeros = original->constraint_matrix_num_nonzeros;
                double original_error = agent_certify(original, &expanded);
                if (params->verbose)
                    fprintf(stderr, "IPM original certificate %.3g\n", original_error);
                if (original_error <= target)
                {
                    free(result->primal_solution);
                    free(result->dual_solution);
                    free(result->reduced_cost);
                    *result = expanded;
                    *postsolved = true;
                    success = true;
                    break;
                }
                free(expanded.primal_solution);
                free(expanded.dual_solution);
                free(expanded.reduced_cost);
            }
            else
            {
                success = true;
                break;
            }
        }
        if (wall_time() >= stop_time || !std::isfinite(error) || !std::isfinite(complementarity))
            break;
        for (int column = 0; column < columns; ++column)
            primal.gradient[column] = objective[column] - primal.lower_dual[column] + primal.upper_dual[column];
        for (int row = 0; row < rows; ++row)
        {
            double activity = 0.0;
            for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry)
            {
                activity += matrix[entry] * primal.value[col_ind[entry]];
                primal.gradient[col_ind[entry]] -= matrix[entry] * dual[row];
            }
            residual[row] = activity - slack.value[row];
            slack.gradient[row] = dual[row] - slack.lower_dual[row] + slack.upper_dual[row];
        }
        primal.prepare(0.0, false);
        slack.prepare(0.0, false);
        for (int row = 0; row < rows; ++row)
            dual_diagonal[row] = slack.fixed[row] ? 0.0 : 1.0 / std::max(slack.diagonal[row], 1e-30);
        bool factored = false;
        for (int attempt = 0; attempt < 5 && !factored && wall_time() < stop_time; ++attempt)
        {
            factored = factor.factor(primal.diagonal, dual_diagonal, regularization);
            if (!factored)
                regularization *= 10.0;
        }
        if (!factored)
        {
            if (params->verbose)
                fprintf(stderr, "IPM factor failed\n");
            break;
        }
        auto newton_solve = [&]() {
            for (int column = 0; column < columns; ++column)
                system_rhs[column] = primal.right_hand_side[column];
            for (int row = 0; row < rows; ++row)
                system_rhs[columns + row] = -residual[row] +
                    dual_diagonal[row] * slack.right_hand_side[row];
            saved_rhs = system_rhs;
            factor.solve(system_rhs);
            const int refinement_limit = 5;
            const double floor = stagnant_iterations >= 2 ? 1e-12 :
                std::max(1e-12, std::min(1e-9, 0.1 * target));
            const double linear_tolerance = std::max(floor, std::min(1e-5, 0.01 * mean_complementarity));
            for (int refinement = 0; refinement < refinement_limit; ++refinement)
            {
                for (int column = 0; column < columns; ++column)
                    correction[column] = saved_rhs[column] - primal.diagonal[column] * system_rhs[column];
                for (int row = 0; row < rows; ++row)
                {
                    correction[columns + row] = saved_rhs[columns + row] +
                        dual_diagonal[row] * system_rhs[columns + row];
                    for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry)
                    {
                        correction[columns + row] -= matrix[entry] * system_rhs[col_ind[entry]];
                        correction[col_ind[entry]] -= matrix[entry] * system_rhs[columns + row];
                    }
                }
                double norm = 0.0, rhs_norm = 0.0;
                for (size_t index = 0; index < correction.size(); ++index)
                {
                    if (!std::isfinite(correction[index]))
                        return false;
                    norm = std::max(norm, std::abs(correction[index]));
                    rhs_norm = std::max(rhs_norm, std::abs(saved_rhs[index]));
                }
                if (norm < linear_tolerance * (1.0 + rhs_norm))
                    break;
                factor.solve(correction);
                if (wall_time() >= stop_time)
                    return false;
                for (size_t index = 0; index < correction.size(); ++index)
                    system_rhs[index] += correction[index];
            }
            for (int column = 0; column < columns; ++column)
                primal.direction[column] = system_rhs[column];
            for (int row = 0; row < rows; ++row)
            {
                dual_direction[row] = -system_rhs[columns + row];
                slack.direction[row] = dual_diagonal[row] *
                    (slack.right_hand_side[row] - dual_direction[row]);
            }
            primal.finish_direction();
            slack.finish_direction();
            return wall_time() < stop_time;
        };
        if (!newton_solve())
            break;
        double primal_step = 1.0, dual_step = 1.0;
        primal.step_limit(primal_step, dual_step);
        slack.step_limit(primal_step, dual_step);
        double trial = primal.trial_complementarity(primal_step, dual_step) +
            slack.trial_complementarity(primal_step, dual_step);
        double centering = std::pow(std::max(0.0, trial) / std::max(complementarity, 1e-100), 3.0);
        centering = std::min(1.0, centering) * mean_complementarity;
        primal.save_affine();
        slack.save_affine();
        primal.prepare(centering, true);
        slack.prepare(centering, true);
        if (!newton_solve())
            break;
        primal_step = 1e30;
        dual_step = 1e30;
        primal.step_limit(primal_step, dual_step);
        slack.step_limit(primal_step, dual_step);
        primal_step = std::min(1.0, 0.995 * primal_step);
        dual_step = std::min(1.0, 0.995 * dual_step);
        if (params->verbose)
            fprintf(stderr, "IPM steps %.3g %.3g\n", primal_step, dual_step);
        if (!std::isfinite(primal_step) || !std::isfinite(dual_step) ||
            std::min(primal_step, dual_step) < 1e-15)
            break;
        primal.update(primal_step, dual_step);
        slack.update(primal_step, dual_step);
        for (int row = 0; row < rows; ++row)
            dual[row] += dual_step * dual_direction[row];
    }
    result->cumulative_time_sec = wall_time() - start_time;
    result->termination_reason = success ? TERMINATION_REASON_OPTIMAL : TERMINATION_REASON_ITERATION_LIMIT;
    if (!success && !std::isfinite(best_error))
    {
        // There is no finite point for postsolve or a PDHG warm start.
        free(result->primal_solution);
        free(result->dual_solution);
        free(result->reduced_cost);
        free(result);
        return nullptr;
    }
    if (!success)
    {
        std::copy(best_primal.begin(), best_primal.end(), result->primal_solution);
        std::copy(best_dual.begin(), best_dual.end(), result->dual_solution);
        agent_certify(problem, result);
    }
    return result;
}
