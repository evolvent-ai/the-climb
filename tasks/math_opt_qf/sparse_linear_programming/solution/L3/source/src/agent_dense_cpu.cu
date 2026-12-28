#include "agent_dense_cpu.h"
#include "agent_dense_kernels.h"
#include "agent_parallel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct AgentDenseCpu {
    int rows, columns, leading_dimension;
    AgentParallel execution;
    std::vector<int> row_pointers, column_indices, column_pointers, row_indices;
    std::vector<double> matrix, transpose, storage, inverse, scale, dual;

    AgentDenseCpu(int num_columns, int num_rows) : rows(num_rows), columns(num_columns),
        leading_dimension((num_rows + 7) / 8 * 8),
        execution(num_rows >= 128 ? 4 : 1), inverse(num_columns), scale(num_rows), dual(num_rows)
    {
        storage.resize((size_t)leading_dimension * rows * execution.count());
    }
};

AgentDenseCpu *agent_dense_cpu_create(int columns, int rows, const int *row_pointers,
    const int *column_indices, const double *matrix, bool verbose)
{
    const int nonzeros = row_pointers[rows];
    if (rows > 768 || nonzeros > 2000000)
        return nullptr;
    std::vector<int> pointers((size_t)columns + 1, 0);
    for (int entry = 0; entry < nonzeros; ++entry)
        ++pointers[column_indices[entry] + 1];
    long long outer_work = 0;
    for (int column = 0; column < columns; ++column)
    {
        outer_work += (long long)pointers[column + 1] * pointers[column + 1];
        pointers[column + 1] += pointers[column];
    }
    if (outer_work > 20000000)
        return nullptr;
    AgentDenseCpu *factor = new AgentDenseCpu(columns, rows);
    factor->row_pointers.assign(row_pointers, row_pointers + rows + 1);
    factor->column_indices.assign(column_indices, column_indices + nonzeros);
    factor->matrix.assign(matrix, matrix + nonzeros);
    factor->column_pointers = pointers;
    factor->row_indices.resize(nonzeros);
    factor->transpose.resize(nonzeros);
    for (int row = 0; row < rows; ++row)
        for (int entry = row_pointers[row]; entry < row_pointers[row + 1]; ++entry)
        {
            const int position = pointers[column_indices[entry]]++;
            factor->row_indices[position] = row;
            factor->transpose[position] = matrix[entry];
        }
    if (verbose)
        fprintf(stderr, "IPM CPU dense Schur: rows=%d columns=%d nnz=%d work=%lld threads=%d\n",
            rows, columns, nonzeros, outer_work, factor->execution.count());
    return factor;
}

void agent_dense_cpu_destroy(AgentDenseCpu *factor)
{
    delete factor;
}

bool agent_dense_cpu_factor(AgentDenseCpu *factor, const double *primal_diagonal,
    const double *dual_diagonal, double regularization)
{
    const int rows = factor->rows;
    const int stride = factor->leading_dimension;
    const size_t matrix_size = (size_t)stride * rows;
    double *normal = factor->storage.data();
    factor->execution.run(factor->columns, [&](int begin, int end, int worker) {
        double *local = normal + matrix_size * worker;
        std::fill(local, local + matrix_size, 0.0);
        for (int column = begin; column < end; ++column)
        {
            const double weight = 1.0 / (primal_diagonal[column] + regularization);
            factor->inverse[column] = weight;
            const int start = factor->column_pointers[column];
            const int finish = factor->column_pointers[column + 1];
            for (int first = start; first < finish; ++first)
            {
                const int row = factor->row_indices[first];
                const double coefficient = factor->transpose[first] * weight;
                for (int second = start; second <= first; ++second)
                {
                    const int other = factor->row_indices[second];
                    double contribution = coefficient * factor->transpose[second];
                    if (row == other && first != second)
                        contribution *= 2.0;
                    local[row + (size_t)other * stride] += contribution;
                }
            }
        }
    }, 1);
    factor->execution.run(rows, [&](int begin, int end, int) {
        for (int column = begin; column < end; ++column)
        {
            for (int row = column; row < rows; ++row)
            {
                const size_t index = row + (size_t)column * stride;
                double value = normal[index];
                for (int worker = 1; worker < factor->execution.count(); ++worker)
                    value += normal[index + matrix_size * worker];
                normal[index] = value + (row == column ? dual_diagonal[row] + regularization : 0.0);
            }
            factor->scale[column] = 1.0 / std::sqrt(std::max(normal[column + (size_t)column * stride], 1e-100));
        }
    }, 1);
    factor->execution.run(rows, [&](int begin, int end, int) {
        for (int column = begin; column < end; ++column)
            for (int row = column; row < rows; ++row)
                normal[row + (size_t)column * stride] *= factor->scale[row] * factor->scale[column];
    }, 1);
    const int block_size = 32;
    for (int first = 0; first < rows; first += block_size)
    {
        const int finish = std::min(first + block_size, rows);
        for (int pivot = first; pivot < finish; ++pivot)
        {
            double *panel = normal + (size_t)pivot * stride;
            if (!(panel[pivot] > 0.0) || !std::isfinite(panel[pivot]))
                return false;
            panel[pivot] = std::sqrt(panel[pivot]);
            const double reciprocal = 1.0 / panel[pivot];
            for (int row = pivot + 1; row < rows; ++row)
                panel[row] *= reciprocal;
            for (int column = pivot + 1; column < finish; ++column)
            {
                double *target = normal + (size_t)column * stride;
                const double multiplier = panel[column];
                for (int row = column; row < rows; ++row)
                    target[row] -= panel[row] * multiplier;
            }
        }
        factor->execution.run(rows - finish, [&](int begin, int end, int) {
            agent_dense_schur_update(normal, stride, rows, first, finish, finish + begin, finish + end);
        }, 1);
    }
    return true;
}

bool agent_dense_cpu_solve(AgentDenseCpu *factor, double *right_hand_side)
{
    const int rows = factor->rows;
    const int columns = factor->columns;
    const int stride = factor->leading_dimension;
    const double *normal = factor->storage.data();
    double *dual = factor->dual.data();
    factor->execution.run(rows, [&](int begin, int end, int) {
        for (int row = begin; row < end; ++row)
        {
            double product = 0.0;
            for (int entry = factor->row_pointers[row]; entry < factor->row_pointers[row + 1]; ++entry)
            {
                const int column = factor->column_indices[entry];
                product += factor->matrix[entry] * factor->inverse[column] * right_hand_side[column];
            }
            dual[row] = (product - right_hand_side[columns + row]) * factor->scale[row];
        }
    }, 1);
    for (int column = 0; column < rows; ++column)
    {
        const double *panel = normal + (size_t)column * stride;
        dual[column] /= panel[column];
        const double value = dual[column];
        for (int row = column + 1; row < rows; ++row)
            dual[row] -= panel[row] * value;
    }
    for (int column = rows - 1; column >= 0; --column)
    {
        const double *panel = normal + (size_t)column * stride;
        double value = dual[column];
        for (int row = column + 1; row < rows; ++row)
            value -= panel[row] * dual[row];
        dual[column] = value / panel[column];
    }
    for (int row = 0; row < rows; ++row)
        dual[row] *= factor->scale[row];
    factor->execution.each(columns, [&](int column) {
        double product = 0.0;
        for (int entry = factor->column_pointers[column]; entry < factor->column_pointers[column + 1]; ++entry)
            product += factor->transpose[entry] * dual[factor->row_indices[entry]];
        right_hand_side[column] = factor->inverse[column] * (right_hand_side[column] - product);
    });
    std::copy(dual, dual + rows, right_hand_side + columns);
    for (int index = 0; index < columns + rows; ++index)
        if (!std::isfinite(right_hand_side[index]))
            return false;
    return true;
}
