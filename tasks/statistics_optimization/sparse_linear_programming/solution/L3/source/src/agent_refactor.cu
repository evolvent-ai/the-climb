#include "agent_refactor.h"
#include <cuda_runtime.h>
#include <cusolverRf.h>
#include "agent_cusolver.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

struct AgentRefactor {
    int size = 0;
    bool verbose = false;
    cusolverRfHandle_t handle = nullptr;
    std::vector<int> matrix_pointers, matrix_columns, source_map;
    std::vector<double> matrix_values;
    int *device_pointers = nullptr;
    int *device_columns = nullptr;
    int *device_permutation = nullptr;
    double *device_values = nullptr;
    double *device_rhs = nullptr;
    double *device_work = nullptr;
    decltype(&cusolverRfCreate) create = nullptr;
    decltype(&cusolverRfDestroy) destroy = nullptr;
    decltype(&cusolverRfSetupHost) setup = nullptr;
    decltype(&cusolverRfSetMatrixFormat) set_format = nullptr;
    decltype(&cusolverRfSetAlgs) set_algorithms = nullptr;
    decltype(&cusolverRfSetNumericProperties) set_numeric = nullptr;
    decltype(&cusolverRfSetResetValuesFastMode) set_fast = nullptr;
    decltype(&cusolverRfResetValues) reset = nullptr;
    decltype(&cusolverRfAnalyze) analyze = nullptr;
    decltype(&cusolverRfRefactor) refactor = nullptr;
    decltype(&cusolverRfSolve) solve = nullptr;

    ~AgentRefactor()
    {
        if (handle && destroy)
            destroy(handle);
        if (device_pointers) cudaFree(device_pointers);
        if (device_columns) cudaFree(device_columns);
        if (device_permutation) cudaFree(device_permutation);
        if (device_values) cudaFree(device_values);
        if (device_rhs) cudaFree(device_rhs);
        if (device_work) cudaFree(device_work);
    }

    bool check(cusolverStatus_t status, const char *operation)
    {
        if (status == CUSOLVER_STATUS_SUCCESS)
            return true;
        if (verbose)
            fprintf(stderr, "RF %s failed: %d\n", operation, (int)status);
        return false;
    }
};

void agent_refactor_destroy(AgentRefactor *factor)
{
    delete factor;
}

AgentRefactor *agent_refactor_create(int size, const int *matrix_pointers, const int *matrix_rows,
    const double *matrix_values, const int *lower_pointers, const int *lower_rows,
    const double *lower_values, const double *diagonal, bool verbose)
{
    void *library = agent_cusolver_library();
    if (!library)
        return nullptr;
    AgentRefactor *factor = new AgentRefactor;
    factor->size = size;
    factor->verbose = verbose;
#define LOAD_RF(member, name) factor->member = (decltype(factor->member))dlsym(library, name)
    LOAD_RF(create, "cusolverRfCreate");
    LOAD_RF(destroy, "cusolverRfDestroy");
    LOAD_RF(setup, "cusolverRfSetupHost");
    LOAD_RF(set_format, "cusolverRfSetMatrixFormat");
    LOAD_RF(set_algorithms, "cusolverRfSetAlgs");
    LOAD_RF(set_numeric, "cusolverRfSetNumericProperties");
    LOAD_RF(set_fast, "cusolverRfSetResetValuesFastMode");
    LOAD_RF(reset, "cusolverRfResetValues");
    LOAD_RF(analyze, "cusolverRfAnalyze");
    LOAD_RF(refactor, "cusolverRfRefactor");
    LOAD_RF(solve, "cusolverRfSolve");
#undef LOAD_RF
    if (!factor->create || !factor->destroy || !factor->setup || !factor->set_format ||
        !factor->set_algorithms || !factor->set_numeric || !factor->set_fast || !factor->reset ||
        !factor->analyze || !factor->refactor || !factor->solve)
    {
        delete factor;
        return nullptr;
    }
    auto fail = [&]() -> AgentRefactor * { delete factor; return nullptr; };
    if (!factor->check(factor->create(&factor->handle), "create"))
        return fail();
    if (!factor->check(factor->set_format(factor->handle, CUSOLVERRF_MATRIX_FORMAT_CSR,
        CUSOLVERRF_UNIT_DIAGONAL_STORED_L), "format"))
        return fail();
    const int algorithm = 0;
    const int solve_algorithm = 1;
    if (!factor->check(factor->set_algorithms(factor->handle, (cusolverRfFactorization_t)algorithm,
        (cusolverRfTriangularSolve_t)solve_algorithm), "algorithms"))
        return fail();
    factor->set_numeric(factor->handle, 1e-16, 1e-16);
    factor->set_fast(factor->handle, CUSOLVERRF_RESET_VALUES_FAST_MODE_ON);

    factor->matrix_pointers.assign(size + 1, 0);
    for (int column = 0; column < size; ++column)
        for (int entry = matrix_pointers[column]; entry < matrix_pointers[column + 1]; ++entry)
        {
            ++factor->matrix_pointers[column + 1];
            if (matrix_rows[entry] != column)
                ++factor->matrix_pointers[matrix_rows[entry] + 1];
        }
    for (int row = 0; row < size; ++row)
        factor->matrix_pointers[row + 1] += factor->matrix_pointers[row];
    const int nonzeros = factor->matrix_pointers[size];
    struct Entry { int column; int source; };
    std::vector<Entry> entries(nonzeros);
    std::vector<int> next = factor->matrix_pointers;
    for (int column = 0; column < size; ++column)
        for (int entry = matrix_pointers[column]; entry < matrix_pointers[column + 1]; ++entry)
        {
            const int row = matrix_rows[entry];
            entries[next[column]++] = Entry{row, entry};
            if (row != column)
                entries[next[row]++] = Entry{column, entry};
        }
    factor->matrix_columns.resize(nonzeros);
    factor->source_map.resize(nonzeros);
    factor->matrix_values.resize(nonzeros);
    for (int row = 0; row < size; ++row)
    {
        std::sort(entries.begin() + factor->matrix_pointers[row],
            entries.begin() + factor->matrix_pointers[row + 1],
            [](const Entry &first, const Entry &second) { return first.column < second.column; });
        for (int entry = factor->matrix_pointers[row]; entry < factor->matrix_pointers[row + 1]; ++entry)
        {
            factor->matrix_columns[entry] = entries[entry].column;
            factor->source_map[entry] = entries[entry].source;
            factor->matrix_values[entry] = matrix_values[entries[entry].source];
        }
    }
    const int factor_nonzeros = lower_pointers[size] + size;
    std::vector<int> lower_ptr(size + 1, 0), lower_col(factor_nonzeros);
    std::vector<double> lower_val(factor_nonzeros);
    std::vector<int> upper_ptr(size + 1), upper_col(factor_nonzeros);
    std::vector<double> upper_val(factor_nonzeros);
    for (int entry = 0; entry < lower_pointers[size]; ++entry)
        ++lower_ptr[lower_rows[entry] + 1];
    for (int row = 0; row < size; ++row)
        lower_ptr[row + 1] += lower_ptr[row] + 1;
    next = lower_ptr;
    for (int column = 0; column < size; ++column)
    {
        upper_ptr[column] = lower_pointers[column] + column;
        upper_col[upper_ptr[column]] = column;
        upper_val[upper_ptr[column]] = diagonal[column];
        for (int entry = lower_pointers[column]; entry < lower_pointers[column + 1]; ++entry)
        {
            const int row = lower_rows[entry];
            const int position = next[row]++;
            lower_col[position] = column;
            lower_val[position] = lower_values[entry];
            const int upper_position = entry + column + 1;
            upper_col[upper_position] = row;
            upper_val[upper_position] = lower_values[entry] * diagonal[column];
        }
    }
    upper_ptr[size] = factor_nonzeros;
    for (int row = 0; row < size; ++row)
    {
        const int position = next[row]++;
        lower_col[position] = row;
        lower_val[position] = 1.0;
    }
    std::vector<int> identity(size);
    std::iota(identity.begin(), identity.end(), 0);
    if (!factor->check(factor->setup(size, nonzeros, factor->matrix_pointers.data(),
        factor->matrix_columns.data(), factor->matrix_values.data(), factor_nonzeros,
        lower_ptr.data(), lower_col.data(), lower_val.data(), factor_nonzeros,
        upper_ptr.data(), upper_col.data(), upper_val.data(), identity.data(), identity.data(),
        factor->handle), "setup"))
        return fail();
    if (!factor->check(factor->analyze(factor->handle), "analyze"))
        return fail();
    if (cudaMalloc(&factor->device_pointers, (size + 1) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&factor->device_columns, nonzeros * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&factor->device_values, nonzeros * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->device_permutation, size * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&factor->device_rhs, size * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&factor->device_work, size * sizeof(double)) != cudaSuccess)
        return fail();
    cudaMemcpy(factor->device_pointers, factor->matrix_pointers.data(), (size + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(factor->device_columns, factor->matrix_columns.data(), nonzeros * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(factor->device_permutation, identity.data(), size * sizeof(int), cudaMemcpyHostToDevice);
    if (!agent_refactor_update(factor, matrix_values))
        return fail();
    if (verbose)
        fprintf(stderr, "RF initialized: n=%d nnz=%d factors=%d algorithm=%d\n", size, nonzeros, factor_nonzeros, algorithm);
    return factor;
}

bool agent_refactor_update(AgentRefactor *factor, const double *matrix_values)
{
    for (size_t entry = 0; entry < factor->matrix_values.size(); ++entry)
        factor->matrix_values[entry] = matrix_values[factor->source_map[entry]];
    if (cudaMemcpy(factor->device_values, factor->matrix_values.data(),
        factor->matrix_values.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    bool success = factor->check(factor->reset(factor->size, (int)factor->matrix_values.size(),
        factor->device_pointers, factor->device_columns, factor->device_values,
        factor->device_permutation, factor->device_permutation, factor->handle), "reset") &&
        factor->check(factor->refactor(factor->handle), "refactor");
    return success;
}

bool agent_refactor_solve(AgentRefactor *factor, double *right_hand_side)
{
    if (cudaMemcpy(factor->device_rhs, right_hand_side, factor->size * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (!factor->check(factor->solve(factor->handle, factor->device_permutation,
        factor->device_permutation, 1, factor->device_work, factor->size, factor->device_rhs, factor->size), "solve"))
        return false;
    if (cudaMemcpy(right_hand_side, factor->device_rhs, factor->size * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (int index = 0; index < factor->size; ++index)
        if (!std::isfinite(right_hand_side[index]))
            return false;
    return true;
}
