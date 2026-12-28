/* Fixed binary adapter for the cuPDLPx hidden-LP task. */
#include "cupdlpx.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Versioned LP transport; numerical coefficients and seed derivations are independent of the header.
static const unsigned char INPUT_MAGIC[8] = {'L', 'P', 'I', 'N', '0', '0', '1', '\0'};
static const unsigned char OUTPUT_MAGIC[8] = {'L', 'P', 'O', 'U', '0', '0', '1', '\0'};

static int read_exact(FILE *stream, void *destination, size_t size, size_t count) {
    return fread(destination, size, count, stream) == count;
}

static int write_exact(FILE *stream, const void *source, size_t size, size_t count) {
    return fwrite(source, size, count, stream) == count;
}

static void *checked_array(uint64_t count, size_t element_size) {
    if (count > SIZE_MAX / element_size) {
        return NULL;
    }
    return calloc((size_t)count, element_size);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        return 64;
    }
    FILE *input = fopen(argv[1], "rb");
    if (input == NULL) {
        return 65;
    }
    unsigned char magic[8];
    uint32_t version = 0;
    uint32_t reserved = 0;
    uint64_t m64 = 0;
    uint64_t n64 = 0;
    uint64_t nnz64 = 0;
    uint64_t algorithm_seed = 0;
    double target = 0.0;
    double wall_cap = 0.0;
    int header_ok = read_exact(input, magic, 1, sizeof(magic)) &&
                    read_exact(input, &version, sizeof(version), 1) &&
                    read_exact(input, &reserved, sizeof(reserved), 1) &&
                    read_exact(input, &m64, sizeof(m64), 1) &&
                    read_exact(input, &n64, sizeof(n64), 1) &&
                    read_exact(input, &nnz64, sizeof(nnz64), 1) &&
                    read_exact(input, &target, sizeof(target), 1) &&
                    read_exact(input, &wall_cap, sizeof(wall_cap), 1) &&
                    read_exact(input, &algorithm_seed, sizeof(algorithm_seed), 1);
    (void)reserved;
    (void)algorithm_seed;
    if (!header_ok || memcmp(magic, INPUT_MAGIC, sizeof(magic)) != 0 || version != 1 ||
        m64 == 0 || n64 == 0 || m64 > INT32_MAX || n64 > INT32_MAX ||
        nnz64 > INT32_MAX || !isfinite(target) || target <= 0.0 ||
        !isfinite(wall_cap) || wall_cap <= 6.0) {
        fclose(input);
        return 66;
    }
    int m = (int)m64;
    int n = (int)n64;
    int nnz = (int)nnz64;
    int *row_ptr = checked_array(m64 + 1, sizeof(*row_ptr));
    int *col_ind = checked_array(nnz64, sizeof(*col_ind));
    double *values = checked_array(nnz64, sizeof(*values));
    double *objective = checked_array(n64, sizeof(*objective));
    double *constraint_lower = checked_array(m64, sizeof(*constraint_lower));
    double *constraint_upper = checked_array(m64, sizeof(*constraint_upper));
    double *variable_lower = checked_array(n64, sizeof(*variable_lower));
    double *variable_upper = checked_array(n64, sizeof(*variable_upper));
    if (row_ptr == NULL || col_ind == NULL || values == NULL || objective == NULL ||
        constraint_lower == NULL || constraint_upper == NULL ||
        variable_lower == NULL || variable_upper == NULL) {
        fclose(input);
        return 67;
    }
    int body_ok = read_exact(input, row_ptr, sizeof(*row_ptr), (size_t)m + 1) &&
                  read_exact(input, col_ind, sizeof(*col_ind), (size_t)nnz) &&
                  read_exact(input, values, sizeof(*values), (size_t)nnz) &&
                  read_exact(input, objective, sizeof(*objective), (size_t)n) &&
                  read_exact(input, constraint_lower, sizeof(*constraint_lower), (size_t)m) &&
                  read_exact(input, constraint_upper, sizeof(*constraint_upper), (size_t)m) &&
                  read_exact(input, variable_lower, sizeof(*variable_lower), (size_t)n) &&
                  read_exact(input, variable_upper, sizeof(*variable_upper), (size_t)n);
    int trailing = fgetc(input);
    fclose(input);
    if (!body_ok || trailing != EOF || row_ptr[0] != 0 || row_ptr[m] != nnz) {
        return 68;
    }
    for (int index = 0; index < nnz; ++index) {
        if (col_ind[index] < 0 || col_ind[index] >= n || !isfinite(values[index])) {
            return 69;
        }
    }

    matrix_desc_t descriptor;
    memset(&descriptor, 0, sizeof(descriptor));
    descriptor.m = m;
    descriptor.n = n;
    descriptor.fmt = matrix_csr;
    descriptor.data.csr.nnz = nnz;
    descriptor.data.csr.row_ptr = row_ptr;
    descriptor.data.csr.col_ind = col_ind;
    descriptor.data.csr.vals = values;
    double objective_constant = 0.0;
    objective_sense_t objective_sense = OBJECTIVE_SENSE_MINIMIZE;
    lp_problem_t *problem = create_lp_problem(
        objective,
        &descriptor,
        constraint_lower,
        constraint_upper,
        variable_lower,
        variable_upper,
        &objective_constant,
        &objective_sense);
    if (problem == NULL) {
        return 70;
    }
    pdhg_parameters_t parameters;
    set_default_parameters(&parameters);
    const double internal_target = target * 0.02;
    parameters.verbose = false;
    parameters.matrix_zero_tol = 0.0;
    parameters.termination_criteria.eps_optimal_relative = internal_target;
    parameters.termination_criteria.eps_feasible_relative = internal_target;
    /* Upstream uses clock() (process CPU time); the trusted parent owns the wall deadline. */
    parameters.termination_criteria.time_sec_limit = INFINITY;
    cupdlpx_result_t *result = solve_lp_problem(problem, &parameters);
    if (result == NULL || result->primal_solution == NULL || result->dual_solution == NULL ||
        result->reduced_cost == NULL ||
        result->num_variables != n || result->num_constraints != m) {
        lp_problem_free(problem);
        return 71;
    }

    FILE *output = fopen(argv[2], "wb");
    if (output == NULL) {
        cupdlpx_result_free(result);
        lp_problem_free(problem);
        return 72;
    }
    uint32_t output_version = 1;
    uint32_t diagnostic_status = (uint32_t)result->termination_reason;
    int output_ok = write_exact(output, OUTPUT_MAGIC, 1, sizeof(OUTPUT_MAGIC)) &&
                    write_exact(output, &output_version, sizeof(output_version), 1) &&
                    write_exact(output, &diagnostic_status, sizeof(diagnostic_status), 1) &&
                    write_exact(output, &n64, sizeof(n64), 1) &&
                    write_exact(output, &m64, sizeof(m64), 1) &&
                    write_exact(output, result->primal_solution, sizeof(double), (size_t)n) &&
                    write_exact(output, result->dual_solution, sizeof(double), (size_t)m) &&
                    write_exact(output, result->reduced_cost, sizeof(double), (size_t)n);
    if (fclose(output) != 0) {
        output_ok = 0;
    }
    cupdlpx_result_free(result);
    lp_problem_free(problem);
    free(row_ptr);
    free(col_ind);
    free(values);
    free(objective);
    free(constraint_lower);
    free(constraint_upper);
    free(variable_lower);
    free(variable_upper);
    return output_ok ? 0 : 73;
}
