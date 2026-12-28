#pragma once

struct AgentDenseCpu;

AgentDenseCpu *agent_dense_cpu_create(int columns, int rows, const int *row_pointers,
    const int *column_indices, const double *matrix, bool verbose);
bool agent_dense_cpu_factor(AgentDenseCpu *factor, const double *primal_diagonal,
    const double *dual_diagonal, double regularization);
bool agent_dense_cpu_solve(AgentDenseCpu *factor, double *right_hand_side);
void agent_dense_cpu_destroy(AgentDenseCpu *factor);
