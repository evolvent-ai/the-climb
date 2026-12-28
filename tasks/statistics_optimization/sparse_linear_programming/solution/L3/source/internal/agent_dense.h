#pragma once

struct AgentDense;

bool agent_dense_candidate(int columns, int rows, int nonzeros);
AgentDense *agent_dense_create(int columns, int rows, const int *row_pointers,
    const int *column_indices, const double *matrix, bool verbose);
bool agent_dense_factor(AgentDense *factor, const double *primal_diagonal,
    const double *dual_diagonal, double regularization);
bool agent_dense_solve(AgentDense *factor, double *right_hand_side);
void agent_dense_destroy(AgentDense *factor);
