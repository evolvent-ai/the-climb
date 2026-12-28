#pragma once

struct AgentRefactor;

AgentRefactor *agent_refactor_create(int size, const int *matrix_pointers, const int *matrix_rows,
    const double *matrix_values, const int *lower_pointers, const int *lower_rows,
    const double *lower_values, const double *diagonal, bool verbose);
bool agent_refactor_update(AgentRefactor *factor, const double *matrix_values);
bool agent_refactor_solve(AgentRefactor *factor, double *right_hand_side);
void agent_refactor_destroy(AgentRefactor *factor);
