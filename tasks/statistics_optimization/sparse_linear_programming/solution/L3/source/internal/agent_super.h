#pragma once

struct AgentSuper;

AgentSuper *agent_super_create(int size, const int *matrix_pointers, const int *matrix_rows,
    const double *matrix_values, const int *lower_pointers, const int *lower_rows, bool verbose);
bool agent_super_update(AgentSuper *factor, const double *matrix_values);
bool agent_super_solve(AgentSuper *factor, double *right_hand_side);
void agent_super_destroy(AgentSuper *factor);
