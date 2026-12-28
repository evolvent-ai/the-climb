#pragma once
#include "internal_types.h"

void agent_metric_initialize(pdhg_solver_state_t *state, bool verbose);
double agent_metric_spectral(pdhg_solver_state_t *state, int limit, double tolerance);
bool agent_metric_step(pdhg_solver_state_t *state, int offset, double reflection, bool major, bool primal);
bool agent_metric_norms(pdhg_solver_state_t *state, double *primal_norm, double *dual_norm);
void agent_metric_free(void *pointer);
