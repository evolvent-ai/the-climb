#pragma once
#include "internal_types.h"

void agent_pdhg_initialize(pdhg_solver_state_t *state);
double agent_spectral_norm(pdhg_solver_state_t *state, int limit, double tolerance);

bool agent_primal_step(pdhg_solver_state_t *state, int offset, double reflection, bool major);
bool agent_dual_step(pdhg_solver_state_t *state, int offset, double reflection, bool major);
