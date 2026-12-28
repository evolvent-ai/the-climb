#pragma once
#include "internal_types.h"

bool agent_newton_polish(pdhg_solver_state_t *state, const pdhg_parameters_t *params);
void agent_newton_free(void *pointer);
