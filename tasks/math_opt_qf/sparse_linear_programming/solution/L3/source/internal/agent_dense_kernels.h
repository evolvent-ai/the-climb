#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void agent_dense_schur_update(double *normal, int stride, int rows, int first,
    int finish, int begin_column, int end_column);

#ifdef __cplusplus
}
#endif
