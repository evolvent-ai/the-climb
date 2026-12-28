#include "agent_dense_kernels.h"
#include <stddef.h>
#include <stdlib.h>

#if defined(__x86_64__)
#include <immintrin.h>

__attribute__((target("avx2,fma")))
static void dense_schur_update_avx(double *normal, int stride, int rows, int first,
    int finish, int begin_column, int end_column)
{
    int column = begin_column;
    for (; column + 3 < end_column; column += 4)
    {
        const int diagonal_end = column + 4 < rows ? column + 4 : rows;
        for (int target_column = column; target_column < column + 4; ++target_column)
            for (int row = target_column; row < diagonal_end; ++row)
            {
                double value = normal[row + (size_t)target_column * stride];
                for (int pivot = first; pivot < finish; ++pivot)
                    value -= normal[row + (size_t)pivot * stride] *
                        normal[target_column + (size_t)pivot * stride];
                normal[row + (size_t)target_column * stride] = value;
            }
        double *target_first = normal + (size_t)column * stride;
        double *target_second = target_first + stride;
        double *target_third = target_second + stride;
        double *target_fourth = target_third + stride;
        int row = diagonal_end;
        for (; row + 3 < rows; row += 4)
        {
            __m256d value_first = _mm256_loadu_pd(target_first + row);
            __m256d value_second = _mm256_loadu_pd(target_second + row);
            __m256d value_third = _mm256_loadu_pd(target_third + row);
            __m256d value_fourth = _mm256_loadu_pd(target_fourth + row);
            for (int pivot = first; pivot < finish; ++pivot)
            {
                const double *panel = normal + (size_t)pivot * stride;
                const __m256d values = _mm256_loadu_pd(panel + row);
                value_first = _mm256_fnmadd_pd(values, _mm256_set1_pd(panel[column]), value_first);
                value_second = _mm256_fnmadd_pd(values, _mm256_set1_pd(panel[column + 1]), value_second);
                value_third = _mm256_fnmadd_pd(values, _mm256_set1_pd(panel[column + 2]), value_third);
                value_fourth = _mm256_fnmadd_pd(values, _mm256_set1_pd(panel[column + 3]), value_fourth);
            }
            _mm256_storeu_pd(target_first + row, value_first);
            _mm256_storeu_pd(target_second + row, value_second);
            _mm256_storeu_pd(target_third + row, value_third);
            _mm256_storeu_pd(target_fourth + row, value_fourth);
        }
        for (int target_column = column; target_column < column + 4; ++target_column)
            for (int target_row = row; target_row < rows; ++target_row)
            {
                double value = normal[target_row + (size_t)target_column * stride];
                for (int pivot = first; pivot < finish; ++pivot)
                    value -= normal[target_row + (size_t)pivot * stride] *
                        normal[target_column + (size_t)pivot * stride];
                normal[target_row + (size_t)target_column * stride] = value;
            }
    }
    for (; column < end_column; ++column)
    {
        double *target = normal + (size_t)column * stride;
        for (int pivot = first; pivot < finish; ++pivot)
        {
            const double *panel = normal + (size_t)pivot * stride;
            const double multiplier = panel[column];
            for (int row = column; row < rows; ++row)
                target[row] -= panel[row] * multiplier;
        }
    }
}
#endif

void agent_dense_schur_update(double *normal, int stride, int rows, int first,
    int finish, int begin_column, int end_column)
{
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
    {
        dense_schur_update_avx(normal, stride, rows, first, finish, begin_column, end_column);
        return;
    }
#endif
    for (int column = begin_column; column < end_column; ++column)
    {
        double *target = normal + (size_t)column * stride;
        for (int pivot = first; pivot < finish; ++pivot)
        {
            const double *panel = normal + (size_t)pivot * stride;
            const double multiplier = panel[column];
            for (int row = column; row < rows; ++row)
                target[row] -= panel[row] * multiplier;
        }
    }
}
