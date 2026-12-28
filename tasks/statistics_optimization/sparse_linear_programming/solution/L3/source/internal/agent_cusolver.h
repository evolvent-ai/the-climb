#pragma once
#include <dlfcn.h>

// The build links cuBLAS and cuSPARSE. Resolve the optional cuSOLVER
// routines from the installed CUDA runtime only when a factor needs them.
// Keep the handle alive for the lifetime of all factor objects.
inline void *agent_cusolver_library()
{
    static void *const library = dlopen("libcusolver.so.11", RTLD_NOW | RTLD_LOCAL);
    return library;
}
