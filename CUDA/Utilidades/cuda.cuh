#pragma once
// Definiciones generales utiles de CUDA

#define NUMTHREADS 256

#define CUDA_CALL(call) \
do { \
    cudaError_t err = call; \
    if(err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in file '%s' in line %i: %s.\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

int obtenerNumeroTotalThreads();
int numMaxThreadsPorBloque();
