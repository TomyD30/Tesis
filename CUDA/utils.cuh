#pragma once

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>
#include <curand_kernel.h>

#define M_PI 3.14159265358979323846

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


using namespace std;

typedef unsigned long long datoSims;

struct coordEc{
    double ra , dec; //alpha: ascencion recta , delta: declinacion EN RADIANES!
};
float ang_a_rad(float);
struct RayoCosmico{
    coordEc posTierra;
    float E;
    float th;
    __host__ __device__ RayoCosmico(coordEc, float, float);
    __host__ __device__ RayoCosmico();
};

 __host__ __device__  float anguloEntreDosPuntos(coordEc, coordEc);
 __host__ __device__  int angBin(float);

const float latitudPierreAuger = -35.2/180.0*M_PI;
// Funcion que calcula la declinacion dados los angulos de incidencia respecto al observatorio
__device__ float declinacion(float theta, float phi);

__host__ __device__  void sumarCumulativo(int*,int,int);
__host__ __device__  void sumarCumulativo(datoSims*,int,int);
__host__ __device__  void sumarCumulativo(float*,int,int);

__host__ __device__  double binomialProbabilityGreaterThan(int n, int x, double p);