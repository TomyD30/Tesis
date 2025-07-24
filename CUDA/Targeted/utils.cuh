#pragma once

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>
#include <curand_kernel.h>

#include "../Utilidades/funcsExtras.hpp"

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

typedef unsigned int hist; // Tipo de dato para histogramas que puedan tomar valores enteros y positivos
typedef unsigned long long histG; // Tipo de dato para histogramas que puedan tomar valores enteros grandes y positivos

struct coordEc{
    double ra , dec; //alpha: ascencion recta , delta: declinacion EN RADIANES!
};
float ang_a_rad(float);
struct RayoCosmico{
    coordEc posTierra;
    float E;
    float th;
    float Xmax;
    __host__ __device__ RayoCosmico(coordEc, float, float);
    __host__ __device__ RayoCosmico();
};

// Calcula la separacion angular [rad] entre c1 y c2
__host__ __device__  float anguloEntreDosPuntos(coordEc c1, coordEc c2);

__host__ __device__  int angBin(float);

const float latitudPierreAuger = -35.2/180.0*M_PI;
// Funcion que calcula la declinacion dados los angulos de incidencia respecto al observatorio
__device__ float declinacion(float theta, float phi);

__host__ __device__  void sumarCumulativo(int*,int,int);
__host__ __device__  void sumarCumulativo(hist*,int,int);

__host__ __device__  double binomialProbabilityGreaterThan(int n, int x, double p);

namespace kernels{ // Definiciones de kernels
    // Funciones para sumar acumulativamente un histograma (prox: definir como templates)
    void sumarCumulativo(histG *vec, int nbins1, int nbins2);
    void sumarCumulativo(hist *vec, int nbins1, int nbins2, int nSim);
}

std::vector<double> linspace(double start, double stop, int num);
std::vector<int> digitize(const std::vector<double>& values, const std::vector<double>& bins);