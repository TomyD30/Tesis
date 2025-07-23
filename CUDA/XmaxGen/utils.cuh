#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>
#include <curand_kernel.h>

using namespace std;

#define M_PI 3.14159265358979323846

#define CUDA_CALL(call) \
do { \
    cudaError_t err = call; \
    if(err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in file '%s' in line %i: %s.\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)


struct coordEc{
    float ra , dec; //alpha: ascencion recta , delta: declinacion EN RADIANES!
};
struct RayoCosmico{
    coordEc posTierra;
    float E;
    float th;
    RayoCosmico(coordEc, float, float);
};

void cargarDatosAuger(string NarchivoAuger, vector<RayoCosmico> &evAuger, float Emin, bool hor = true);

void cargarFracsvsE(string Ncarpeta);
void fracsvsE(double E, float fracs[5]);
double determinarElemento(float fracs[5]);

float anguloEntreDosPuntos(coordEc, coordEc);
float ang_a_rad(float);
