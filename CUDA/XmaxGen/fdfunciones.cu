#include "fdfunciones.hpp"

// defino generador random
__device__ unsigned long long GLOBAL_SEED;
void inicializarNumerosAleatorios(){
    unsigned long long seed = time(NULL);
    CUDA_CALL(cudaMemcpyToSymbol(GLOBAL_SEED, &seed, sizeof(unsigned long long)));
}

// Defino funciones que tienen que ver con la acceptance y resolucion del FD

// Valores de ajuste (deberia tener en cuenta los errores?)
// Los valores estan separados en bins de energia desde [17.8, 19.5] en bins de 0.1
#define NBINS 18

const double x1[NBINS] = {
    586, 592, 597, 601, 604, 605, 605, 604, 602, 599, 594,
    588, 581, 573, 563, 553, 540, 517
};

const double x1_sig[NBINS] = {
    6, 9, 11, 14, 17, 20, 23, 27, 30, 32,
    36, 39, 36, 49, 52, 52, 56, 62
};

const double l1[NBINS] = {
    109, 133, 158, 182, 206, 230, 253, 276, 299, 321,
    344, 365, 386, 407, 428, 447, 468, 502
};

const double l1_sig[NBINS] = {
    8, 8, 9, 12, 14, 20, 22, 32, 44, 51,
    56, 57, 58, 59, 59, 49, 52, 146
};

const double x2[NBINS] = {
    881, 883, 885, 887, 888, 890, 892, 894, 896, 898,
    899, 901, 903, 905, 907, 908, 910, 913
};

const double x2_sig[NBINS] = {
    8, 8, 8, 8, 8, 8, 8, 9, 9, 9,
    9, 9, 9, 10, 10, 10, 10, 10
};

const double l2[NBINS] = {
    95, 101, 107, 113, 119, 125, 131, 137, 143, 150,
    156, 162, 168, 174, 180, 186, 192, 203
};

const double l2_sig[NBINS] = {
    7, 7, 7, 7, 7, 7, 7, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 9, 9
};

double acceptance(double Xmax, double E){ //device
    int Ebin = (int)(log10(E)-17.8)/0.1;
    double x1_ = x1[Ebin];
    double l1_ = l1[Ebin];
    double x2_ = x2[Ebin];
    double l2_ = l2[Ebin];

    if(Xmax <= x1_) return exp((Xmax-x1_)/l1_);
    else if(Xmax > x2_) return exp((x2_-Xmax)/l2_);
    return 1.0;
}

bool aceptarEvento(double Xmax, double E){ //device
    double r = dist_uniforme2(gen2);
    return r < acceptance(Xmax, E);
}

double s1[NBINS] = {
    17.5, 16.7, 15.9, 15.1, 14.4, 13.8, 13.3, 12.8, 12.3,
    12.0, 11.7, 11.5, 11.3, 11.2, 11.1, 11.1, 11.1, 11.2
};

double s1_sig[NBINS] = {
    0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.8, 0.8,
    0.8, 0.9, 0.9, 0.9, 0.9, 0.9, 1.0, 1.0, 1.0
};

double s2[NBINS] = {
    33.7, 32.9, 31.9, 31.0, 30.0, 29.1, 28.1, 27.1, 26.3,
    25.4, 24.7, 24.1, 23.6, 23.3, 23.1, 23.1, 23.2, 23.7
};

double s2_sig[NBINS] = {
    1.4, 1.4, 1.4, 1.4, 1.4, 1.5, 1.6, 1.6, 1.7,
    1.8, 1.9, 1.9, 1.9, 2.0, 2.0, 2.0, 2.0, 2.1
};

double f[NBINS] = {
    0.62, 0.63, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.69,
    0.70, 0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77
};

__device__ double resolucion(double Xmax, double E){
    int Ebin = (int)(log10(E)-17.8)/0.1;
    double s1_ = s1[Ebin];
    double s2_ = s2[Ebin];
    double f_ = f[Ebin];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(GLOBAL_SEED, idx, 0, &state);
    double g1 = s1_*curand_normal(&state);
    double g2 = s2_*curand_normal(&state);
    return Xmax + f_*g1 + (1-f_)*g2;
}