#include "utils.cuh"

#define CUDA_CALL(call) \
do { \
    cudaError_t err = call; \
    if(err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in file '%s' in line %i: %s.\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

float ang_a_rad(float ang){
    return ang*M_PI/180;
}

__host__ __device__ RayoCosmico::RayoCosmico(coordEc p, float E_, float th_){
    posTierra = p;
    E = E_;
    th = th_;
}
__host__ __device__ RayoCosmico::RayoCosmico(){}

__host__ __device__ float anguloEntreDosPuntos(coordEc p1, coordEc p2){
    float cos_d = sin(p1.dec) * sin(p2.dec) + cos(p1.dec) * cos(p2.dec) * cos(p1.ra - p2.ra);
    if(cos_d > 1) cos_d = 1;
    else if(cos_d < -1) cos_d = -1;
    return acos(cos_d);
}

__host__ __device__ int angBin(float d){ //ver de hacer mas general
    if(d<1) return 0;
    else if(d < 5) return (int)(d*4)-3; 
    else return (int)d+12;
}

__device__ float declinacion(float theta, float phi){
    // float sen_delta = sin(theta) * sin(latitudPierreAuger) + cos(theta) * cos(latitudPierreAuger) * cos(phi);
    float sen_delta = cos(theta) * sin(latitudPierreAuger) + sin(theta) * cos(latitudPierreAuger) * sin(phi);
    if(sen_delta > 1) sen_delta = 1;
    if(sen_delta < -1) sen_delta = -1;
    //cual de las dos esta bien? tener en cuenta que para theta=0, declinacion=latitud
    return asin(sen_delta);
}

__host__ __device__ void sumarCumulativo(int *vec, int nbins1, int nbins2){
    for(int e = nbins1-1 ; e >= 0 ; e--){
        for(int a = 0 ; a < nbins2 ; a++){
            if(a > 0) vec[e*nbins2 + a] += vec[e*nbins2 + (a-1)]; //sumo el angulo anterior
            if(e < nbins1-1) vec[e*nbins2 + a] += vec[(e+1)*nbins2 + a]; //sumo el threshold superior
            if(a > 0 && e < nbins1-1) vec[e*nbins2 + a] -= vec[(e+1)*nbins2 + a-1]; //esto es para no sumar 2 veces
        }
    }
}
__host__ __device__ void sumarCumulativo(datoSims *vec, int nbins1, int nbins2){
    for(int e = nbins1-1 ; e >= 0 ; e--){
        for(int a = 0 ; a < nbins2 ; a++){
            if(a > 0) vec[e*nbins2 + a] += vec[e*nbins2 + (a-1)]; //sumo el angulo anterior
            if(e < nbins1-1) vec[e*nbins2 + a] += vec[(e+1)*nbins2 + a]; //sumo el threshold superior
            if(a > 0 && e < nbins1-1) vec[e*nbins2 + a] -= vec[(e+1)*nbins2 + a-1]; //esto es para no sumar 2 veces
        }
    }
}
__host__ __device__ void sumarCumulativo(float *vec, int nbins1, int nbins2){
    for(int e = nbins1-1 ; e >= 0 ; e--){
        for(int a = 0 ; a < nbins2 ; a++){
            if(a > 0) vec[e*nbins2 + a] += vec[e*nbins2 + (a-1)]; //sumo el angulo anterior
            if(e < nbins1-1) vec[e*nbins2 + a] += vec[(e+1)*nbins2 + a]; //sumo el threshold superior
            if(a > 0 && e < nbins1-1) vec[e*nbins2 + a] -= vec[(e+1)*nbins2 + a-1]; //esto es para no sumar 2 veces
        }
    }
}


// Función para calcular la probabilidad de obtener más de x éxitos
__host__ __device__ double binomialProbabilityGreaterThan(int n, int x, double p){ //! INEFICIENTE
    // P(X = x) usando la fórmula directa
    double prob = 1.0;
    for (int i = 0; i < x; ++i)
        prob *= (n - i) / static_cast<double>(i + 1) * p;
    prob *= pow(1 - p, n - x);
    
    // Acumulamos P(X >= x)
    double sum = prob;
    for (int k = x; k < n; ++k) {
        prob *= (n - k) / static_cast<double>(k + 1) * p / (1 - p);
        sum += prob;
    }

    return sum;
}

