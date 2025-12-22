#include "utils.cuh"

float ang_a_rad(float ang){
    return ang*M_PI/180;
}

__host__ __device__ RayoCosmico::RayoCosmico(coordEsf p, float E_, float th_){
    posTierra = p;
    E = E_;
    th = th_;
}
__host__ __device__ RayoCosmico::RayoCosmico(){}

__host__ __device__ float anguloEntreDosPuntos(coordEsf p1, coordEsf p2){
    float cos_d = sin(p1.ang2) * sin(p2.ang2) + cos(p1.ang2) * cos(p2.ang2) * cos(p1.ang1 - p2.ang1);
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

namespace kernels{
    __global__ void sumarCumulativoAngulos(histG *vec, int nbins1, int nbins2){
        int e = blockIdx.x*blockDim.x + threadIdx.x;
        if(e >= nbins1) return;
        for(int a = 1; a < nbins2; a++) vec[e*nbins2 + a] += vec[e*nbins2 + (a-1)]; //sumo el angulo anterior
    }
    __global__ void sumarCumulativoEnergias(histG *vec, int nbins1, int nbins2){
        int a = blockIdx.x*blockDim.x + threadIdx.x;
        if(a >= nbins2) return;
        for(int e = nbins1-2; e >= 0; e--) vec[e*nbins2 + a] += vec[(e+1)*nbins2 + a]; //sumo el threshold superior
    }
    void sumarCumulativo(histG *vec, int nbins1, int nbins2){ //THRUST
        sumarCumulativoAngulos<<<(nbins1+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(vec,nbins1,nbins2);
        CUDA_CALL(cudaDeviceSynchronize());
        sumarCumulativoEnergias<<<(nbins2+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(vec,nbins1,nbins2);
        CUDA_CALL(cudaDeviceSynchronize());
    }
    __global__ void sumarCumulativoAngulos(hist *vec, int nbins1, int nbins2){
        int e = blockIdx.x*blockDim.x + threadIdx.x;
        if(e >= nbins1) return;
        for(int a = 1; a < nbins2; a++) vec[e*nbins2 + a] += vec[e*nbins2 + (a-1)]; //sumo el angulo anterior
    }
    __global__ void sumarCumulativoEnergias(hist *vec, int nbins1, int nbins2){
        int a = blockIdx.x*blockDim.x + threadIdx.x;
        if(a >= nbins2) return;
        for(int e = nbins1-2; e >= 0; e--) vec[e*nbins2 + a] += vec[(e+1)*nbins2 + a]; //sumo el threshold superior
    }
    void sumarCumulativo(hist *vec, int nbins1, int nbins2){
        sumarCumulativoAngulos<<<(nbins1+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(vec,nbins1,nbins2);
        CUDA_CALL(cudaDeviceSynchronize());
        sumarCumulativoEnergias<<<(nbins2+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(vec,nbins1,nbins2);
        CUDA_CALL(cudaDeviceSynchronize());
    }
    __global__ void sumarCumulativoAngulos(hist *vec, int nbins1, int nbins2, int nSim){
        int idxSim = blockIdx.x;
        int e = threadIdx.x;
        if(idxSim >= nSim or e >= nbins1) return;
        for(int a = 1; a < nbins2; a++) vec[idxSim*nbins1*nbins2 + e*nbins2 + a] += vec[idxSim*nbins1*nbins2 + e*nbins2 + (a-1)]; //sumo el angulo anterior
    }
    __global__ void sumarCumulativoEnergias(hist *vec, int nbins1, int nbins2, int nSim){
        int idxSim = blockIdx.x;
        int a = threadIdx.x;
        if(idxSim >= nSim or a >= nbins2) return;
        for(int e = nbins1-2; e >= 0; e--) vec[idxSim*nbins1*nbins2 + e*nbins2 + a] += vec[idxSim*nbins1*nbins2 + (e+1)*nbins2 + a]; //sumo el threshold superior
    }
    void sumarCumulativo(hist *vec, int nbins1, int nbins2, int nSim){ //THRUST
        sumarCumulativoAngulos<<<nSim,NUMTHREADS>>>(vec,nbins1,nbins2,nSim);
        CUDA_CALL(cudaDeviceSynchronize());
        sumarCumulativoEnergias<<<nSim,NUMTHREADS>>>(vec,nbins1,nbins2,nSim);
        CUDA_CALL(cudaDeviceSynchronize());
    }
}

__host__ __device__ void sumarCumulativo(hist *vec, int nbins1, int nbins2){ //aca podria usar la misma logica que arriba y evitarme lo de restar
    for(int e = nbins1-1 ; e >= 0 ; e--){
        for(int a = 0 ; a < nbins2 ; a++){
            if(a > 0) vec[e*nbins2 + a] += vec[e*nbins2 + (a-1)]; //sumo el angulo anterior
            if(e < nbins1-1) vec[e*nbins2 + a] += vec[(e+1)*nbins2 + a]; //sumo el threshold superior
            if(a > 0 && e < nbins1-1) vec[e*nbins2 + a] -= vec[(e+1)*nbins2 + a-1]; //esto es para no sumar 2 veces
        }
    }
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


// Función para calcular la probabilidad de obtener más de x éxitos
__host__ __device__ double binomialProbabilityGreaterThan(int n, int x, double p){ //! INEFICIENTE // THRUST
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
__host__ __device__ float binomialProbabilityGreaterThan(int n, int x, float p){ //! INEFICIENTE // THRUST
    // P(X = x) usando la fórmula directa
    float prob = 1.0;
    for (int i = 0; i < x; ++i)
        prob *= (n - i) / static_cast<float>(i + 1) * p;
    prob *= pow(1 - p, n - x);
    
    // Acumulamos P(X >= x)
    float sum = prob;
    for (int k = x; k < n; ++k) {
        prob *= (n - k) / static_cast<float>(k + 1) * p / (1 - p);
        sum += prob;
    }

    return sum;
}

std::vector<double> linspace(double start, double stop, int num) {
    std::vector<double> result;
    if (num == 0) return result;
    if (num == 1) {
        result.push_back(start);
        return result;
    }

    double step = (stop - start) / (num - 1);
    for (int i = 0; i < num; ++i) {
        result.push_back(start + step * i);
    }
    return result;
}

std::vector<int> digitize(const std::vector<double>& values, const std::vector<double>& bins) {
    std::vector<int> result;
    for (double val : values) {
        int bin_index = 0;
        while (bin_index < bins.size() && val > bins[bin_index]) {
            ++bin_index;
        }
        result.push_back(bin_index); // bin index starts from 0
    }
    return result;
}
