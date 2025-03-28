#include "simulacion.cuh"

Simulacion::Simulacion(){};

__global__ void initCurandKernel(curandStatePhilox4_32_10_t *state, int seed) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    curand_init(seed, idx, 0, &state[idx]);
}

// void Simulacion::initCurand(int seed, int nThreads) {
//     cudaMalloc(&devStates, nThreads * sizeof(curandStatePhilox4_32_10_t));
//     initCurandKernel<<<(nThreads + 255) / 256, 256>>>(devStates, seed);
//     cudaDeviceSynchronize();
// }

// __device__ RayoCosmico Simulacion::RCisotropico(){ //esto podria hacerlo como algo que me genere solo 2 angulos aleatorios | o tambien generar de una en __device__ todos los rayos y no uno por uno
//     float theta, phi; // Angulos de incidencia terrestres respecto a la pos del observatorio: theta = angulo cenital, phi = azimut
//     float alpha , delta; // alpha= ascencion recta, delta= declinacion
//     float E; // Energia

//     float4 rnd = curand_uniform4(&devStates[threadIdx.x + blockIdx.x * blockDim.x]); //4 numeros aleatorios
//     float r1 = rnd.x , r2 = rnd.y , r3 = rnd.z , r4 = rnd.w;
//     phi = 2 * M_PI * r1; //dist uniforme en [0, 2pi]
//     //eligo entre cascadas verticales o inclinadas
//     if(r3 < f) theta = (sin(theta_maxV)*sin(theta_maxV)-sin(theta_minV)*sin(theta_minV))*r2 + sin(theta_minV)*sin(theta_minV);
//     else theta = (sin(theta_maxI)*sin(theta_maxI)-sin(theta_minI)*sin(theta_minI))*r2 + sin(theta_minI)*sin(theta_minI);
//     theta = asin(sqrt(theta));
//     delta = declinacion(theta, phi);
//     alpha = 2 * M_PI * r4; //dist uniforme en [0, 2pi]
//     E = 0.0;
//     coordEc posTierra = {alpha, delta};
//     RayoCosmico RC = RayoCosmico(posTierra, E);
//     return RC;
// }

void initCurand(int seed, int nThreads, curandStatePhilox4_32_10_t *devStates) {
    cout << "initCurand" << endl;
    cudaMalloc(&devStates, nThreads * sizeof(curandStatePhilox4_32_10_t));
    initCurandKernel<<<(nThreads + 255) / 256, 256>>>(devStates, seed);
    cudaDeviceSynchronize();
    cout << "Curand initialized" << endl;
}

__device__ float f = 0.7728201; //fraccion de cascadas verticales (calculada con HEFD_ICRC2023_20EeV_Id_sId_Neigh_POS_UTC_Th_Ph_RA_Dec_l_b_E)
__device__ float theta_minV = 0.0 , theta_maxV = 1.0/3.0 * M_PI; //angulo cenital minimo y maximo para cascadas verticales
__device__ float theta_minI = 1.0/3.0 * M_PI , theta_maxI = 4.0/9.0 * M_PI; //angulo cenital minimo y maximo para cascadas inclinadas


__device__ int seed;
void inicializarNumerosAleatorios(){
    int seed_ = time(NULL);
    cudaMemcpyToSymbol(seed, &seed_, sizeof(int));
} //aclarar cuando hay que usar cada una
__device__ void inicializarNumerosAleatorios(int seed_){
    seed = seed_;
}

void calcularFraccionVerticales(float *thsAuger, int nAuger){
    float f_ = 0.0;
    for(int i = 0; i < nAuger; i++){
        if(thsAuger[i] < 60.0/180.0*M_PI) f_++;
    }
    f_ /= 1.0*nAuger;
    cout << "Fraccion de verticales: " << f_ << endl;
    cudaMemcpyToSymbol(f, &f_, sizeof(float));
}
void calcularFraccionVerticales(RayoCosmico *datosAuger, int nAuger){
    float f_ = 0.0;
    for(int i = 0; i < nAuger; i++){
        if(datosAuger[i].th < 60.0/180.0*M_PI) f_++;
    }
    f_ /= 1.0*nAuger;
    cout << "Fraccion de verticales: " << f_ << endl;
    cudaMemcpyToSymbol(f, &f_, sizeof(float));
}

__device__ coordEc angsIsotropicos(){
    float theta, phi; // Angulos de incidencia terrestres respecto a la pos del observatorio: theta = angulo cenital, phi = azimut
    float alpha , delta; // alpha= ascencion recta, delta= declinacion

    int globalIdx = threadIdx.x + blockIdx.x * blockDim.x + gridDim.x*blockDim.x*(threadIdx.y + blockIdx.y * blockDim.y); //esto es poco generico
    curandStatePhilox4_32_10_t localState; //! creo que esto no esta bueno hacerlo en cada llamada, ver de usar initCurand (me daba error)
    curand_init(seed, globalIdx, 0, &localState);
    float4 rnd = curand_uniform4(&localState); //4 numeros aleatorios
    // float4 rnd = d_numbers[threadIdx.x + blockIdx.x * blockDim.x + gridDim.x*blockDim.x*(threadIdx.y + blockIdx.y * blockDim.y)];
    float r1 = rnd.x , r2 = rnd.y , r3 = rnd.z , r4 = rnd.w;
    phi = 2 * M_PI * r1; //dist uniforme en [0, 2pi]
    //eligo entre cascadas verticales o inclinadas
    if(r3 < f) theta = (sin(theta_maxV)*sin(theta_maxV)-sin(theta_minV)*sin(theta_minV))*r2 + sin(theta_minV)*sin(theta_minV);
    else theta = (sin(theta_maxI)*sin(theta_maxI)-sin(theta_minI)*sin(theta_minI))*r2 + sin(theta_minI)*sin(theta_minI);
    theta = asin(sqrt(theta));
    delta = declinacion(theta, phi);
    alpha = 2 * M_PI * r4; //dist uniforme en [0, 2pi]
    coordEc posTierra = {alpha, delta};
    return posTierra;
}
