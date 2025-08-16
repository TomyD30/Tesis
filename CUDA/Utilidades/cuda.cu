#include "cuda.cuh"

int obtenerNumeroTotalThreads(){
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);
    return deviceProp.maxThreadsPerMultiProcessor*deviceProp.multiProcessorCount;
}

int numMaxThreadsPorBloque(){
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);
    return deviceProp.maxThreadsPerBlock;
}