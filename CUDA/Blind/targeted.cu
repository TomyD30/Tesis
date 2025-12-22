#include "targeted.cuh"

Targeted::Targeted(coordEsf posObjeto) : obj(posObjeto){
}

//este es para Auger, por eso hist de tipo de dato
__global__ void calcularHistograma(hist *nEvAuger_E_A, const hist *nEv_pix_E, coordEsf obj){ 
    int pix = blockIdx.x*blockDim.x + threadIdx.x;
    int ebin = blockIdx.y;
    if(pix >= NPIX or ebin >= EBINS) return;
    coordEsf pixPos = pix2ang(pix);
    pixPos.ang2 = M_PI/2 - pixPos.ang2; // paso de coord esfericas a ecuatoriales
    float d = anguloEntreDosPuntos(obj, pixPos)*180/M_PI;
    int angbin = angBin(d);
    if(angbin < ANGBINS) atomicAdd(&nEvAuger_E_A[ebin*ANGBINS + angbin], nEv_pix_E[ebin*NPIX + pix]);
}
//esto es para las simulaciones, por eso histG de tipo de dato
__global__ void calcularHistograma(histG *nEvSim_E_A, const histG *nEv_pix_E, coordEsf obj){ 
    int pix = blockIdx.x*blockDim.x + threadIdx.x;
    int ebin = blockIdx.y;
    if(pix >= NPIX or ebin >= EBINS) return;
    coordEsf pixPos = pix2ang(pix);
    pixPos.ang2 = M_PI/2 - pixPos.ang2; // paso de coord esfericas a ecuatoriales
    float d = anguloEntreDosPuntos(obj, pixPos)*180/M_PI;
    int angbin = angBin(d);
    if(angbin < ANGBINS) atomicAdd(&nEvSim_E_A[ebin*ANGBINS + angbin], nEv_pix_E[ebin*NPIX + pix]);
}

pvalueData Targeted::pvalueAprox(int nSim, int nEv, const histG *nEvSim_pix_E, const hist *nEvAuger_pix_E, const hist *nEv_E){

    // Calculo la cantidad de eventos alredor de obj tanto para Auger como en las simulaciones, por energia y por angulo
    dim3 threadsPerBlock(NUMTHREADS);
    dim3 numBlocks((NPIX + NUMTHREADS - 1)/NUMTHREADS, EBINS);

    hist *nEvAuger_E_A;
    CUDA_CALL(cudaMalloc(&nEvAuger_E_A, EBINS*ANGBINS*sizeof(hist)));
    CUDA_CALL(cudaMemset(nEvAuger_E_A, 0, EBINS*ANGBINS*sizeof(hist)));
    calcularHistograma<<<numBlocks,threadsPerBlock>>>(nEvAuger_E_A, nEvAuger_pix_E, obj);
    CUDA_CALL(cudaDeviceSynchronize());
    kernels::sumarCumulativo(nEvAuger_E_A,EBINS,ANGBINS); //si sumo acumulativo en energia antes (por pixel) aca solo me quedaria sumar por angulo

    histG *nEvSim_E_A;
    CUDA_CALL(cudaMalloc(&nEvSim_E_A, EBINS*ANGBINS*sizeof(histG)));
    CUDA_CALL(cudaMemset(nEvSim_E_A, 0, EBINS*ANGBINS*sizeof(histG)));
    calcularHistograma<<<numBlocks,threadsPerBlock>>>(nEvSim_E_A, nEvSim_pix_E, obj);
    CUDA_CALL(cudaDeviceSynchronize());
    kernels::sumarCumulativo(nEvSim_E_A,EBINS,ANGBINS); //si sumo acumulativo en energia antes (por pixel) aca solo me quedaria sumar por angulo
   
    // Calculo de probabilidades
    thrust::device_vector<float> probs(EBINS * ANGBINS);
    thrust::transform(
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(EBINS * ANGBINS),
        probs.begin(),
        [=] __device__ (int idx) {
            int e = idx / ANGBINS;
            float nEsp = 1.0*nEvSim_E_A[idx]/nSim;
            int nObs = nEvAuger_E_A[idx];
            float prob;
            if (nObs != 0) {
                prob = binomialProbabilityGreaterThan(nEv_E[e], nObs, nEsp/nEv_E[e]);
            } else {
                prob = 1.0;
            }
            // if(prob == 0.0) printf("nEv_E: %d, nObs: %d, nEsp: %.3e, e: %d, a: %d, obj(%.2f,%.2f)\n", nEv_E[e], nObs, nEsp, e, idx % ANGBINS, obj.ang1*180/M_PI, (M_PI/2 - obj.ang2)*180/M_PI);
            return prob;
        }
    );
    
    // Calculo de pvalue
    auto min_elem_iter = thrust::min_element(probs.begin(), probs.end());
    float pvalue = *min_elem_iter;
    int min_idx = min_elem_iter - probs.begin();
    int min_e = min_idx / ANGBINS;
    int min_a = min_idx % ANGBINS;
    // int nObs = nEvAuger[min_idx];
    // float nEsp = 1.0 * nEvSim[min_idx] / nSim; //esto esta en device, no va a andar
    return {pvalue, EBusq[min_e], angBusq[min_a], 0, 0.0, 0.0}; //! ver como calculo nObs y nEsp (estan en device, seguro hay una forma de solo copiar el valor en el bin de interes)
}
