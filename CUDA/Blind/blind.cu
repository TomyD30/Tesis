#include "blind.cuh"

Blind::Blind(){
    // Inicializacion en device
    CUDA_CALL(cudaMalloc(&d_angBusq, ANGBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_angBusq, angBusq, ANGBINS*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));
}

void Blind::cargarDatosAuger(string NarchivoAuger, float Emin){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    cout << "Cargando datos del Auger desde " << NarchivoAuger << "..." << endl;
    float ra, dec, th, E;
    vector<RayoCosmico> aux;
    int nAuger = 0;
    while(archivoAuger >> ra >> dec >> th >> E){
        if(E < Emin) continue;
        nAuger++;
        RayoCosmico rc({ang_a_rad(ra), ang_a_rad(dec)}, E, ang_a_rad(th));
        aux.push_back(rc);
    }
    archivoAuger.close();
    evsAuger.n = nAuger;
    evsAuger.E = new float[nAuger];
    evsAuger.th = new float[nAuger];
    evsAuger.posTierra = new coordEsf[nAuger];
    for(int i = 0; i < nAuger; i++){
        evsAuger.E[i] = aux[i].E;
        evsAuger.th[i] = aux[i].th;
        evsAuger.posTierra[i] = aux[i].posTierra;
    }
}

// __global__ void calcularEvsAuger_pix_E(int nEv, const float *energias, const coordEsf *posiciones, hist *nEv_pix_E, const float *EBusq){
//     int idEv = blockIdx.x*blockDim.x + threadIdx.x;
//     if(idEv >= nEv) return;
//     int ebin = min(energias[idEv] - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
//     int pix = ang2pix(posiciones[idEv]);
//     atomicAdd(&nEv_pix_E[ebin*NPIX + pix],1);
// }
__global__ void calcularEvsSim_pix_E(int nEv, const float *energias, histG *nEv_pix_E, const float *EBusq){
    int idEv = blockIdx.y*blockDim.x + threadIdx.x;
    if(idEv >= nEv) return;
    int ebin = min(energias[idEv] - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
    coordEsf posTierra = angsIsotropicos();
    int pix = ang2pix(posTierra, true);
    atomicAdd(&nEv_pix_E[ebin*NPIX + pix],1);
}

void Blind::calcularnEvxE(int *nEvxE, float *energias, int nEv){
    for(int i = 0; i < nEv; i++){
        int ebin = min(energias[i] - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        for(int e = 0; e <= ebin; e++) nEvxE[e]++;
    }
}

void Blind::busqueda(int nSim){
    //! Optimizacion directa: usar solo los pixeles con expo no nula
    
    int nAuger = evsAuger.n;
    cout << "Numero de eventos en Auger: " << nAuger << endl;

    float *d_energias;
    CUDA_CALL(cudaMalloc(&d_energias, nAuger*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_energias, evsAuger.E, nAuger*sizeof(float), cudaMemcpyHostToDevice));
    coordEsf *d_posiciones;
    CUDA_CALL(cudaMalloc(&d_posiciones, nAuger*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(d_posiciones, evsAuger.posTierra, nAuger*sizeof(coordEsf), cudaMemcpyHostToDevice));

    // Calculo la fraccion de eventos verticales que hay en los datos
    calcularFraccionVerticales(evsAuger.th, nAuger);

    // Calculo el numero de eventos por bin de energia en los datos del Auger
    int *h_nEv_E = new int[EBINS]();
    calcularnEvxE(h_nEv_E, evsAuger.E, nAuger);
    hist *nEv_E;
    CUDA_CALL(cudaMalloc(&nEv_E, EBINS*sizeof(hist)));
    CUDA_CALL(cudaMemcpy(nEv_E, h_nEv_E, EBINS*sizeof(hist), cudaMemcpyHostToDevice));

    // Calculo el numero de eventos por pixel y por bin de energia en los datos del Auger
    // hist *nEvAuger_pix_E;
    // CUDA_CALL(cudaMalloc(&nEvAuger_pix_E, EBINS*NPIX*sizeof(hist)));
    // CUDA_CALL(cudaMemset(nEvAuger_pix_E, 0, EBINS*NPIX*sizeof(hist)));
    // calcularEvsAuger_pix_E<<<(nAuger + NUMTHREADS - 1)/NUMTHREADS,NUMTHREADS>>>(nAuger, d_energias, d_posiciones, nEvAuger_pix_E, d_EBusq);
    // CUDA_CALL(cudaDeviceSynchronize());
    hist *h_nEvAuger_pix_E = new hist[EBINS*NPIX]();
    for(int i = 0; i < nAuger; i++){
        int ebin = min(evsAuger.E[i] - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        int pix = ang2pix(evsAuger.posTierra[i], true); // paso de coord esfericas a ecuatoriales
        // for(int e = 0; e <= ebin; e++) h_nEvAuger_pix_E[e*NPIX + pix]++;
        h_nEvAuger_pix_E[ebin*NPIX + pix]++; // podria aprovechar a sumar acumulativo en energia ahora y despues solo sumar acumulativo en angulo
    }
    hist *nEvAuger_pix_E;
    CUDA_CALL(cudaMalloc(&nEvAuger_pix_E, EBINS*NPIX*sizeof(hist)));
    CUDA_CALL(cudaMemcpy(nEvAuger_pix_E, h_nEvAuger_pix_E, EBINS*NPIX*sizeof(hist), cudaMemcpyHostToDevice));
    ofstream archivoAuger_pix_E("nEvAuger_pix_E32.dat");
    for(int p = 0; p < NPIX; p++){
        archivoAuger_pix_E << h_nEvAuger_pix_E[p] << endl;
    }
    archivoAuger_pix_E.close();

    histG *nEvSim_pix_E;
    CUDA_CALL(cudaMalloc(&nEvSim_pix_E, EBINS*NPIX*sizeof(histG)));
    CUDA_CALL(cudaMemset(nEvSim_pix_E, 0, EBINS*NPIX*sizeof(histG)));
    dim3 threadsPerBlock(NUMTHREADS);
    dim3 numBlocks(nSim,(nAuger + NUMTHREADS - 1)/NUMTHREADS);
    calcularEvsSim_pix_E<<<numBlocks,threadsPerBlock>>>(nAuger, d_energias, nEvSim_pix_E, d_EBusq);
    CUDA_CALL(cudaDeviceSynchronize());
    // podria aprovechar a sumar acumulativo en energia ahora y despues solo sumar acumulativo en angulo

    histG *h_nEvSim_pix_E = new histG[EBINS*NPIX];
    CUDA_CALL(cudaMemcpy(h_nEvSim_pix_E, nEvSim_pix_E, EBINS*NPIX*sizeof(histG), cudaMemcpyDeviceToHost));
    ofstream archivoSim_pix_E("nEvSim_pix_E32.dat");
    for(int p = 0; p < NPIX; p++){
        archivoSim_pix_E << 1.0*h_nEvSim_pix_E[p]/nSim << endl;
    }
    archivoSim_pix_E.close();

    //recorro todos los pixeles y hago el llamado a targeted por cada uno
    pvalueData pvalueMin = {1.0,0.0,0.0,0,0.0,1.0};
    coordEsf pixPosMin;
    pvalueData pvaluePix;
    for(int pix = 0; pix < NPIX; pix++){ //creo que podria hacer paralelo todo: hacer una llamada NPIX*NPIX y comparar pares de pixeles
        if(pix % (NPIX/10) == 0) barraProgreso(pix, NPIX);
        coordEsf pixPos = pix2ang(pix);
        pixPos.ang2 = M_PI/2 - pixPos.ang2; // paso de coord esfericas a ecuatoriales
        Targeted targeted(pixPos);
        pvaluePix = targeted.pvalueAprox(nSim, nAuger, nEvSim_pix_E, nEvAuger_pix_E, nEv_E);
        if(pvaluePix.pv < pvalueMin.pv) pvalueMin = pvaluePix, pixPosMin = pixPos;
    }
    barraProgreso(NPIX, NPIX);
    cout << "p-value minimo en (" << pixPosMin.ang1*180/M_PI << "," << (M_PI/2 - pixPosMin.ang2)*180/M_PI << ") es " << pvalueMin.pv << " en E>=" << pvalueMin.Eth << " y ang<=" << pvalueMin.ang << endl;
    CUDA_CALL(cudaFree(d_energias));
    CUDA_CALL(cudaFree(nEvSim_pix_E));
}