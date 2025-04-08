/*
    Codigo que va a contener todos los analisis
*/

#include "analisis.cuh"

Analisis::Analisis(int nSim){
    this->nSim = nSim;
}

void Analisis::cargarDatosAuger(string NarchivoAuger, float Emin){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    float ra, dec, th, E;
    vector<RayoCosmico> aux;
    int nAuger = 0;
    while(archivoAuger >> ra >> dec >> th >> E){
        if(E < Emin) break;
        nAuger++;
        RayoCosmico rc({ang_a_rad(ra), ang_a_rad(dec)}, E, ang_a_rad(th));
        aux.push_back(rc);
    }
    archivoAuger.close();
    evsAuger.n = nAuger;
    evsAuger.E = new float[nAuger];
    evsAuger.th = new float[nAuger];
    evsAuger.posTierra = new coordEc[nAuger];
    for(int i = 0; i < nAuger; i++){
        evsAuger.E[i] = aux[i].E;
        evsAuger.th[i] = aux[i].th;
        evsAuger.posTierra[i] = aux[i].posTierra;
    }
}

// __global__ void k_separarEventos(coordEc obj, int* nEvxEyA, RayoCosmico *eventos, int nEv, float){
//     int idEv = blockIdx.x*blockDim.x + threadIdx.x;
//     if(idEv < nEv){
//         float d = anguloEntreDosPuntos(obj, eventos[idEv].posTierra)*180/M_PI;
//         int angbin = angBin(d);
//         int ebin = min(eventos[idEv].E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
//         int idx = ebin*ANGBINS + angbin;
//         if(angbin < ANGBINS) atomicAdd(&nEvxEyA[idx],1);
//     }
// }

__host__ __device__ void Analisis::separarEventos(coordEc obj, const RayosCosmicos &eventos, int *nEvxEyA){ //! podria ser kernel, pero no se si me conviene porque despues esto lo copio en un archivo
    for(int i = 0; i < eventos.n; i++){
        float d = anguloEntreDosPuntos(obj, eventos.posTierra[i])*180/M_PI;
        int angbin = angBin(d);
        int ebin = min(eventos.E[i], EBusq[EBINS-1]) - EBusq[0];
        int idx = ebin*ANGBINS + angbin;
        if(angbin < ANGBINS) nEvxEyA[idx]++;
    }
    // sumo lo que falta (cumulativo)
    sumarCumulativo(nEvxEyA,EBINS,ANGBINS);
}

void Analisis::calcularnEvxE(int *nEvxE, float *energias, int nEv){
    for(int i = 0; i < nEv; i++){
        int ebin = min(energias[i] - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        for(int e = 0; e <= ebin; e++) nEvxE[e]++;
    }
}

__global__ void calcularHistograma(int nEv, float *energias, hist *nEvSim, float *EBusq, coordEc obj){ //! generalizar calculo de histogramas
    int idEv = blockIdx.y*blockDim.x + threadIdx.x;
    if(idEv >= nEv) return;
    float E = energias[idEv]; //! Ver de usar shared memory aca (no hace falta xq solo hago una lectura)
    int e = min(E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
    coordEc posTierra = angsIsotropicos(); //! se podra optimizar algo aca?
    float d = anguloEntreDosPuntos(obj, posTierra)*180/M_PI;
    int angbin = angBin(d);
    if(angbin < ANGBINS) atomicAdd(&nEvSim[e*ANGBINS + angbin],1);
}

void Analisis::targetedPValue(){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    // Paso datos de energias y angulos a device
    int nAuger = evsAuger.n;
    cout << "nAuger: " << nAuger << endl;
    float *d_energias;
    CUDA_CALL(cudaMalloc(&d_energias, nAuger*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_energias, evsAuger.E, nAuger*sizeof(float), cudaMemcpyHostToDevice));
    // coordEc *d_posiciones;
    // CUDA_CALL(cudaMalloc(&d_posiciones, nAuger*sizeof(coordEc)));
    // CUDA_CALL(cudaMemcpy(d_posiciones, evsAuger.posTierra, nAuger*sizeof(coordEc), cudaMemcpyHostToDevice));

    int *nEvAuger = new int[EBINS*ANGBINS](); // guarda el numero de eventos observados por el Auger por cada bin de energia y angulo
    separarEventos(obj, evsAuger, nEvAuger);
    ofstream archivo("Resultados/nObs.dat");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo << nEvAuger[e*ANGBINS+a] << " ";
        }
        archivo << endl;
    }
    archivo.close();

    float prob[EBINS*ANGBINS]; //guarda las probabilidades de que los eventos medidos por el Auger sean observados asumiendo una dist isotropica, por cada bin de energia y angulo

    //los datos se guardan en un formato pensando en una matriz donde cada fila es la energia y las columnas los angulos
    //OJO: deberia chequear que no se pase del limite del int maximo
    hist *nEvSim; //guarda el numero de eventos simulados por cada bin de energia y angulo
    CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(hist)));
    CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(hist)));

    float* d_EBusq;
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));

    // Calculo la fraccion de eventos verticales que hay en los datos
    calcularFraccionVerticales(evsAuger.th, nAuger);

    // Loop sobre el numero de simulaciones isotropicas
    dim3 threadsPerBlock(NUMTHREADS);
    dim3 numBlocks(nSim,(nAuger + NUMTHREADS - 1)/NUMTHREADS); //si me quedo con esto, deberia hacer algo que me eliga inteligentemente la cantidad de bloques para no tener problemas
    calcularHistograma<<<numBlocks,threadsPerBlock>>>(nAuger, d_energias, nEvSim, d_EBusq, obj);
    CUDA_CALL(cudaDeviceSynchronize());
    k_sumarCumulativo(nEvSim,EBINS,ANGBINS); //sumo lo que falta (cumulativo)

    // Copio el histograma obtenido al host (tengo que escribirlo en un archivo)
    hist *h_nEvSim = new hist[EBINS*ANGBINS]; //esto es temporal, se que es mejor hacer todo en el device
    CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(hist), cudaMemcpyDeviceToHost));
    cudaFree(nEvSim);
    // sumo lo que falta (cumulativo)
    // sumarCumulativo(h_nEvSim,EBINS,ANGBINS);

    // Calculo el numero de eventos por bin de energia en los datos del Auger
    int *nEvxE = new int[EBINS]();
    calcularnEvxE(nEvxE, evsAuger.E, nAuger);

    // Comparacion entre simulaciones y los datos del Auger
    for(int e = 0; e < EBINS; e++){ //esto podria ser kernel
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            float nEsp = 1.0*h_nEvSim[idx]/nSim; //numero de eventos promedio esperado en la distribucion isotropica
            int nObs = nEvAuger[idx];
            // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
            if(nObs != 0) prob[idx] = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp/nEvxE[e]); //? cual es el n de la binomial y por que  
            else prob[idx] = 1.0;
        }
    }
    ofstream archivo2("Resultados/pvalues.dat");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo2 << prob[e*ANGBINS+a] << " ";
        }
        archivo2 << endl;
    }
    archivo2.close();
    ofstream archivo3("Resultados/nEsp.dat");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo3 << 1.0*h_nEvSim[e*ANGBINS+a]/nSim << " ";
        }
        archivo3 << endl;
    }
    archivo3.close();

    // Calcula la probabilidad minima
    pvalue = 1.0;
    int eMin, aMin;
    for(int e = 0; e < EBINS; e++){ // THRUST
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            if(prob[idx] < pvalue) pvalue = prob[idx], eMin = e, aMin = a;
        }
    }

    cout << "P-value: " << pvalue << " en Eth=" << EBusq[eMin] << " y Ang=" << angBusq[aMin] << endl;
    cout << "Se observan " << nEvAuger[eMin*ANGBINS+aMin] << " eventos y se esperaban " << 1.0*h_nEvSim[eMin*ANGBINS+aMin]/nSim << endl;
}

__global__ void calcularHistogramas(unsigned int *nEvSims, int nEv, float *energias, float *EBusq, coordEc obj, int nSim){
    int idxSim = blockIdx.x;
    int idxEv = threadIdx.x + blockIdx.y * blockDim.x;
    if(idxSim >= nSim or idxEv >= nEv) return;

    // float E = energias[idxEv];
    // int e = min(E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
    // coordEc posTierra = angsIsotropicos();
    // float d = anguloEntreDosPuntos(obj, posTierra)*180/M_PI;
    // int angbin = angBin(d);
    if(angbin < ANGBINS) atomicAdd(&nEvSims[idxSim*EBINS*ANGBINS + e*ANGBINS + angbin],1);
}
__global__ void sumarCumulativoAngulos(unsigned int *vec, int nbins1, int nbins2, int nSim){
    int idxSim = blockIdx.x;
    int e = threadIdx.x;
    if(idxSim >= nSim or e >= nbins1) return;
    for(int a = 1; a < nbins2; a++) vec[idxSim*nbins1*nbins2 + e*nbins2 + a] += vec[idxSim*nbins1*nbins2 + e*nbins2 + (a-1)]; //sumo el angulo anterior
}
__global__ void sumarCumulativoEnergias(unsigned int *vec, int nbins1, int nbins2, int nSim){
    int idxSim = blockIdx.x;
    int a = threadIdx.x;
    if(idxSim >= nSim or a >= nbins2) return;
    for(int e = nbins1-2; e >= 0; e--) vec[idxSim*nbins1*nbins2 + e*nbins2 + a] += vec[idxSim*nbins1*nbins2 + (e+1)*nbins2 + a]; //sumo el threshold superior
}
void k_sumarCumulativo(unsigned int *vec, int nbins1, int nbins2, int nSim){ //THRUST
    sumarCumulativoAngulos<<<nSim,NUMTHREADS>>>(vec,nbins1,nbins2,nSim);
    CUDA_CALL(cudaDeviceSynchronize());
    sumarCumulativoEnergias<<<nSim,NUMTHREADS>>>(vec,nbins1,nbins2,nSim);
    CUDA_CALL(cudaDeviceSynchronize());
}
__global__ void sumarCumulativo(unsigned int *vec, int nbins1, int nbins2, int nSim){
    int idxSim = threadIdx.x + blockIdx.x * blockDim.x;
    if(idxSim >= nSim) return;
    for(int e = 0 ; e < nbins1 ; e++){ 
        for(int a = 1 ; a < nbins2 ; a++){
            vec[idxSim*nbins1*nbins2 + e*nbins2 + a] += vec[idxSim*nbins1*nbins2 + e*nbins2 + (a-1)]; //sumo el angulo anterior
        }
    }
    for(int a = 0 ; a < nbins2 ; a++){
        for(int e = nbins1-2 ; e >= 0 ; e--){
            vec[idxSim*nbins1*nbins2 + e*nbins2 + a] += vec[idxSim*nbins1*nbins2 + (e+1)*nbins2 + a]; //sumo el threshold superior
        }
    }
}

__global__ void sumarCumulativoAngulos(unsigned int *vec, int nbins1, int nbins2){
    int e = blockIdx.x*blockDim.x + threadIdx.x;
    if(e >= nbins1) return;
    for(int a = 1; a < nbins2; a++) vec[e*nbins2 + a] += vec[e*nbins2 + (a-1)]; //sumo el angulo anterior
}
__global__ void sumarCumulativoEnergias(unsigned int *vec, int nbins1, int nbins2){
    int a = blockIdx.x*blockDim.x + threadIdx.x;
    if(a >= nbins2) return;
    for(int e = nbins1-1; e >= 0; e--) vec[e*nbins2 + a] += vec[(e+1)*nbins2 + a]; //sumo el threshold superior
}
void k_sumarCumulativo(unsigned int *vec, int nbins1, int nbins2){ //THRUST
    sumarCumulativoAngulos<<<(nbins1+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(vec,nbins1,nbins2);
    cudaDeviceSynchronize();
    sumarCumulativoEnergias<<<(nbins2+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(vec,nbins1,nbins2);
    cudaDeviceSynchronize();
}
__global__ void calcularPostTrial(float *postTrial, unsigned int *nEvSims, float pvalue, float *probs, int nSim, int nSimBloque){
    int idxSim = threadIdx.x + blockIdx.x * blockDim.x;
    if(idxSim >= nSimBloque) return;
    // sumarCumulativo(nEvSims,EBINS,ANGBINS,nSim);  //! usar algebra lineal (F(x,y)=d^2/dxdy p(x,y), SPARSE) o Fourier
    //Comparacion entre la simulacion y los valores medios obtenidos en p-value
    float localMin = 1.0;
    float prob;
    for(int e = 0; e < EBINS; e++){ //! podria hacer esto kernel y usar shared memory entre bins de energia
        for(int a = 0; a < ANGBINS; a++){
            int nObs = nEvSims[idxSim*EBINS*ANGBINS + e*ANGBINS + a]; //! OJO: deberia ver que hago si nObs > nObsMax (seria raro que pase igual)
            prob = probs[nObs*EBINS*ANGBINS + e*ANGBINS + a];
            if(prob < localMin) localMin = prob;
        }
    }
    if(localMin <= pvalue) atomicAdd(&postTrial[0],1.0/nSim);
}
__global__ void precalcularProbBin(float *prob, int nObsMax, float *nEsp, int *nEvxE){ //aca nEvxE podria ser shared
    int e = blockIdx.x;
    int a = blockIdx.y;
    int nObs = threadIdx.x;
    if(nObs >= nObsMax) return;
    if(nObs != 0) prob[nObs*EBINS*ANGBINS + e*ANGBINS + a] = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp[e*ANGBINS + a]/nEvxE[e]);
    else prob[nObs*EBINS*ANGBINS + e*ANGBINS+a] = 1.0;
}

void Analisis::targetedPenalization(){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    // Cargo los datos promedios simulados
    float nEsp[EBINS*ANGBINS];
    ifstream archivo("Resultados/nEsp.dat");
    for(int e = 0; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            archivo >> nEsp[idx];
        }
    }
    archivo.close();
    float *d_nEsp;
    CUDA_CALL(cudaMalloc(&d_nEsp, EBINS*ANGBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_nEsp, nEsp, EBINS*ANGBINS*sizeof(float), cudaMemcpyHostToDevice));

    int nAuger = evsAuger.n;

    // Calculo el numero de eventos por bin de energia en los datos del Auger
    int nEvxE[EBINS] = {0}; //esto puede ir directamente en device en este caso
    calcularnEvxE(nEvxE, evsAuger.E, nAuger);
    int* d_nEvxE;
    CUDA_CALL(cudaMalloc(&d_nEvxE, EBINS*sizeof(int)));
    CUDA_CALL(cudaMemcpy(d_nEvxE, nEvxE, EBINS*sizeof(int), cudaMemcpyHostToDevice));

    float *probs;
    int nObsMax = 1024; //deberia chequear que este numero siempre sea suficiente (1024 porque es el numero max de threads por bloque)
    CUDA_CALL(cudaMalloc(&probs, nObsMax*EBINS*ANGBINS*sizeof(float)));
    dim3 numBlocks(EBINS,ANGBINS);
    precalcularProbBin<<<numBlocks,nObsMax>>>(probs, nObsMax, d_nEsp, d_nEvxE);
    CUDA_CALL(cudaDeviceSynchronize());

    // float *h_probs = new float[nObsMax*EBINS*ANGBINS];
    // CUDA_CALL(cudaMemcpy(h_probs, probs, nObsMax*EBINS*ANGBINS*sizeof(float), cudaMemcpyDeviceToHost));
    // ofstream archivo2("Resultados/probs.dat");
    // for(int i = 0; i < nObsMax; i++){
    //     archivo2 << "nObs: " << i << endl;
    //     for(int e = 0; e < EBINS; e++){
    //         for(int a = 0; a < ANGBINS; a++){
    //             archivo2 << h_probs[i*EBINS*ANGBINS + e*ANGBINS + a] << " ";
    //         }
    //         archivo2 << endl;
    //     }
    //     archivo2 << endl;
    // }

    float *d_energias;
    CUDA_CALL(cudaMalloc(&d_energias, nAuger*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_energias, evsAuger.E, nAuger*sizeof(float), cudaMemcpyHostToDevice));
    cout << "nAuger: " << nAuger << endl;

    float* d_EBusq;
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));

    //Loop sobre el numero de simulaciones isotropicas
    //los datos se guardan en un formato pensando en una matriz donde cada fila es la energia y las columnas los angulos

    //divido en bloques de 100000 para no tener problemas de memoria
    // Calculo del post-trial
    float *postTrial;
    CUDA_CALL(cudaMalloc(&postTrial, 1*sizeof(float)));
    CUDA_CALL(cudaMemset(postTrial, 0, 1*sizeof(float)));
    int numBloques = (nSim+99999)/100000;
    for(int b = 0; b < numBloques; b++){
        int nSimBloque = min(100000, nSim - b*100000);
        inicializarNumerosAleatorios(time(NULL) | b);
        unsigned int *nEvSims; //aca uso unsigned int por tema de memoria
        CUDA_CALL(cudaMalloc(&nEvSims, nSimBloque*EBINS*ANGBINS*sizeof(unsigned int)));
        CUDA_CALL(cudaMemset(nEvSims, 0, nSimBloque*EBINS*ANGBINS*sizeof(unsigned int)));
        dim3 threadsPerBlock(NUMTHREADS);
        dim3 numBlocks2(nSimBloque,(nAuger + NUMTHREADS - 1)/NUMTHREADS);
        calcularHistogramas<<<numBlocks2,threadsPerBlock>>>(nEvSims, nAuger, d_energias, d_EBusq, obj, nSimBloque);
        CUDA_CALL(cudaDeviceSynchronize());
        k_sumarCumulativo(nEvSims,EBINS,ANGBINS,nSimBloque); //sumo lo que falta (cumulativo)
        calcularPostTrial<<<(nSimBloque+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(postTrial, nEvSims, pvalue, probs, nSim, nSimBloque);
        CUDA_CALL(cudaDeviceSynchronize());
        CUDA_CALL(cudaFree(nEvSims));
    }

    float *h_postTrial = new float[1];
    CUDA_CALL(cudaMemcpy(h_postTrial, postTrial, 1*sizeof(float), cudaMemcpyDeviceToHost));

    cout << "Post-trial: " << h_postTrial[0] << endl;

    CUDA_CALL(cudaFree(d_energias));
    CUDA_CALL(cudaFree(d_EBusq));
    CUDA_CALL(cudaFree(d_nEvxE));
    CUDA_CALL(cudaFree(d_nEsp));
    CUDA_CALL(cudaFree(probs));
    CUDA_CALL(cudaFree(postTrial));
}

// __global__ void kernelPorRigidez(){
//     int p = blockIdx.z;
//     int sacados = 0;
//     for(int bin = 1; bin <= Nbinsth; bin++){
//         for(int i = 0; i < fracs[p]*evPorBin[bin] + 0.5; i++){
//             datosAuger_bin[bin].pop_back(), sacados++;
//         }
//     }
//     int nAuger_2 = nAuger - sacados;
//     int n_ = 0;
//     RayosCosmicos *datosAuger = new RayosCosmicos();
//     evsAuger.n = nAuger_2;
//     evsAuger.E = new float[nAuger_2];
//     evsAuger.th = new float[nAuger_2];
//     evsAuger.posTierra = new coordEc[nAuger_2];
//     for(int bin = 0; bin <= Nbinsth; bin++){
//         for(int i = 0; i < datosAuger_bin[bin].size(); i++){
//             evsAuger.E[n_] = datosAuger_bin[bin][i].E;
//             evsAuger.th[n_] = datosAuger_bin[bin][i].th;
//             evsAuger.posTierra[n_] = datosAuger_bin[bin][i].posTierra;
//             n_++;
//         }
//     }
//     float *d_energias;
//     CUDA_CALL(cudaMalloc(&d_energias, nAuger_2*sizeof(float)));
//     CUDA_CALL(cudaMemcpy(d_energias, evsAuger.E, nAuger_2*sizeof(float), cudaMemcpyHostToDevice));
//     calcularFraccionVerticales(evsAuger.th, nAuger_2); //esto me daria problemas porque cada p tiene frac distinta
//     RayoCosmico *d_evAuger;
//     CUDA_CALL(cudaMalloc(&d_evAuger, nAuger_2*sizeof(RayoCosmico)));
//     CUDA_CALL(cudaDeviceSynchronize());
//     CUDA_CALL(cudaMemcpy(d_evAuger, datosAuger, nAuger_2*sizeof(RayoCosmico), cudaMemcpyHostToDevice));
//     int nEvxE_2[EBINS]; //temporal
//     for(int i = 0; i < EBINS; i++) nEvxE_2[i] = 0;
//     calcularnEvxE(nEvxE_2,evsAuger.E,nAuger_2);
//     int *nEvAuger_2 = new int[EBINS*ANGBINS]();
//     separarEventos(obj, datosAuger, nEvAuger_2);
//     hist *nEvSim;
//     CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(hist)));
//     CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(hist)));
//     int numThreads = 256; //ver de variar este num
//     dim3 threadsPerBlock(numThreads);
//     dim3 numBlocks(nSim,(nAuger + numThreads - 1)/numThreads);
//     calcularHistograma<<<numBlocks,threadsPerBlock>>>(nAuger_2, d_energias, nEvSim, d_EBusq, obj);
//     cudaDeviceSynchronize();
//     hist *h_nEvSim = new hist[EBINS*ANGBINS];
//     CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(hist), cudaMemcpyDeviceToHost));
//     sumarCumulativo(h_nEvSim,EBINS,ANGBINS);
//     int ebin_pv = pv.Eth - EBusq[0];
//     int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
//     int idx = ebin_pv*ANGBINS + angbin;
//     float nEsp = 1.0*h_nEvSim[idx]/nSim;
//     int nObs = nEvAuger_2[idx];
//     float pvalue_2;
//     if(nObs != 0) pvalue_2 = binomialProbabilityGreaterThan(nEvxE_2[ebin_pv], nObs, nEsp/nEvxE_2[ebin_pv]);
//     else pvalue_2 = 1.0;
//     cout << "Porcentaje: " << 100.0*sacados/N << "% | nEv: " << nAuger_2 << " | p-value: " << pvalue_2 << endl;
//     cout << "nEsp: " << nEsp << " | nObs: " << nObs << endl;
//     archivo2 << 1.0*sacados/N << " " << pvalue_2 << endl;
//     free(datosAuger);
//     CUDA_CALL(cudaFree(d_evAuger));
//     CUDA_CALL(cudaFree(nEvSim));
//     free(nEvAuger_2);
// }

void Analisis::porRigidez(){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    // Cargo los datos que tienen la info de rigidez
    ifstream archivo("../Datos/AixNet/datos2022_38EeV_R_10.dat");
    float ra, dec, E, R, th;
    int binth;
    int Nbinsth = 10; //la cantidad de bins que separo en sen2(th)
    vector<RayoCosmico> datosAuger_bin[Nbinsth+1];
    int nAuger = 0;
    while(archivo >> ra >> dec >> E >> R >> th >> binth){
        RayoCosmico rc;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        datosAuger_bin[binth].push_back(rc);
        nAuger++; //! ojo que esto deberia ver que no se solape con cargarDatosAuger();
    }
    cout << "Numero de eventos total: " << nAuger << endl;
    int N = nAuger - datosAuger_bin[0].size();
    cout << "Datos con rigidez: " << N << endl;

    int evPorBin[Nbinsth+1];
    for(int i = 0; i <= Nbinsth; i++) evPorBin[i] = datosAuger_bin[i].size();

    float* d_EBusq;
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));

    pvalueData pv = {2.1e-7, 38.0, 27.0}; //!

    ofstream archivo2("Resultados/AixNet/pvalues_R_10.dat");
    //loop sobre porcentaje de livianos que voy a descartar
    int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque
    vector<float> fracs = {0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0};
    for(int p = 0; p < fracs.size(); p++){
        // Saco fracs[p] eventos de cada bin (= a sacar fracs[p] del total)
        if(p != 0){ //! no me gusta todo esto asi, ver de mejorar
            for(int bin = 1; bin <= Nbinsth; bin++){
                for(int i = std::round(fracs[p-1]*evPorBin[bin]); i < std::round(fracs[p]*evPorBin[bin]); i++){
                    if(datosAuger_bin[bin].size() != 0) datosAuger_bin[bin].pop_back(), sacados++;
                }
            }
        }
        // Me armo la nueva estructura de RayosCosmicos para calcular el histograma
        int nAuger2 = nAuger - sacados;
        int n_ = 0;
        RayosCosmicos datosAuger;
        datosAuger.n = nAuger2;
        datosAuger.E = new float[nAuger2];
        datosAuger.th = new float[nAuger2];
        datosAuger.posTierra = new coordEc[nAuger2];
        for(int bin = 0; bin <= Nbinsth; bin++){
            for(int i = 0; i < datosAuger_bin[bin].size(); i++){
                datosAuger.E[n_] = datosAuger_bin[bin][i].E;
                datosAuger.th[n_] = datosAuger_bin[bin][i].th;
                datosAuger.posTierra[n_] = datosAuger_bin[bin][i].posTierra;
                n_++;
            }
        }
        float *d_energias;
        CUDA_CALL(cudaMalloc(&d_energias, nAuger2*sizeof(float)));
        CUDA_CALL(cudaMemcpy(d_energias, datosAuger.E, nAuger2*sizeof(float), cudaMemcpyHostToDevice));
        calcularFraccionVerticales(datosAuger.th, nAuger2);
        int *nEvAuger2 = new int[EBINS*ANGBINS]();
        separarEventos(obj, datosAuger, nEvAuger2);
        hist *nEvSim;
        CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(hist)));
        CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(hist)));
        dim3 threadsPerBlock(NUMTHREADS);
        dim3 numBlocks(nSim,(nAuger + NUMTHREADS - 1)/NUMTHREADS);
        calcularHistograma<<<numBlocks,threadsPerBlock>>>(nAuger2, d_energias, nEvSim, d_EBusq, obj);
        CUDA_CALL(cudaDeviceSynchronize());

        // Copio al host
        hist *h_nEvSim = new hist[EBINS*ANGBINS];
        CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(hist), cudaMemcpyDeviceToHost));
        sumarCumulativo(h_nEvSim,EBINS,ANGBINS);
        // Calculo la prob de este histograma en el punto de interes
        int nEvxE2[EBINS]; //temporal
        for(int i = 0; i < EBINS; i++) nEvxE2[i] = 0;
        calcularnEvxE(nEvxE2,datosAuger.E,nAuger2);
        int ebin_pv = pv.Eth - EBusq[0];
        int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
        int idx = ebin_pv*ANGBINS + angbin;
        float nEsp = 1.0*h_nEvSim[idx]/nSim;
        int nObs = nEvAuger2[idx];
        float pvalue2;
        if(nObs != 0) pvalue2 = binomialProbabilityGreaterThan(nEvxE2[ebin_pv], nObs, nEsp/nEvxE2[ebin_pv]);
        else pvalue2 = 1.0;
        cout << "Porcentaje: " << 100.0*sacados/N << "% | nEv: " << nAuger2 << " | p-value: " << pvalue2 << endl;
        cout << "nEsp: " << nEsp << " | nObs: " << nObs << endl;
        archivo2 << 1.0*sacados/N << " " << pvalue2 << endl;
        CUDA_CALL(cudaFree(d_energias));
        CUDA_CALL(cudaFree(nEvSim));
        free(nEvAuger2);
    }
    archivo2.close();
}
