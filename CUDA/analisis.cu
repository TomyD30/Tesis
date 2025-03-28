/*
    Codigo que va a contener todos los analisis
*/

#include "analisis.cuh"

RayosCosmicos* Analisis::cargarDatosAuger(string NarchivoAuger, float Emin){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    float ra, dec, th, E;
    vector<RayoCosmico> aux;
    while(archivoAuger >> ra >> dec >> th >> E){
        if(E < Emin) break;
        nAuger++;
        RayoCosmico rc({ang_a_rad(ra), ang_a_rad(dec)}, E, ang_a_rad(th));
        aux.push_back(rc);
    }
    archivoAuger.close();
    RayosCosmicos *evsAuger = new RayosCosmicos();
    evsAuger->n = nAuger;
    evsAuger->E = new float[nAuger];
    evsAuger->th = new float[nAuger];
    evsAuger->posTierra = new coordEc[nAuger];
    for(int i = 0; i < nAuger; i++){
        evsAuger->E[i] = aux[i].E;
        evsAuger->th[i] = aux[i].th;
        evsAuger->posTierra[i] = aux[i].posTierra;
    }
    return evsAuger;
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

__host__ __device__ void Analisis::separarEventos(coordEc obj, RayosCosmicos *evsAuger, int *nEvxEyA){ //! podria ser kernel, pero no se si me conviene porque despues esto lo copio en un archivo
    for(int i = 0; i < nAuger; i++){
        float d = anguloEntreDosPuntos(obj, evsAuger->posTierra[i])*180/M_PI;
        int angbin = angBin(d);
        int ebin = min(evsAuger->E[i] - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        int idx = ebin*ANGBINS + angbin;
        if(angbin < ANGBINS) nEvxEyA[idx]++;
    }
    // sumo lo que falta (cumulativo)
    sumarCumulativo(nEvxEyA,EBINS,ANGBINS);
}

Analisis::Analisis(int nSim){
    this->nSim = nSim;
    nAuger = 0;
    for(int i = 0; i < EBINS; i++) nEvxE[i] = 0;
    simulacion = Simulacion();
}

__global__ void calcularHistograma(int nAuger, float *energias, datoSims *nEvSim, float *EBusq, coordEc obj, int nSim){ //! generalizar calculo de histogramas
    int idEv = blockIdx.y*blockDim.x + threadIdx.x;
    if(idEv < nAuger){
        float E = energias[idEv]; //! Ver de usar shared memory aca
        int e = min(E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        coordEc posTierra = angsIsotropicos(); //! se podra optimizar algo aca?
        float d = anguloEntreDosPuntos(obj, posTierra)*180/M_PI;
        int angbin = angBin(d);
        if(angbin < ANGBINS) atomicAdd(&nEvSim[e*ANGBINS + angbin],1);
    }
}

// (Por ahora) Solo Cen A
void Analisis::targetedPValue(RayosCosmicos *datosAuger){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    // Paso datos de energias y angulos a device
    nAuger = datosAuger->n;
    cout << "nAuger: " << nAuger << endl;
    float *d_energias;
    CUDA_CALL(cudaMalloc(&d_energias, nAuger*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_energias, datosAuger->E, nAuger*sizeof(float), cudaMemcpyHostToDevice));
    // coordEc *d_posiciones;
    // CUDA_CALL(cudaMalloc(&d_posiciones, nAuger*sizeof(coordEc)));
    // CUDA_CALL(cudaMemcpy(d_posiciones, datosAuger->posTierra, nAuger*sizeof(coordEc), cudaMemcpyHostToDevice));

    int *nEvAuger = new int[EBINS*ANGBINS](); //guarda el numero de eventos observados por el Auger por cada bin de energia y angulo
    separarEventos(obj, datosAuger, nEvAuger);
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
    datoSims *nEvSim; //guarda el numero de eventos simulados por cada bin de energia y angulo
    CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(datoSims)));
    CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(datoSims)));

    float* d_EBusq;
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));

    calcularFraccionVerticales(datosAuger->th, nAuger);

    //Loop sobre el numero de simulaciones isotropicas
    int numThreads = 256; //ver de variar este num y definirlo como global
    dim3 threadsPerBlock(numThreads);
    dim3 numBlocks(nSim,(nAuger + numThreads - 1)/numThreads); //si me quedo con esto, deberia hacer algo que me eliga inteligentemente la cantidad de bloques para no tener problemas
    calcularHistograma<<<numBlocks,threadsPerBlock>>>(nAuger, d_energias, nEvSim, d_EBusq, obj, nSim);
    CUDA_CALL(cudaDeviceSynchronize());

    datoSims *h_nEvSim = new datoSims[EBINS*ANGBINS]; //esto es temporal, se que es mejor hacer todo en el device
    CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(datoSims), cudaMemcpyDeviceToHost));
    // cudaFree(nEvSim);
    // sumo lo que falta (cumulativo)
    sumarCumulativo(h_nEvSim,EBINS,ANGBINS);

    int *nEvxE = new int[EBINS]();
    calcularnEvxE(nEvxE, datosAuger->E, nAuger);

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

    pvalue = 1.0;
    int eMin, aMin;
    //Calcula la probabilidad minima
    for(int e = 0; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            if(prob[idx] < pvalue) pvalue = prob[idx], eMin = e, aMin = a;
        }
    }

    cout << "P-value: " << pvalue << " en Eth=" << EBusq[eMin] << " y Ang=" << angBusq[aMin] << endl;
    cout << "Se observan " << nEvAuger[eMin*ANGBINS+aMin] << " eventos y se esperaban " << 1.0*h_nEvSim[eMin*ANGBINS+aMin]/nSim << endl;
}

__global__ void kernelPostTrial(int **nEvSimArray, int nAuger, RayoCosmico *evAuger, float *EBusq, coordEc obj, int nSim){
    int idxSim = blockIdx.x;
    int idxEv = threadIdx.x + blockIdx.y * blockDim.x;
    if(idxSim >= nSim or idxEv >= nAuger) return;

    int *nEvSim = nEvSimArray[idxSim];
    float E = evAuger[idxEv].E;
    int e = min(E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
    coordEc posTierra = angsIsotropicos();
    float d = anguloEntreDosPuntos(obj, posTierra)*180/M_PI;
    int angbin = angBin(d);
    if(angbin < ANGBINS) atomicAdd(&nEvSim[e*ANGBINS + angbin],1); //primero solo sumo en el bin limite y despues sumo lo que falta
}
//! separo la funcion en 2 porque si no no puedo sumar cumulativo (preguntar esto)
__global__ void kernelPostTrial_2(float *postTrial, int **nEvSimArray, float pvalue, float *nEsp, int *nEvxE, int nSim){
    int idxSim = threadIdx.x + blockIdx.x * blockDim.x;
    if(idxSim >= nSim) return;
    int *nEvSim = nEvSimArray[idxSim];
    sumarCumulativo(nEvSim,EBINS,ANGBINS);  //! usar algebra lineal (F(x,y)=d^2/dxdy p(x,y), SPARSE) o Fourier
    // //Comparacion entre la simulacion y los valores medios obtenidos en p-value
    // float localMin = 1.0;
    // float prob;
    // for(int e = 0; e < EBINS; e++){ //! podria hacer esto kernel y usar shared memory entre bins de energia
    //     for(int a = 0; a < ANGBINS; a++){
    //         int nObs = nEvSim[e*ANGBINS + a]; 
    //         // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
    //         // if(nObs != 0) prob = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp[e*ANGBINS + a]/nEvxE[e]); //? cual es el n de la binomial y por que  
    //         // else prob = 1.0;
    //         prob = 1.0;
    //         if(prob < localMin) localMin = prob;
    //     }
    // }
    // if(localMin <= pvalue) atomicAdd(&postTrial[0],1.0/nSim);
}
// void PostTrial_3(){
//     //Comparacion entre la simulacion y los valores medios obtenidos en p-value
//     float localMin = 1.0;
//     float prob;
//     for(int e = 0; e < EBINS; e++){ //! podria hacer esto kernel y usar shared memory entre bins de energia
//         for(int a = 0; a < ANGBINS; a++){
//             int nObs = nEvSim[e*ANGBINS + a]; 
//             // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
//             // if(nObs != 0) prob = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp[e*ANGBINS + a]/nEvxE[e]); //? cual es el n de la binomial y por que  
//             // else prob = 1.0;
//             prob = 1.0;
//             if(prob < localMin) localMin = prob;
//         }
//     }
//     if(localMin <= pvalue) atomicAdd(&postTrial[0],1.0/nSim);
// }

void Analisis::targetedPenalization(RayosCosmicos *datosAuger){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    float nEsp[EBINS*ANGBINS];
    ifstream archivo("Resultados/nEsp.dat");
    for(int e = 0; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            archivo >> nEsp[idx];
        }
    }

    float *d_nEsp;
    CUDA_CALL(cudaMalloc(&d_nEsp, EBINS*ANGBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_nEsp, nEsp, EBINS*ANGBINS*sizeof(float), cudaMemcpyHostToDevice));

    RayoCosmico *d_evAuger;
    CUDA_CALL(cudaMalloc(&d_evAuger, nAuger*sizeof(RayoCosmico)));
    CUDA_CALL(cudaMemcpy(d_evAuger, datosAuger, nAuger*sizeof(RayoCosmico), cudaMemcpyHostToDevice));
    cout << "nAuger: " << nAuger << endl;

    float* d_EBusq;
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));

    int* d_nEvxE;
    CUDA_CALL(cudaMalloc(&d_nEvxE, EBINS*sizeof(int)));
    CUDA_CALL(cudaMemcpy(d_nEvxE, nEvxE, EBINS*sizeof(int), cudaMemcpyHostToDevice));

    //Loop sobre el numero de simulaciones isotropicas
    //los datos se guardan en un formato pensando en una matriz donde cada fila es la energia y las columnas los angulos
    int **d_nEvSimArray;
    cudaMalloc(&d_nEvSimArray, nSim * sizeof(int*));
    for (int i = 0; i < nSim; i++) {
        int *d_nEvSim;
        cudaMalloc(&d_nEvSim, EBINS * ANGBINS * sizeof(int));
        cudaMemset(d_nEvSim, 0, EBINS * ANGBINS * sizeof(int));
        cudaMemcpy(&d_nEvSimArray[i], &d_nEvSim, sizeof(int*), cudaMemcpyHostToDevice);
    }
    int numThreads = 256; //ver de variar este num y definirlo como global
    dim3 threadsPerBlock(numThreads);
    dim3 numBlocks(nSim,(nAuger + numThreads - 1)/numThreads);
    kernelPostTrial<<<numBlocks,threadsPerBlock>>>(d_nEvSimArray, nAuger, d_evAuger, d_EBusq, obj, nSim);
    CUDA_CALL(cudaDeviceSynchronize());

    float *postTrial;
    CUDA_CALL(cudaMalloc(&postTrial, 1*sizeof(float)));
    CUDA_CALL(cudaMemset(postTrial, 0, 1*sizeof(float)));
    kernelPostTrial_2<<<(nSim+numThreads-1)/numThreads,numThreads>>>(postTrial, d_nEvSimArray, pvalue, d_nEsp, d_nEvxE, nSim);
    CUDA_CALL(cudaDeviceSynchronize());

    float *h_postTrial = new float[1];
    CUDA_CALL(cudaMemcpy(h_postTrial, postTrial, 1*sizeof(float), cudaMemcpyDeviceToHost));

    cout << "Post-trial: " << h_postTrial[0] << endl;
}

void Analisis::calcularnEvxE(int* nEvxE, float *energias, int nEv){
    //cuento cuantos eventos hay por bin de energia, teniendo en cuenta que no estan ordenados por energia
    for(int i = 0; i < nEv; i++){
        int ebin = min(energias[i] - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        for(int e = 0; e <= ebin; e++) nEvxE[e]++;
    }
}

void Analisis::porRigidez(){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    ifstream archivo("../Datos/AixNet/datos2022_38EeV_R_10.dat");
    float ra, dec, E, R, th;
    int binth;
    int Nbinsth = 10; //la cantidad de bins que separo en sen2(th)
    vector<RayoCosmico> datosAuger_bin[Nbinsth+1];
    while(archivo >> ra >> dec >> E >> R >> th >> binth){
        // if(E < 41.0) continue;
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
        if(p != 0){ //! no me gusta todo esto asi, ver de mejorar
            for(int bin = 1; bin <= Nbinsth; bin++){
                for(int i = std::round(fracs[p-1]*evPorBin[bin]); i < std::round(fracs[p]*evPorBin[bin]); i++){
                    if(datosAuger_bin[bin].size() != 0) datosAuger_bin[bin].pop_back(), sacados++;
                }
            }
        }
        int nAuger_2 = nAuger - sacados;
        int n_ = 0;
        RayosCosmicos *datosAuger = new RayosCosmicos();
        datosAuger->n = nAuger_2;
        datosAuger->E = new float[nAuger_2];
        datosAuger->th = new float[nAuger_2];
        datosAuger->posTierra = new coordEc[nAuger_2];
        for(int bin = 0; bin <= Nbinsth; bin++){
            for(int i = 0; i < datosAuger_bin[bin].size(); i++){
                datosAuger->E[n_] = datosAuger_bin[bin][i].E;
                datosAuger->th[n_] = datosAuger_bin[bin][i].th;
                datosAuger->posTierra[n_] = datosAuger_bin[bin][i].posTierra;
                n_++;
            }
        }
        float *d_energias;
        CUDA_CALL(cudaMalloc(&d_energias, nAuger_2*sizeof(float)));
        CUDA_CALL(cudaMemcpy(d_energias, datosAuger->E, nAuger_2*sizeof(float), cudaMemcpyHostToDevice));
        calcularFraccionVerticales(datosAuger->th, nAuger_2);
        RayoCosmico *d_evAuger;
        CUDA_CALL(cudaMalloc(&d_evAuger, nAuger_2*sizeof(RayoCosmico)));
        CUDA_CALL(cudaDeviceSynchronize());
        CUDA_CALL(cudaMemcpy(d_evAuger, datosAuger, nAuger_2*sizeof(RayoCosmico), cudaMemcpyHostToDevice));
        int nEvxE_2[EBINS]; //temporal
        for(int i = 0; i < EBINS; i++) nEvxE_2[i] = 0;
        calcularnEvxE(nEvxE_2,datosAuger->E,nAuger_2);
        int *nEvAuger_2 = new int[EBINS*ANGBINS]();
        separarEventos(obj, datosAuger, nEvAuger_2);
        datoSims *nEvSim;
        CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(datoSims)));
        CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(datoSims)));
        int numThreads = 256; //ver de variar este num
        dim3 threadsPerBlock(numThreads);
        dim3 numBlocks(nSim,(nAuger + numThreads - 1)/numThreads);
        calcularHistograma<<<numBlocks,threadsPerBlock>>>(nAuger_2, d_energias, nEvSim, d_EBusq, obj, nSim);
        cudaDeviceSynchronize();
        datoSims *h_nEvSim = new datoSims[EBINS*ANGBINS];
        CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(datoSims), cudaMemcpyDeviceToHost));
        sumarCumulativo(h_nEvSim,EBINS,ANGBINS);
        int ebin_pv = pv.Eth - EBusq[0];
        int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
        int idx = ebin_pv*ANGBINS + angbin;
        float nEsp = 1.0*h_nEvSim[idx]/nSim;
        int nObs = nEvAuger_2[idx];
        float pvalue_2;
        if(nObs != 0) pvalue_2 = binomialProbabilityGreaterThan(nEvxE_2[ebin_pv], nObs, nEsp/nEvxE_2[ebin_pv]);
        else pvalue_2 = 1.0;
        cout << "Porcentaje: " << 100.0*sacados/N << "% | nEv: " << nAuger_2 << " | p-value: " << pvalue_2 << endl;
        cout << "nEsp: " << nEsp << " | nObs: " << nObs << endl;
        archivo2 << 1.0*sacados/N << " " << pvalue_2 << endl;
        free(datosAuger);
        CUDA_CALL(cudaFree(d_evAuger));
        CUDA_CALL(cudaFree(nEvSim));
        free(nEvAuger_2);
    }
    archivo2.close();
}



//philox para generar numeros aleatorios
//https://docs.nvidia.com/cuda/curand/device-api-overview.html
/*
Idea para llenar el histograma: mandar los ~2600 hilos para llenar el histograma
y puedo mandar nSim*2600 en total y que cada uno sume a la simulacion correspondiente

Puedo usar shared memory
*/