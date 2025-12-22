/*
    Codigo que va a contener todos los analisis
*/

#include "analisis.cuh"

Analisis::Analisis(coordEc posObjeto, string nombreObjeto) : obj(posObjeto), nombreObjeto(nombreObjeto){
    cout << "Analisis Targeted con objeto de interes: "<< nombreObjeto << " (" << obj.ra << ", " << obj.dec << ")" << endl;
    // Inicializacion en device
    CUDA_CALL(cudaMalloc(&d_angBusq, ANGBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_angBusq, angBusq, ANGBINS*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));
}

void Analisis::cargarDatosAuger(string NarchivoAuger, float Emin){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    else{
        cout << "Archivo del Auger cargado: " << NarchivoAuger << endl;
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

__global__ void calcularHistograma(int nEv, float *energias, histG *nEvSim, float *EBusq, coordEc obj){ //! generalizar calculo de histogramas
    int idEv = blockIdx.y*blockDim.x + threadIdx.x;
    if(idEv >= nEv) return;
    float E = energias[idEv]; //! Ver de usar shared memory aca (no hace falta xq solo hago una lectura)
    int e = min(E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
    coordEc posTierra = angsIsotropicos(); //! se podra optimizar algo aca?
    float d = anguloEntreDosPuntos(obj, posTierra)*180/M_PI;
    int angbin = angBin(d);
    if(angbin < ANGBINS) atomicAdd(&nEvSim[e*ANGBINS + angbin],1);
}

void Analisis::pvalueAprox(int nSim, bool penalizar, int nSimPost, string guardarEn){
    crearCarpeta(guardarEn);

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
    ofstream archivo(guardarEn + "nObs.dat");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo << nEvAuger[e*ANGBINS+a] << " ";
        }
        archivo << endl;
    }
    archivo.close();

    double prob[EBINS*ANGBINS]; //guarda las probabilidades de que los eventos medidos por el Auger sean observados asumiendo una dist isotropica, por cada bin de energia y angulo

    //los datos se guardan en un formato pensando en una matriz donde cada fila es la energia y las columnas los angulos
    //OJO: deberia chequear que no se pase del limite del int maximo
    histG *nEvSim; //guarda el numero de eventos simulados por cada bin de energia y angulo
    CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(histG)));
    CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(histG)));

    // Calculo la fraccion de eventos verticales que hay en los datos
    calcularFraccionVerticales(evsAuger.th, nAuger);

    // Loop sobre el numero de simulaciones isotropicas
    dim3 threadsPerBlock(NUMTHREADS);
    dim3 numBlocks(nSim,(nAuger + NUMTHREADS - 1)/NUMTHREADS); //si me quedo con esto, deberia hacer algo que me eliga inteligentemente la cantidad de bloques para no tener problemas
    calcularHistograma<<<numBlocks,threadsPerBlock>>>(nAuger, d_energias, nEvSim, d_EBusq, obj);
    CUDA_CALL(cudaDeviceSynchronize());
    kernels::sumarCumulativo(nEvSim,EBINS,ANGBINS); //sumo lo que falta (cumulativo)

    // Copio el histograma obtenido al host (tengo que escribirlo en un archivo)
    histG *h_nEvSim = new histG[EBINS*ANGBINS]; //esto es temporal, se que es mejor hacer todo en el device
    CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(histG), cudaMemcpyDeviceToHost));
    cudaFree(nEvSim);

    // Calculo el numero de eventos por bin de energia en los datos del Auger
    int *nEvxE = new int[EBINS]();
    calcularnEvxE(nEvxE, evsAuger.E, nAuger);
    
    // Comparacion entre simulaciones y los datos del Auger
    for(int e = 0; e < EBINS; e++){ //esto podria ser kernel
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            double nEsp = 1.0*h_nEvSim[idx]/nSim; //numero de eventos promedio esperado en la distribucion isotropica
            int nObs = nEvAuger[idx];
            // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
            if(nObs != 0) prob[idx] = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp/nEvxE[e]); //? cual es el n de la binomial y por que  
            else prob[idx] = 1.0;
        }
    }
    ofstream archivo2(guardarEn + "pvaluesAprox.dat");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS-1; a++){
            archivo2 << prob[e*ANGBINS+a] << " ";
        }
        archivo2 << prob[e*ANGBINS+ANGBINS-1] << endl; //para no tener un espacio de mas al final de la linea
        archivo2 << endl;
    }
    archivo2.close();
    ofstream archivo3(guardarEn + "nEspAprox.dat");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo3 << 1.0*h_nEvSim[e*ANGBINS+a]/nSim << " ";
        }
        archivo3 << endl;
    }
    archivo3.close();

    // Calcula la probabilidad minima
    double pvalue = 1.0;
    int eMin, aMin;
    for(int e = 0; e < EBINS; e++){ // THRUST
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            if(prob[idx] < pvalue) pvalue = prob[idx], eMin = e, aMin = a;
        }
    }

    double postTrial = 0.0;
    if(penalizar){
        float nEsp[EBINS*ANGBINS];
        for(int idx = 0; idx < EBINS*ANGBINS; idx++) nEsp[idx] = 1.0*h_nEvSim[idx]/nSim;
        postTrial = penalizacionAprox(nSimPost, pvalue, nEsp, evsAuger);
    }

    cout << "P-value: " << pvalue << " en Eth=" << EBusq[eMin] << " y Ang=" << angBusq[aMin] << endl;
    cout << "Se observan " << nEvAuger[eMin*ANGBINS+aMin] << " eventos y se esperaban " << 1.0*h_nEvSim[eMin*ANGBINS+aMin]/nSim << endl;
    cout << "Numero de eventos con E>=" << EBusq[eMin] << ": " << nEvxE[eMin] << endl;
    if(penalizar) cout << "Post-trial: " << postTrial << endl;

    ofstream archivoResultado(guardarEn + nombreObjeto + "_Aprox.txt");
    archivoResultado << "P-value: " << pvalue << " en Eth=" << EBusq[eMin] << " y Ang=" << angBusq[aMin] << endl;
    archivoResultado << "Se observan " << nEvAuger[eMin*ANGBINS+aMin] << " eventos y se esperaban " << 1.0*h_nEvSim[eMin*ANGBINS+aMin]/nSim << endl;
    archivoResultado << "Numero de eventos con E>=" << EBusq[eMin] << ": " << nEvxE[eMin] << endl;
    if(penalizar) archivoResultado << "Post-trial: " << postTrial << endl;

}

__global__ void precalcularProbBin(float *probs, int nObsMax, const float *nEsp, int *nEvxE){ //aca nEvxE podria ser shared
    int e = blockIdx.x;
    int a = blockIdx.y;
    int nObs = threadIdx.x;
    if(nObs >= nObsMax) return;
    if(nObs != 0) probs[nObs*EBINS*ANGBINS + e*ANGBINS + a] = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp[e*ANGBINS + a]/nEvxE[e]);
    else probs[nObs*EBINS*ANGBINS + e*ANGBINS+a] = 1.0;
}
__global__ void calcularHistogramas(hist *nEvSims, int nEv, float *energias, float *EBusq, coordEc obj, int nSim){
    int idxSim = blockIdx.x;
    int idxEv = threadIdx.x + blockIdx.y * blockDim.x;
    if(idxSim >= nSim or idxEv >= nEv) return;

    float E = energias[idxEv];
    int e = min(E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
    coordEc posTierra = angsIsotropicos();
    float d = anguloEntreDosPuntos(obj, posTierra)*180/M_PI;
    int angbin = angBin(d);
    if(angbin < ANGBINS) atomicAdd(&nEvSims[idxSim*EBINS*ANGBINS + e*ANGBINS + angbin],1);
}
__global__ void contarPostSims(int *postSims, hist *nEvSims, double pvalue, float *probs, int nSim){
    int idxSim = threadIdx.x + blockIdx.x * blockDim.x;
    if(idxSim >= nSim) return;
    // sumarCumulativo(nEvSims,EBINS,ANGBINS,nSim);  //! usar algebra lineal (F(x,y)=d^2/dxdy p(x,y), SPARSE) o Fourier
    //Comparacion entre la simulacion y los valores medios obtenidos en p-value
    double localMin = 1.0;
    float prob;
    for(int e = 0; e < EBINS; e++){ //! podria hacer esto kernel y usar shared memory entre bins de energia
        for(int a = 0; a < ANGBINS; a++){
            int nObs = nEvSims[idxSim*EBINS*ANGBINS + e*ANGBINS + a]; //! OJO: deberia ver que hago si nObs > nObsMax (seria raro que pase igual)
            prob = probs[nObs*EBINS*ANGBINS + e*ANGBINS + a];
            if(prob < localMin) localMin = prob;
        }
    }
    if(localMin <= pvalue) atomicAdd(&postSims[0],1);
}

__global__ void contarSims(hist *nEvSims, int nSim, int *nEvAuger, int *conteo){
    int idxSim = threadIdx.x + blockIdx.x * blockDim.x;
    if(idxSim >= nSim) return;
    for(int e = 0; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            if(nEvSims[idxSim*EBINS*ANGBINS + e*ANGBINS + a] >= nEvAuger[e*ANGBINS + a]) atomicAdd(&conteo[e*ANGBINS + a],1);
        }
    }
}

void Analisis::pvalue(int nSim){
// Paso datos de energias y angulos a device
    int nAuger = evsAuger.n;
    cout << "nAuger: " << nAuger << endl;
    float *d_energias;
    CUDA_CALL(cudaMalloc(&d_energias, nAuger*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_energias, evsAuger.E, nAuger*sizeof(float), cudaMemcpyHostToDevice));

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
    int *d_nEvAuger;
    CUDA_CALL(cudaMalloc(&d_nEvAuger, EBINS*ANGBINS*sizeof(int)));
    CUDA_CALL(cudaMemcpy(d_nEvAuger, nEvAuger, EBINS*ANGBINS*sizeof(int), cudaMemcpyHostToDevice));

    int *conteo;
    CUDA_CALL(cudaMalloc(&conteo, EBINS*ANGBINS*sizeof(int)));
    CUDA_CALL(cudaMemset(conteo, 0, EBINS*ANGBINS*sizeof(int)));

    int nSimPorBloque = 100000;
    int numBloques = (nSim+nSimPorBloque-1)/nSimPorBloque;
    for(int b = 0; b < numBloques; b++){
        if(b % (numBloques/10) == 0) barraProgreso(b,numBloques);
        int nSimBloque = min(nSimPorBloque, nSim - b*nSimPorBloque);
        inicializarNumerosAleatorios(time(NULL) | b);
        hist *nEvSims; //aca uso unsigned int por tema de memoria
        CUDA_CALL(cudaMalloc(&nEvSims, nSimBloque*EBINS*ANGBINS*sizeof(hist)));
        CUDA_CALL(cudaMemset(nEvSims, 0, nSimBloque*EBINS*ANGBINS*sizeof(hist)));
        dim3 threadsPerBlock(NUMTHREADS);
        dim3 numBlocks2(nSimBloque,(nAuger + NUMTHREADS - 1)/NUMTHREADS);
        calcularHistogramas<<<numBlocks2,threadsPerBlock>>>(nEvSims, nAuger, d_energias, d_EBusq, obj, nSimBloque);
        CUDA_CALL(cudaDeviceSynchronize());
        kernels::sumarCumulativo(nEvSims,EBINS,ANGBINS,nSimBloque); //sumo lo que falta (cumulativo)
        contarSims<<<(nSimBloque+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(nEvSims, nSimBloque, d_nEvAuger, conteo);
        CUDA_CALL(cudaDeviceSynchronize());
        CUDA_CALL(cudaFree(nEvSims));
    }
    barraProgreso(numBloques,numBloques);

    hist *h_conteo = new hist[EBINS*ANGBINS];
    CUDA_CALL(cudaMemcpy(h_conteo, conteo, EBINS*ANGBINS*sizeof(hist), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(conteo));


    // Comparacion entre simulaciones y los datos del Auger
    float prob[EBINS*ANGBINS]; //guarda las probabilidades de que los eventos medidos por el Auger sean observados asumiendo una dist isotropica, por cada bin de energia y angulo
    for(int e = 0; e < EBINS; e++){ //esto podria ser kernel
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            prob[idx] = 1.0*h_conteo[idx]/nSim;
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
    // ofstream archivo3("Resultados/nEsp.dat");
    // for(int e = 0 ; e < EBINS; e++){
    //     for(int a = 0; a < ANGBINS; a++){
    //         archivo3 << 1.0*h_nEvSim[e*ANGBINS+a]/nSim << " ";
    //     }
    //     archivo3 << endl;
    // }
    // archivo3.close();

    // Calcula la probabilidad minima
    float pvalue = 1.0;
    int eMin, aMin;
    for(int e = 0; e < EBINS; e++){ // THRUST
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            if(prob[idx] < pvalue) pvalue = prob[idx], eMin = e, aMin = a;
        }
    }

    cout << "P-value: " << pvalue << " en Eth=" << EBusq[eMin] << " y Ang=" << angBusq[aMin] << endl;
    cout << "Se observan " << nEvAuger[eMin*ANGBINS+aMin] << " y se esperaban " << 1.0*h_conteo[eMin*ANGBINS+aMin]/nSim << endl;
}

double Analisis::penalizacionAprox(int nSim, float pvalue, const float *nEsp, const RayosCosmicos &datosRC){
    int nRC = datosRC.n;
    // Calculo el numero de eventos por bin de energia en los datos del Auger
    int nEvxE[EBINS] = {0}; //esto puede ir directamente en device en este caso
    calcularnEvxE(nEvxE, datosRC.E, nRC);
    int* d_nEvxE;
    CUDA_CALL(cudaMalloc(&d_nEvxE, EBINS*sizeof(int)));
    CUDA_CALL(cudaMemcpy(d_nEvxE, nEvxE, EBINS*sizeof(int), cudaMemcpyHostToDevice));

    float *d_nEsp;
    CUDA_CALL(cudaMalloc(&d_nEsp, EBINS*ANGBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_nEsp, nEsp, EBINS*ANGBINS*sizeof(float), cudaMemcpyHostToDevice));
    float *probs;
    // int nObsMax = 1024; //deberia chequear que este numero siempre sea suficiente (1024 porque es el numero max de threads por bloque)
    int nObsMax = min(1024,numMaxThreadsPorBloque());
    nObsMax = 600;
    cout << "nObsMax: " << nObsMax << endl;
    cout << "numMaxThreadsPorBloque(): " << numMaxThreadsPorBloque() << endl;
    CUDA_CALL(cudaMalloc(&probs, nObsMax*EBINS*ANGBINS*sizeof(float)));
    dim3 numBlocks(EBINS,ANGBINS);
    dim3 threadsPerBlock(nObsMax);
    precalcularProbBin<<<numBlocks,threadsPerBlock>>>(probs, nObsMax, d_nEsp, d_nEvxE);
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaFree(d_nEvxE));

    float *d_energias;
    CUDA_CALL(cudaMalloc(&d_energias, nRC*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_energias, datosRC.E, nRC*sizeof(float), cudaMemcpyHostToDevice));

    //divido en bloques de 100000 para no tener problemas de memoria
    // Calculo del post-trial
    int *conteoSims;
    CUDA_CALL(cudaMalloc(&conteoSims, 1*sizeof(int)));
    CUDA_CALL(cudaMemset(conteoSims, 0, 1*sizeof(int)));

    // Eligo la cantidad de simulaciones por bloque de manera eficiente
    // int totalThreads = obtenerNumeroTotalThreads();
    // int nSimPorBloque = totalThreads/(nRC + NUMTHREADS - 1); //no entiendo xq esto no es mas rapido
    int nSimPorBloque = 10000;
    cout << "nSimPorBloque: " << nSimPorBloque << endl;
    int numBloques = (nSim+nSimPorBloque-1)/nSimPorBloque;
    for(int b = 0; b < numBloques; b++){
        if(b % (numBloques/10) == 0) barraProgreso(b,numBloques);
        int nSimBloque = min(nSimPorBloque, nSim - b*nSimPorBloque);
        inicializarNumerosAleatorios(time(NULL) | b);
        hist *nEvSims; //aca uso unsigned int por tema de memoria
        CUDA_CALL(cudaMalloc(&nEvSims, nSimBloque*EBINS*ANGBINS*sizeof(hist))); 
        CUDA_CALL(cudaMemset(nEvSims, 0, nSimBloque*EBINS*ANGBINS*sizeof(hist)));
        dim3 threadsPerBlock2(NUMTHREADS);
        dim3 numBlocks2(nSimBloque,(nRC + NUMTHREADS - 1)/NUMTHREADS);
        calcularHistogramas<<<numBlocks2,threadsPerBlock2>>>(nEvSims, nRC, d_energias, d_EBusq, obj, nSimBloque);
        CUDA_CALL(cudaDeviceSynchronize());
        kernels::sumarCumulativo(nEvSims,EBINS,ANGBINS,nSimBloque); //sumo lo que falta (cumulativo)
        contarPostSims<<<(nSimBloque+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(conteoSims, nEvSims, pvalue, probs, nSimBloque);
        CUDA_CALL(cudaDeviceSynchronize());
        CUDA_CALL(cudaFree(nEvSims));
    }
    CUDA_CALL(cudaFree(d_energias));
    CUDA_CALL(cudaFree(probs));
    barraProgreso(numBloques,numBloques);

    int *h_conteoSims = new int[1];
    CUDA_CALL(cudaMemcpy(h_conteoSims, conteoSims, 1*sizeof(int), cudaMemcpyDeviceToHost));
    double postTrial = 1.0*h_conteoSims[0]/nSim;
    CUDA_CALL(cudaFree(conteoSims));
    
    return postTrial;
}

void Analisis::preVSpost(){
    int nAuger = evsAuger.n;
    float *d_energias;
    CUDA_CALL(cudaMalloc(&d_energias, nAuger*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_energias, evsAuger.E, nAuger*sizeof(float), cudaMemcpyHostToDevice));
    cout << "nAuger: " << nAuger << endl;

    // Calculo el numero de eventos por bin de energia en los datos del Auger
    int nEvxE[EBINS] = {0}; //esto puede ir directamente en device en este caso
    calcularnEvxE(nEvxE, evsAuger.E, nAuger);
    int* d_nEvxE;
    CUDA_CALL(cudaMalloc(&d_nEvxE, EBINS*sizeof(int)));
    CUDA_CALL(cudaMemcpy(d_nEvxE, nEvxE, EBINS*sizeof(int), cudaMemcpyHostToDevice));

    int nSimPre = 1e6;
    histG *histEsp;
    CUDA_CALL(cudaMalloc(&histEsp, EBINS*ANGBINS*sizeof(histG)));
    CUDA_CALL(cudaMemset(histEsp, 0, EBINS*ANGBINS*sizeof(histG)));
    dim3 threadsPerBlock(NUMTHREADS);
    dim3 numBlocks(nSimPre,(nAuger + NUMTHREADS - 1)/NUMTHREADS);
    calcularHistograma<<<numBlocks,threadsPerBlock>>>(nAuger, d_energias, histEsp, d_EBusq, obj);
    CUDA_CALL(cudaDeviceSynchronize());
    kernels::sumarCumulativo(histEsp,EBINS,ANGBINS); //sumo lo que falta (cumulativo)

    float *nEsp;
    CUDA_CALL(cudaMalloc(&nEsp, EBINS*ANGBINS*sizeof(float)));
    thrust::transform(thrust::device, histEsp, histEsp + EBINS*ANGBINS, nEsp,
    [nSimPre] __device__ (histG h) {
        return 1.0*h/nSimPre;
    });

    float *probs;
    int nObsMax = 1024; //deberia chequear que este numero siempre sea suficiente (1024 porque es el numero max de threads por bloque)
    CUDA_CALL(cudaMalloc(&probs, nObsMax*EBINS*ANGBINS*sizeof(float)));
    dim3 numBlocks2(EBINS,ANGBINS);
    precalcularProbBin<<<numBlocks2,nObsMax>>>(probs, nObsMax, nEsp, d_nEvxE);
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaFree(nEsp));
    CUDA_CALL(cudaFree(d_nEvxE));

    ofstream archivo("Resultados/preVSpost.dat");

    float pvMin = 1e-8, pvMax = 4e-7, pvStep = 1e-9;
    int nPv = (pvMax - pvMin) / pvStep + 1;

    int nSim = 1e7;
    vector<int*> conteoSims(nPv);
    for(int i = 0; i < nPv; i++){
        CUDA_CALL(cudaMalloc(&conteoSims[i], 1*sizeof(int)));
        CUDA_CALL(cudaMemset(conteoSims[i], 0, 1*sizeof(int)));
    }
    // Eligo la cantidad de simulaciones por bloque de manera eficiente
    int totalThreads = obtenerNumeroTotalThreads();
    int nSimPorBloque = totalThreads/(nAuger + NUMTHREADS - 1);
    cout << "nSimPorBloque: " << nSimPorBloque << " totalThreads: " << totalThreads << endl;
    int numBloques = (nSim+nSimPorBloque-1)/nSimPorBloque;
    for(int b = 0; b < numBloques; b++){
        if(b % (numBloques/10) == 0) barraProgreso(b, numBloques);
        int nSimBloque = min(nSimPorBloque, nSim - b*nSimPorBloque);
        inicializarNumerosAleatorios(time(NULL) | b);
        hist *nEvSims; //aca uso unsigned int por tema de memoria
        CUDA_CALL(cudaMalloc(&nEvSims, nSimBloque*EBINS*ANGBINS*sizeof(hist))); 
        CUDA_CALL(cudaMemset(nEvSims, 0, nSimBloque*EBINS*ANGBINS*sizeof(hist)));
        dim3 threadsPerBlock(NUMTHREADS);
        dim3 numBlocks2(nSimBloque,(nAuger + NUMTHREADS - 1)/NUMTHREADS);
        calcularHistogramas<<<numBlocks2,threadsPerBlock>>>(nEvSims, nAuger, d_energias, d_EBusq, obj, nSimBloque);
        CUDA_CALL(cudaDeviceSynchronize());
        kernels::sumarCumulativo(nEvSims,EBINS,ANGBINS,nSimBloque); //sumo lo que falta (cumulativo)
        for(int i = 0; i < nPv; i++){
            float pvalue = pvMin + i*pvStep;
            contarPostSims<<<(nSimBloque+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(conteoSims[i], nEvSims, pvalue, probs, nSimBloque);
            CUDA_CALL(cudaDeviceSynchronize());
        }
        CUDA_CALL(cudaFree(nEvSims));
    }
    barraProgreso(numBloques, numBloques);
    vector<int> h_conteoSims(nPv);
    for(int i = 0; i < nPv; i++){
        CUDA_CALL(cudaMemcpy(&h_conteoSims[i], conteoSims[i], 1*sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaFree(conteoSims[i]));
        archivo << pvMin + i*pvStep << " " << 1.0*h_conteoSims[i]/nSim << endl;
    }
}

const double xref = 742.0, l = 22.3;
double pseudoRigidez(double E, double Xmax19){
    return E*(2*exp((Xmax19-xref)/l));
}
const double D10 = 58.0;
double Xmax_a_Xmax19(double E, double Xmax){
    return Xmax - D10*log10(E/10.0);
}

pvalueData Analisis::pvaluePuntual(RayosCosmicos &datosRC, coordEc obj, int nSim, const pvalueData &pv, bool penalizar){
    int nRC = datosRC.n;
    calcularFraccionVerticales(datosRC.th, nRC);

    float *d_energias;
    CUDA_CALL(cudaMalloc(&d_energias, nRC*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_energias, datosRC.E, nRC*sizeof(float), cudaMemcpyHostToDevice));
    histG *nEvSim;
    CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(histG)));
    CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(histG)));
    dim3 threadsPerBlock(NUMTHREADS);
    dim3 numBlocks(nSim,(nRC + NUMTHREADS - 1)/NUMTHREADS);
    calcularHistograma<<<numBlocks,threadsPerBlock>>>(nRC, d_energias, nEvSim, d_EBusq, obj);
    CUDA_CALL(cudaDeviceSynchronize());
    kernels::sumarCumulativo(nEvSim,EBINS,ANGBINS);
    CUDA_CALL(cudaFree(d_energias));

    // Copio al host
    histG *h_nEvSim = new histG[EBINS*ANGBINS];
    CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(histG), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(nEvSim));
    ofstream archivo("Resultados/nEspPuntual.dat");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo << 1.0*h_nEvSim[e*ANGBINS+a]/nSim << " ";
        }
        archivo << endl;
    }
    archivo.close();
    // Calculo la prob de este histograma en el punto de interes
    int *nEvs = new int[EBINS*ANGBINS]();
    separarEventos(obj, datosRC, nEvs);
    int nEvxE[EBINS] = {0};
    calcularnEvxE(nEvxE,datosRC.E,nRC);
    int ebin_pv = pv.Eth - EBusq[0];
    int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
    int idx = ebin_pv*ANGBINS + angbin;
    float nEsp = 1.0*h_nEvSim[idx]/nSim;
    int nObs = nEvs[idx];
    float pvalue;
    if(nObs != 0) pvalue = binomialProbabilityGreaterThan(nEvxE[ebin_pv], nObs, nEsp/nEvxE[ebin_pv]);
    else pvalue = 1.0;
    double postTrial = 0.0;
    if(penalizar){
        float nEsp2[EBINS*ANGBINS];
        for(int idx = 0; idx < EBINS*ANGBINS; idx++) nEsp2[idx] = 1.0*h_nEvSim[idx]/nSim;
        postTrial = penalizacionAprox(nSim*100, pvalue, nEsp2, datosRC);
    }
    // delete[] h_nEvSim;
    // delete[] nEvs; 
    return {pvalue, pv.Eth, pv.ang, nObs, nEsp, postTrial};
}

// void porRigidez_preVSpost(){
//     vector<float> preTrials;
//     for(float pv = 1e-9; pv < 1e-5; pv*= 1.1) preTrials.push_back(pv);

//     int nSimPorBloque = 10000;
//     int numBloques = (nSim+nSimPorBloque-1)/nSimPorBloque;
//     for(int b = 0; b < numBloques; b++){
//         int nSimBloque = min(nSimPorBloque, nSim - b*nSimPorBloque);
//         inicializarNumerosAleatorios(time(NULL) | b);
//         hist *nEvSims; //aca uso unsigned int por tema de memoria
//         CUDA_CALL(cudaMalloc(&nEvSims, nSimBloque*EBINS*ANGBINS*sizeof(hist))); 
//         CUDA_CALL(cudaMemset(nEvSims, 0, nSimBloque*EBINS*ANGBINS*sizeof(hist)));
//         dim3 threadsPerBlock(NUMTHREADS);
//         dim3 numBlocks2(nSimBloque,(nRC + NUMTHREADS - 1)/NUMTHREADS);
//         calcularHistogramas<<<numBlocks2,threadsPerBlock>>>(nEvSims, nRC, d_energias, d_EBusq, obj, nSimBloque);
//         CUDA_CALL(cudaDeviceSynchronize());
//         kernels::sumarCumulativo(nEvSims,EBINS,ANGBINS,nSimBloque); //sumo lo que falta (cumulativo)
//         contarPostSims<<<(nSimBloque+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(conteoSims, nEvSims, pvalue, probs, nSimBloque);
//         CUDA_CALL(cudaDeviceSynchronize());
//         CUDA_CALL(cudaFree(nEvSims));
//     }
//     CUDA_CALL(cudaFree(d_energias));
//     CUDA_CALL(cudaFree(probs));
// }

//esto me parece que lo voy a llamar SCAN_enFracciones y luego que un parametro sea la funcion con la que ordena
vector<resultAcum> Analisis::porPseudoRigidezAcumulado(int nBinsth, vector<vector<RayoCosmico>> &datosRC_bin, const coordEc &obj, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim){
    // Chequeos
    if(datosRC_bin.size() != nBinsth+1){
        cout << "Error: datosRC_bin debe tener " << nBinsth+1 << " bins, pero tiene " << datosRC_bin.size() << endl;
        exit(1);
    }
    if(fracs.size() != nSim.size()){
        cout << "Error: fracs y nSim deben tener la misma cantidad de elementos" << endl;
        exit(1);
    }
    
    vector<resultAcum> resultado(fracs.size());
    // Ordeno por pseudo-rigidez en cada bin
    for (int bin = 1; bin <= nBinsth; bin++) {
        std::sort(datosRC_bin[bin].begin(), datosRC_bin[bin].end(), 
                  [](const RayoCosmico &a, const RayoCosmico &b) {
                      return pseudoRigidez(a.E,Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E,Xmax_a_Xmax19(b.E,b.Xmax));
                  });
    }

    int nRC = 0, nRC_xMax = 0; // total con info de Xmax
    int evPorBin[nBinsth+1];
    for(int i = 0; i <= nBinsth; i++){
        evPorBin[i] = datosRC_bin[i].size();
        nRC += evPorBin[i];
        if(i > 0) nRC_xMax += evPorBin[i];
    }

    int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque
    //loop sobre porcentaje de livianos que voy a descartar
    for(int p = 0; p < fracs.size(); p++){
        // Saco fracs[p] eventos de cada bin (= a sacar fracs[p] del total)
        for(int bin = 1; bin <= nBinsth; bin++){
            for(int i = (p == 0? 0:std::round(fracs[p-1]*evPorBin[bin])); i < std::round(fracs[p]*evPorBin[bin]); i++){
                if(datosRC_bin[bin].size() != 0) datosRC_bin[bin].pop_back(), sacados++;
            }
        }
        // Me armo la nueva estructura de RayosCosmicos para calcular el histograma
        int nRC_p = nRC - sacados;
        int n_ = 0;
        RayosCosmicos datosRC;
        datosRC.n = nRC_p;
        datosRC.E = new float[nRC_p];
        datosRC.th = new float[nRC_p];
        datosRC.posTierra = new coordEc[nRC_p];
        for(int bin = 0; bin <= nBinsth; bin++){
            for(int i = 0; i < datosRC_bin[bin].size(); i++){
                datosRC.E[n_] = datosRC_bin[bin][i].E;
                datosRC.th[n_] = datosRC_bin[bin][i].th;
                datosRC.posTierra[n_] = datosRC_bin[bin][i].posTierra;
                n_++;
            }
        }
        // Calculo el p-value para este caso
        cambiarSemilla(p); // cambio la semilla para que cada fraccion tenga una simulacion distinta (es necesario antes de cada llamada a calcularHistograma)
        pvalueData pvalue = pvaluePuntual(datosRC, obj, nSim[p], pv, false);
        resultado[p] = {1.0*sacados/nRC_xMax, pvalue.pv, nRC_p, pvalue.nObs, pvalue.nEsp, pvalue.postTrial};
    }
    return resultado;
}   

vector<resultNoAcum> Analisis::porRigidezNoAcumulado(int nBinsth, vector<vector<RayoCosmico>> &datosRC_bin, const coordEc &obj, const pvalueData &pv, const vector<vector<float>> &rangos, const vector<int> &nSim){
    // Chequeos
    if(datosRC_bin.size() != nBinsth+1){
        cout << "Error: datosRC_bin debe tener " << nBinsth+1 << " bins, pero tiene " << datosRC_bin.size() << endl;
        exit(1);
    }
    if(rangos.size() != nSim.size()){
        cout << "Error: rangos y nSim deben tener la misma cantidad de elementos" << endl;
        exit(1);
    }
    
    vector<resultNoAcum> resultado;
    // Ordeno por pseudo-rigidez en cada bin
    for (int bin = 1; bin <= nBinsth; bin++) {
        std::sort(datosRC_bin[bin].begin(), datosRC_bin[bin].end(), 
                  [](const RayoCosmico &a, const RayoCosmico &b) {
                      return pseudoRigidez(a.E,Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E,Xmax_a_Xmax19(b.E,b.Xmax));
                  });
    }

    int nRC = 0, nRC_xMax = 0; // total, total con info de Xmax
    int evPorBin[nBinsth+1];
    for(int i = 0; i <= nBinsth; i++){
        evPorBin[i] = datosRC_bin[i].size();
        nRC += evPorBin[i];
        if(i > 0) nRC_xMax += evPorBin[i];
    }

    //loop sobre porcentaje de livianos que voy a descartar
    for(int r = 0; r < rangos.size(); r++){
        float p1 = rangos[r][0], p2 = rangos[r][1];
        vector<vector<RayoCosmico>> datosRC_bin_rango;
        datosRC_bin_rango.resize(nBinsth+1);
        int nRC_rango = 0;
        // Saco tantos eventos como determine el rango
        for(int bin = 1; bin <= nBinsth; bin++){
            for(int i = std::round(p1*evPorBin[bin]); i < std::round(p2*evPorBin[bin]); i++){
                datosRC_bin_rango[bin].push_back(datosRC_bin[bin][i]);
                nRC_rango++;
            }
        }
        // Me armo la nueva estructura de RayosCosmicos para calcular el histograma
        int n_ = 0;
        RayosCosmicos datosRC;
        datosRC.n = nRC_rango;
        datosRC.E = new float[nRC_rango];
        datosRC.th = new float[nRC_rango];
        datosRC.posTierra = new coordEc[nRC_rango];
        for(int bin = 0; bin <= nBinsth; bin++){
            for(int i = 0; i < datosRC_bin_rango[bin].size(); i++){
                datosRC.E[n_] = datosRC_bin_rango[bin][i].E;
                datosRC.th[n_] = datosRC_bin_rango[bin][i].th;
                datosRC.posTierra[n_] = datosRC_bin_rango[bin][i].posTierra;
                n_++;
            }
        }
        // Calculo el p-value para este caso
        cambiarSemilla(r); // cambio la semilla para que cada rango tenga una simulacion distinta (es necesario antes de cada llamada a calcularHistograma)
        pvalueData pvalue = pvaluePuntual(datosRC, obj, nSim[r], pv);
        resultado.push_back({rangos[r], pvalue.pv, nRC_rango, pvalue.nObs});
    }
    return resultado;
}

//creo que estaria bueno hacer que un parametro sea la funcion con la que ordena
void Analisis::porRigidez(string nArchivoXmax, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, string guardarEn){
    // cout << "Iniciando porRigidezRandom..." << endl;
    // cout << "Parametros:" << endl;
    // cout << "Archivo de Xmax: " << nArchivoXmax << endl;
    // cout << "Numero de simulaciones random: " << nSimRandom << endl;
    // Cargo los datos que tienen la info de Xmax
    ifstream archivoXmax(nArchivoXmax);
    // bool header = true;
    if(!archivoXmax.is_open()){
        cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
        exit(1);
    }
    else{
        cout << "Extrayendo datos de Xmax de: " << nArchivoXmax << endl;
    }
    unsigned long id;
    float th, ra, dec, E, Xmax;
    vector<RayoCosmico> datosAuger;
    vector<double> sen2ths;
    int nAuger = 0;
    // if(header){// si tiene header, lo salto
    //     string linea;
    //     getline(archivo, linea);
    // }
    while(archivoXmax >> id >> th >> ra >> dec >> E >> Xmax){ //el bineado deberia hacerlo aca en C++
        RayoCosmico rc;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        rc.Xmax = Xmax;
        sen2ths.push_back(sin(ang_a_rad(th))*sin(ang_a_rad(th)));
        datosAuger.push_back(rc);
        nAuger++; //! ojo que esto deberia ver que no se solape con cargarDatosAuger();
    }
    archivoXmax.close();
    cout << "Numero de eventos total: " << nAuger << endl;

    // Bineo los eventos por sen2(th)
    vector<vector<RayoCosmico>> datosAuger_bin;
    datosAuger_bin.resize(nBinsth+1);
    vector<int> bins_sen2th = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
    for(int i = 0; i < datosAuger.size(); i++){
        int bin = bins_sen2th[i];
        if(datosAuger[i].Xmax == 0.0) bin = 0; // los eventos con Xmax != 0.0 (que son los que tienen info de Xmax) van al bin 0
        datosAuger_bin[bin].push_back(datosAuger[i]);
    }

    vector<resultAcum> resultado;
    // Escribo los resultados en un archivo
    cout << "Guardando resultados en: " << guardarEn << endl;
    ofstream archivo2(guardarEn,ios::app);
    inicializarNumerosAleatorios(time(NULL));
    resultado = porPseudoRigidezAcumulado(nBinsth, datosAuger_bin, obj, pv, fracs, nSim);
    for(int i = 0; i < resultado.size(); i++) archivo2 << resultado[i].f << " " << resultado[i].pv << " " << 
                                                        resultado[i].nRC << " " << resultado[i].nObs << " " <<
                                                        resultado[i].nEsp << " " << resultado[i].postTrial << endl;
    archivo2.close();
}

// aca me di cuenta que no hace falta calcularHistograma por cada simulacion: siempre es el mismo nEsp como func de la frac
// void Analisis::porRigidezRandom(string nArchivoXmax, int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth){
//     // cout << "Iniciando porRigidezRandom..." << endl;
//     // cout << "Parametros:" << endl;
//     // cout << "Archivo de Xmax: " << nArchivoXmax << endl;
//     // cout << "Numero de simulaciones random: " << nSimRandom << endl;
//     // Cargo los datos que tienen la info de Xmax
//     ifstream archivoXmax(nArchivoXmax);
//     // bool header = true;
//     if(!archivoXmax.is_open()){
//         cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
//         exit(1);
//     }
//     else{
//         cout << "Extrayendo datos de Xmax de: " << nArchivoXmax << endl;
//     }
//     unsigned long id;
//     float th, ra, dec, E, Xmax;
//     vector<RayoCosmico> datosAuger;
//     vector<double> sen2ths;
//     int nAuger = 0;
//     // if(header){// si tiene header, lo salto
//     //     string linea;
//     //     getline(archivo, linea);
//     // }
//     while(archivoXmax >> id >> th >> ra >> dec >> E >> Xmax){ //el bineado deberia hacerlo aca en C++
//         RayoCosmico rc;
//         rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
//         rc.E = E;
//         rc.th = ang_a_rad(th);
//         rc.Xmax = Xmax;
//         sen2ths.push_back(sin(ang_a_rad(th))*sin(ang_a_rad(th)));
//         datosAuger.push_back(rc);
//         nAuger++; //! ojo que esto deberia ver que no se solape con cargarDatosAuger();
//     }
//     archivoXmax.close();
//     cout << "Numero de eventos total: " << nAuger << endl;

//     // Bineo los eventos por sen2(th)
//     vector<vector<RayoCosmico>> datosAuger_bin;
//     datosAuger_bin.resize(nBinsth+1);
//     vector<int> bins_sen2th = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
//     for(int i = 0; i < datosAuger.size(); i++){
//         int bin = bins_sen2th[i];
//         if(datosAuger[i].Xmax == 0.0) bin = 0; // los eventos con Xmax != 0.0 (que son los que tienen info de Xmax) van al bin 0
//         datosAuger_bin[bin].push_back(datosAuger[i]);
//     }

//     // Calculo el resultado sumandole un sigma al Xmax
//     random_device rd;
//     mt19937 gen(rd());
//     normal_distribution<float> dist(0.0, 1.0);
//     vector<resultAcum> resultado;
//     // Escribo los resultados en un archivo
//     string guardarEn = "Resultados/Univ/5bst/test_40s.dat";
//     cout << "Guardando resultados en: " << guardarEn << endl;
//     ofstream archivo2(guardarEn,ios::app);
//     for(int n = 0; n < nSimRandom; n++){
//         if(n % (nSimRandom < 10 ? 1:nSimRandom/10) == 0) barraProgreso(n, nSimRandom);
//         inicializarNumerosAleatorios(time(NULL) | n); // aseguro que los numeros aleatorios son distintos en cada simulacion
//         vector<vector<RayoCosmico>> datosRC_bin = datosAuger_bin; // hago una copia de los datos para no modificar los originales
//         for(int i = 0; i < datosRC_bin.size(); i++){
//             for(int j = 0; j < datosRC_bin[i].size(); j++){
//                 datosRC_bin[i][j].Xmax += 40*dist(gen);
//                 // datosRC_bin[i][j].E += 0.07*datosRC_bin[i][j].E*dist(gen);
//             }
//         }
//         resultado = porRigidezAcumulado(nBinsth, datosRC_bin, obj, pv, fracs, nSim);
//         for(int i = 0; i < resultado.size(); i++) archivo2 << resultado[i].f << " " << resultado[i].pv << " " << 
//                                                             resultado[i].nRC << " " << resultado[i].nObs << " " <<
//                                                             resultado[i].nEsp << " " << resultado[i].postTrial << endl;
//     }
//     barraProgreso(nSimRandom, nSimRandom);
//     archivo2.close();
// }
void Analisis::porRigidezRandom(string nArchivoXmax, int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, string guardarEn){
    // Chequeos
    if(fracs.size() != nSim.size()){
        cout << "Error: fracs y nSim deben tener la misma cantidad de elementos" << endl;
        exit(1);
    }
    
    
    // Cargo los datos que tienen la info de Xmax
    ifstream archivoXmax(nArchivoXmax);
    // bool header = true;
    if(!archivoXmax.is_open()){
        cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
        exit(1);
    }
    else{
        cout << "Extrayendo datos de Xmax de: " << nArchivoXmax << endl;
    }
    unsigned long id;
    float th, ra, dec, E, Xmax;
    vector<RayoCosmico> datosAuger;
    vector<double> sen2ths;
    int nAuger = 0;
    while(archivoXmax >> id >> th >> ra >> dec >> E >> Xmax){
        RayoCosmico rc;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        rc.Xmax = Xmax;
        sen2ths.push_back(sin(ang_a_rad(th))*sin(ang_a_rad(th)));
        datosAuger.push_back(rc);
        nAuger++;
    }
    archivoXmax.close();
    cout << "Numero de eventos total: " << nAuger << endl;

    // Bineo los eventos por sen2(th)
    vector<vector<RayoCosmico>> datosAuger_bin;
    datosAuger_bin.resize(nBinsth+1);
    vector<int> bins_sen2th = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
    for(int i = 0; i < datosAuger.size(); i++){
        int bin = bins_sen2th[i];
        if(datosAuger[i].Xmax == 0.0) bin = 0; // los eventos con Xmax != 0.0 (que son los que tienen info de Xmax) van al bin 0
        datosAuger_bin[bin].push_back(datosAuger[i]);
    }

    // Calculo una vez nEsp como func de la frac
    vector<vector<RayoCosmico>> datosAuger_bin_copia = datosAuger_bin; // hago una copia de los datos para no modificar los originales
    vector<resultAcum> resultado_base = porPseudoRigidezAcumulado(nBinsth, datosAuger_bin_copia, obj, pv, fracs, nSim);
    vector<float> nEsp_base;
    for(int i = 0; i < resultado_base.size(); i++) nEsp_base.push_back(resultado_base[i].nEsp);

    //! TODO ESTO SE PUEDE PARALELIZAR
    // Calculo el resultado sumandole un sigma al Xmax
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<float> dist(0.0, 1.0);
    vector<resultAcum> resultado;
    // Escribo los resultados en un archivo
    cout << "Guardando resultados en: " << guardarEn << endl;
    ofstream archivo2(guardarEn,ios::app);
    for(int n = 0; n < nSimRandom; n++){
        if(n % (nSimRandom < 10 ? 1:nSimRandom/10) == 0) barraProgreso(n, nSimRandom);
        vector<vector<RayoCosmico>> datosRC_bin = datosAuger_bin; // hago una copia de los datos para no modificar los originales
        // Modifico aleatoriamente los Xmax
        for(int i = 0; i < datosRC_bin.size(); i++){
            for(int j = 0; j < datosRC_bin[i].size(); j++){
                datosRC_bin[i][j].Xmax += 5*dist(gen);
                // datosRC_bin[i][j].E += 0.07*datosRC_bin[i][j].E*dist(gen);
            }
        }
        // Ordeno por pseudo-rigidez en cada bin
        for(int bin = 1; bin <= nBinsth; bin++){
            std::sort(datosRC_bin[bin].begin(), datosRC_bin[bin].end(), 
                    [](const RayoCosmico &a, const RayoCosmico &b) {
                        return pseudoRigidez(a.E,Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E,Xmax_a_Xmax19(b.E,b.Xmax));
                    });
        }
        int nRC = 0, nRC_xMax = 0; // total con info de Xmax
        int evPorBin[nBinsth+1];
        for(int i = 0; i <= nBinsth; i++){
            evPorBin[i] = datosRC_bin[i].size();
            nRC += evPorBin[i];
            if(i > 0) nRC_xMax += evPorBin[i];
        }
        int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque
        //loop sobre porcentaje de livianos que voy a descartar
        for(int p = 0; p < fracs.size(); p++){
            // Saco fracs[p] eventos de cada bin (= a sacar fracs[p] del total)
            for(int bin = 1; bin <= nBinsth; bin++){
                for(int i = (p == 0? 0:std::round(fracs[p-1]*evPorBin[bin])); i < std::round(fracs[p]*evPorBin[bin]); i++){
                    if(datosRC_bin[bin].size() != 0) datosRC_bin[bin].pop_back(), sacados++;
                }
            }
            // todo esto no hace falta puedo calcular directamente los eventos en el bin de interes
            int nRC_p = nRC - sacados;
            int n_ = 0;
            RayosCosmicos datosRC;
            datosRC.n = nRC_p;
            datosRC.E = new float[nRC_p];
            datosRC.posTierra = new coordEc[nRC_p];
            for(int bin = 0; bin <= nBinsth; bin++){
                for(int i = 0; i < datosRC_bin[bin].size(); i++){
                    datosRC.E[n_] = datosRC_bin[bin][i].E;
                    datosRC.posTierra[n_] = datosRC_bin[bin][i].posTierra;
                    n_++;
                }
            }
            int *nEvs = new int[EBINS*ANGBINS]();
            separarEventos(obj, datosRC, nEvs);
            int ebin_pv = pv.Eth - EBusq[0];
            int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
            int idx = ebin_pv*ANGBINS + angbin;
            float nEsp = nEsp_base[p];
            int nObs = nEvs[idx];
            float pvalue;
            if(nObs != 0) pvalue = binomialProbabilityGreaterThan(nRC_p, nObs, nEsp/nRC_p);
            else pvalue = 1.0;
            double postTrial = 0.0;
            // if(penalizar){
            //     float nEsp2[EBINS*ANGBINS];
            //     for(int idx = 0; idx < EBINS*ANGBINS; idx++) nEsp2[idx] = 1.0*h_nEvSim[idx]/nSim;
            //     postTrial = penalizacionAprox(nSim*100, pvalue, nEsp2, datosRC);
            // }
            archivo2 << 1.0*sacados/nRC_xMax << " " << pvalue << " " << nRC_p << " " << nObs << " " << nEsp << " " << postTrial << endl;
            delete[] nEvs;
        }
    }
    barraProgreso(nSimRandom, nSimRandom);
    archivo2.close();
}

void Analisis::porRigidezRandomNoAcumulado(string nArchivoXmax, int nSimRandom, const pvalueData &pv, const vector<vector<float>> &rangos, const vector<int> &nSim, int nBinsth){
    // Cargo los datos que tienen la info de Xmax
    ifstream archivoXmax(nArchivoXmax);
    // bool header = true;
    if(!archivoXmax.is_open()){
        cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
        exit(1);
    }
    else{
        cout << "Extrayendo datos de: " << nArchivoXmax << endl;
    }
    unsigned long id;
    float th, ra, dec, E, Xmax;
    vector<RayoCosmico> datosAuger;
    vector<double> sen2ths;
    int nAuger = 0;
    // if(header){// si tiene header, lo salto
    //     string linea;
    //     getline(archivo, linea);
    // }
    while(archivoXmax >> id >> th >> ra >> dec >> E >> Xmax){ //el bineado deberia hacerlo aca en C++
        RayoCosmico rc;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        rc.Xmax = Xmax;
        sen2ths.push_back(sin(ang_a_rad(th))*sin(ang_a_rad(th)));
        datosAuger.push_back(rc);
        nAuger++; //! ojo que esto deberia ver que no se solape con cargarDatosAuger();
    }
    archivoXmax.close();
    cout << "Numero de eventos total: " << nAuger << endl;

    // Bineo los eventos por sen2(th)
    vector<vector<RayoCosmico>> datosAuger_bin;
    datosAuger_bin.resize(nBinsth+1);
    vector<int> bins_sen2th = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
    for(int i = 0; i < datosAuger.size(); i++){
        int bin = bins_sen2th[i];
        if(datosAuger[i].Xmax == 0.0) bin = 0; // los eventos con Xmax != 0.0 (que son los que tienen info de Xmax) van al bin 0
        datosAuger_bin[bin].push_back(datosAuger[i]);
    }

    // Calculo el resultado sumandole un sigma al Xmax
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<float> dist(0.0, 1.0);
    vector<resultNoAcum> resultado;
    // Escribo los resultados en un archivo
    string guardarEn = "Resultados/Univ/5bst/NoAcum/A27E38_40s.dat";
    cout << "Guardando resultados en: " << guardarEn << endl;
    ofstream archivo2(guardarEn,ios::app);
    for(int n = 0; n < nSimRandom; n++){
        if(n % (nSimRandom < 10 ? 1:nSimRandom/10) == 0) barraProgreso(n, nSimRandom);
        inicializarNumerosAleatorios(time(NULL) | n); // aseguro que los numeros aleatorios son distintos en cada simulacion
        vector<vector<RayoCosmico>> datosRC_bin = datosAuger_bin; // hago una copia de los datos para no modificar los originales
        for(int i = 0; i < datosRC_bin.size(); i++){
            for(int j = 0; j < datosRC_bin[i].size(); j++){
                datosRC_bin[i][j].Xmax += 40*dist(gen);
                // datosRC_bin[i][j].E += 0.07*datosRC_bin[i][j].E*dist(gen); //? esta bien asi?
            }
        }
        resultado = porRigidezNoAcumulado(nBinsth, datosRC_bin, obj, pv, rangos, nSim);
        for(int i = 0; i < resultado.size(); i++) 
            archivo2 << resultado[i].rango[0] << " " << resultado[i].rango[1] << " " << resultado[i].pv << " " << 
                        resultado[i].nRC << " " << resultado[i].nObs << endl;
    }
    barraProgreso(nSimRandom, nSimRandom);
    archivo2.close();
}

// Penalizacion por scan en fracciones: penalizar por seleccionar de manera random
void Analisis::SCANrandom(string nArchivoXmax, int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, string guardarEn){
    // Chequeos
    if(fracs.size() != nSim.size()){
        cout << "Error: fracs y nSim deben tener la misma cantidad de elementos" << endl;
        exit(1);
    }
    
    // Cargo los datos que tienen la info de Xmax
    ifstream archivoXmax(nArchivoXmax);
    // bool header = true;
    if(!archivoXmax.is_open()){
        cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
        exit(1);
    }
    else{
        cout << "Extrayendo datos de Xmax de: " << nArchivoXmax << endl;
    }
    unsigned long id;
    float th, ra, dec, E, Xmax;
    vector<RayoCosmico> datosAuger;
    vector<double> sen2ths;
    int nAuger = 0;
    while(archivoXmax >> id >> th >> ra >> dec >> E >> Xmax){
        RayoCosmico rc;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        rc.Xmax = Xmax;
        sen2ths.push_back(sin(ang_a_rad(th))*sin(ang_a_rad(th)));
        datosAuger.push_back(rc);
        nAuger++;
    }
    archivoXmax.close();
    cout << "Numero de eventos total: " << nAuger << endl;

    // Bineo los eventos por sen2(th)
    vector<vector<RayoCosmico>> datosAuger_bin;
    datosAuger_bin.resize(nBinsth+1);
    vector<int> bins_sen2th = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
    for(int i = 0; i < datosAuger.size(); i++){
        int bin = bins_sen2th[i];
        if(datosAuger[i].Xmax == 0.0) bin = 0; // los eventos con Xmax != 0.0 (que son los que tienen info de Xmax) van al bin 0
        datosAuger_bin[bin].push_back(datosAuger[i]);
    }

    int nRC = 0, nRC_xMax = 0; // total con info de Xmax
    int evPorBin[nBinsth+1];
    for(int i = 0; i <= nBinsth; i++){
        evPorBin[i] = datosAuger_bin[i].size();
        nRC += evPorBin[i];
        if(i > 0) nRC_xMax += evPorBin[i];
    }

    // Calculo una vez nEsp como func de la frac
    vector<vector<RayoCosmico>> datosAuger_bin_copia = datosAuger_bin; // hago una copia de los datos para no modificar los originales
    vector<resultAcum> resultado_base = porPseudoRigidezAcumulado(nBinsth, datosAuger_bin_copia, obj, pv, fracs, nSim);
    vector<float> nEsp_base;
    for(int i = 0; i < resultado_base.size(); i++) nEsp_base.push_back(resultado_base[i].nEsp);

    // Calculo el resultado ordenando de manera random los eventos
    random_device rd;
    mt19937 gen(rd());
    // Escribo los resultados en un archivo
    cout << "Guardando resultados en: " << guardarEn << endl;
    ofstream archivo2(guardarEn,ios::app);
    for(int n = 0; n < nSimRandom; n++){
        if(n % (nSimRandom < 10 ? 1:nSimRandom/10) == 0) barraProgreso(n, nSimRandom);
        vector<vector<RayoCosmico>> datosRC_bin = datosAuger_bin; // hago una copia de los datos para no modificar los originales
        // Ordeno random en cada bin
        for(int bin = 1; bin <= nBinsth; bin++){
            shuffle(datosRC_bin[bin].begin(), datosRC_bin[bin].end(), gen);
        }
        int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque
        //loop sobre porcentaje de livianos que voy a descartar
        for(int p = 0; p < fracs.size(); p++){
            // Saco fracs[p] eventos de cada bin (= a sacar fracs[p] del total)
            for(int bin = 1; bin <= nBinsth; bin++){
                for(int i = (p == 0? 0:std::round(fracs[p-1]*evPorBin[bin])); i < std::round(fracs[p]*evPorBin[bin]); i++){
                    if(datosRC_bin[bin].size() != 0) datosRC_bin[bin].pop_back(), sacados++;
                }
            }
            // todo esto no hace falta puedo calcular directamente los eventos en el bin de interes
            int nRC_p = nRC - sacados;
            int n_ = 0;
            RayosCosmicos datosRC;
            datosRC.n = nRC_p;
            datosRC.E = new float[nRC_p];
            datosRC.posTierra = new coordEc[nRC_p];
            for(int bin = 0; bin <= nBinsth; bin++){
                for(int i = 0; i < datosRC_bin[bin].size(); i++){
                    datosRC.E[n_] = datosRC_bin[bin][i].E;
                    datosRC.posTierra[n_] = datosRC_bin[bin][i].posTierra;
                    n_++;
                }
            }
            int *nEvs = new int[EBINS*ANGBINS]();
            separarEventos(obj, datosRC, nEvs);
            int ebin_pv = pv.Eth - EBusq[0];
            int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
            int idx = ebin_pv*ANGBINS + angbin;
            float nEsp = nEsp_base[p];
            int nObs = nEvs[idx];
            float pvalue;
            if(nObs != 0) pvalue = binomialProbabilityGreaterThan(nRC_p, nObs, nEsp/nRC_p);
            else pvalue = 1.0;
            double postTrial = 0.0;
            // if(penalizar){
            //     float nEsp2[EBINS*ANGBINS];
            //     for(int idx = 0; idx < EBINS*ANGBINS; idx++) nEsp2[idx] = 1.0*h_nEvSim[idx]/nSim;
            //     postTrial = penalizacionAprox(nSim*100, pvalue, nEsp2, datosRC);
            // }
            archivo2 << 1.0*sacados/nRC_xMax << " " << pvalue << " " << nRC_p << " " << nObs << " " << nEsp << " " << postTrial << endl;
            delete[] nEvs;
        }
    }
    barraProgreso(nSimRandom, nSimRandom);
    archivo2.close();
}

__global__ void calcularLocalMins(float *localMins, int *localNObss, hist *nEvSims, float *probs, int nSim){
    int idxSim = threadIdx.x + blockIdx.x * blockDim.x;
    if(idxSim >= nSim) return;
    // sumarCumulativo(nEvSims,EBINS,ANGBINS,nSim);  //! usar algebra lineal (F(x,y)=d^2/dxdy p(x,y), SPARSE) o Fourier
    //Comparacion entre la simulacion y los valores medios obtenidos en p-value
    float localMin = 1.0;
    int localNObs;
    float prob;
    for(int e = 0; e < EBINS; e++){ //! podria hacer esto kernel y usar shared memory entre bins de energia
        for(int a = 0; a < ANGBINS; a++){
            int nObs = nEvSims[idxSim*EBINS*ANGBINS + e*ANGBINS + a]; //! OJO: deberia ver que hago si nObs > nObsMax (seria raro que pase igual)
            if(nObs == 0) prob = 1.0;
            else prob = probs[nObs*EBINS*ANGBINS + e*ANGBINS + a];
            if(prob < localMin) localMin = prob, localNObs = nObs;
        }
    }
    localMins[idxSim] = localMin;
    localNObss[idxSim] = localNObs;
}
// Penalizacion contra isotropia en las direcciones de arribo
void Analisis::penDirArribIso(string nArchivoXmax, int nSimRandom, const vector<float> &fracs, const vector<int> &nSim, int nBinsth){
    // Cargo los datos que tienen la info de Xmax
    ifstream archivoXmax(nArchivoXmax);
    // bool header = true;
    if(!archivoXmax.is_open()){
        cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
        exit(1);
    }
    else{
        cout << "Extrayendo datos de: " << nArchivoXmax << endl;
    }
    unsigned long id;
    float th, ra, dec, E, Xmax;
    vector<RayoCosmico> datosAuger;
    vector<double> sen2ths;
    int nAuger = 0;
    while(archivoXmax >> id >> th >> ra >> dec >> E >> Xmax){
        RayoCosmico rc;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        rc.Xmax = Xmax;
        sen2ths.push_back(sin(ang_a_rad(th))*sin(ang_a_rad(th)));
        datosAuger.push_back(rc);
        nAuger++; 
    }
    archivoXmax.close();
    cout << "Numero de eventos total: " << nAuger << endl;

    // Bineo los eventos por sen2(th)
    vector<vector<RayoCosmico>> datosAuger_bin;
    datosAuger_bin.resize(nBinsth+1);
    vector<int> bins_sen2th = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
    for(int i = 0; i < datosAuger.size(); i++){
        int bin = bins_sen2th[i];
        if(datosAuger[i].Xmax == 0.0) bin = 0; // los eventos con Xmax != 0.0 (que son los que tienen info de Xmax) van al bin 0
        datosAuger_bin[bin].push_back(datosAuger[i]);
    }

    int nRC = 0, nRC_xMax = 0; // total con info de Xmax
    int evPorBin[nBinsth+1];
    for(int i = 0; i <= nBinsth; i++){
        evPorBin[i] = datosAuger_bin[i].size();
        nRC += evPorBin[i];
        if(i > 0) nRC_xMax += evPorBin[i];
    }

    // Ordeno por pseudo-rigidez
    for(int bin = 1; bin <= nBinsth; bin++){
        std::sort(datosAuger_bin[bin].begin(), datosAuger_bin[bin].end(), 
                [](const RayoCosmico &a, const RayoCosmico &b) {
                    return pseudoRigidez(a.E,Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E,Xmax_a_Xmax19(b.E,b.Xmax));
                });
    }

    int nSimPorBloque = 10000;
    int numBloques = (nSimRandom+nSimPorBloque-1)/nSimPorBloque;
    int nObsMax = min(1024,numMaxThreadsPorBloque());

    string guardarEn = "Resultados/Univ/5bst/dirArribIso.dat";
    cout << "Guardando resultados en: " << guardarEn << endl;
    ofstream archivo2(guardarEn,ios::app);

    int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque        
    for(int p = 0; p < fracs.size(); p++){
        for(int bin = 1; bin <= nBinsth; bin++){
            for(int i = (p == 0? 0:std::round(fracs[p-1]*evPorBin[bin])); i < std::round(fracs[p]*evPorBin[bin]); i++){
                if(datosAuger_bin[bin].size() != 0) datosAuger_bin[bin].pop_back(), sacados++;
            }
        }
        int nRC_p = nRC - sacados;
        float *energiasAuger = new float[nRC_p];
        for(int i = 0, n_ = 0; i <= nBinsth; i++){
            for(int j = 0; j < datosAuger_bin[i].size(); j++, n_++){
                energiasAuger[n_] = datosAuger_bin[i][j].E;
            }
        }
        float *d_energias;
        CUDA_CALL(cudaMalloc(&d_energias, nRC_p*sizeof(float)));
        CUDA_CALL(cudaMemcpy(d_energias, energiasAuger, nRC_p*sizeof(float), cudaMemcpyHostToDevice));

        int nSim_p = nSim[p];
        histG *nEvSim;
        CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(histG)));
        CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(histG)));
        dim3 threadsPerBlock(NUMTHREADS);
        dim3 numBlocks(nSim_p,(nRC_p + NUMTHREADS - 1)/NUMTHREADS);
        calcularHistograma<<<numBlocks,threadsPerBlock>>>(nRC_p, d_energias, nEvSim, d_EBusq, obj);
        CUDA_CALL(cudaDeviceSynchronize());
        kernels::sumarCumulativo(nEvSim,EBINS,ANGBINS); //sumo lo que falta (cumulativo)
        // float *nEsp;
        // CUDA_CALL(cudaMalloc(&d_nEsp, EBINS*ANGBINS*sizeof(float)));
        // thrust::transform(nEvSim, nEvSim + EBINS*ANGBINS, d_nEsp, 
        //                 [=] __device__ (histG x) { return (float)x / nSim_p; });
        // CUDA_CALL(cudaFree(nEvSim));

        histG *h_nEvSim = new histG[EBINS*ANGBINS];
        CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(histG), cudaMemcpyDeviceToHost));

        float *h_nEsp = new float[EBINS*ANGBINS];
        for(int i = 0; i < EBINS*ANGBINS; i++) h_nEsp[i] = 1.0*h_nEvSim[i]/nSim[p];
        float *d_nEsp;
        CUDA_CALL(cudaMalloc(&d_nEsp, EBINS*ANGBINS*sizeof(float)));
        CUDA_CALL(cudaMemcpy(d_nEsp, h_nEsp, EBINS*ANGBINS*sizeof(float), cudaMemcpyHostToDevice));

        int nEvxE[EBINS] = {0};
        calcularnEvxE(nEvxE,energiasAuger,nRC);
        int *d_nEvxE;
        CUDA_CALL(cudaMalloc(&d_nEvxE, EBINS*sizeof(int)));
        CUDA_CALL(cudaMemcpy(d_nEvxE, nEvxE, EBINS*sizeof(int), cudaMemcpyHostToDevice));

        float *probs;
        CUDA_CALL(cudaMalloc(&probs, nObsMax*EBINS*ANGBINS*sizeof(float)));
        dim3 numBlocks2(EBINS,ANGBINS);
        precalcularProbBin<<<numBlocks2,nObsMax>>>(probs, nObsMax, d_nEsp, d_nEvxE);
        CUDA_CALL(cudaDeviceSynchronize());
        CUDA_CALL(cudaFree(d_nEvxE));
        for(int b = 0; b < numBloques; b++){
            int nSimBloque = min(nSimPorBloque, nSimRandom - b*nSimPorBloque);
            inicializarNumerosAleatorios(time(NULL) | b);
            hist *nEvSims; //aca uso unsigned int por tema de memoria
            CUDA_CALL(cudaMalloc(&nEvSims, nSimBloque*EBINS*ANGBINS*sizeof(hist))); 
            CUDA_CALL(cudaMemset(nEvSims, 0, nSimBloque*EBINS*ANGBINS*sizeof(hist)));
            dim3 threadsPerBlock(NUMTHREADS);
            dim3 numBlocks3(nSimBloque,(nRC_p + NUMTHREADS - 1)/NUMTHREADS);
            calcularHistogramas<<<numBlocks3,threadsPerBlock>>>(nEvSims, nRC_p, d_energias, d_EBusq, obj, nSimBloque);
            CUDA_CALL(cudaDeviceSynchronize());
            kernels::sumarCumulativo(nEvSims,EBINS,ANGBINS,nSimBloque); //sumo lo que falta (cumulativo)
            float *localMins;
            CUDA_CALL(cudaMalloc(&localMins, nSimBloque*sizeof(float)));
            int *localNObs;
            CUDA_CALL(cudaMalloc(&localNObs, nSimBloque*sizeof(int)));
            calcularLocalMins<<<(nSimBloque+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(localMins, localNObs, nEvSims, probs, nSimBloque);
            CUDA_CALL(cudaFree(nEvSims));
            float *h_localMins = new float[nSimBloque];
            CUDA_CALL(cudaMemcpy(h_localMins, localMins, nSimBloque*sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CALL(cudaFree(localMins));
            int *h_localNObs = new int[nSimBloque];
            CUDA_CALL(cudaMemcpy(h_localNObs, localNObs, nSimBloque*sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CALL(cudaFree(localNObs));
            for(int i = 0; i < nSimBloque; i++){
                archivo2 << 1.0*sacados/nRC_xMax << " " << h_localMins[i] << " " << nRC_p << " " << h_localNObs[i] << " " << 0.0 << endl;
            }
        }
        CUDA_CALL(cudaFree(d_energias));
        CUDA_CALL(cudaFree(probs));
    }
}

#include <map>
#include <random>
#include <set>
map<unsigned long, vector<RayoCosmico>> agruparPorID(const vector<RayoCosmico> &eventos){
    map<unsigned long, vector<RayoCosmico>> eventosPorId;
    for (const auto& evento : eventos) {
        eventosPorId[evento.id].push_back(evento);
    }
    return eventosPorId;
}
vector<RayoCosmico> tomarMuestra(const map<unsigned long, vector<RayoCosmico>>& eventosPorId){
    vector<RayoCosmico> muestra;
    random_device rd;
    mt19937 gen(rd());
    for (const auto& par : eventosPorId) {
        const auto& eventos = par.second;
        uniform_int_distribution<> dis(0, eventos.size() - 1);
        muestra.push_back(eventos[dis(gen)]);
    }
    return muestra;
}

// Estudio de escenarios
void Analisis::porPseudoRigidezEscenario(string nArchivoXmax, unsigned int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, string guardarEn){
    // Chequeos
    if(fracs.size() != nSim.size()){
        cout << "Error: fracs y nSim deben tener la misma cantidad de elementos" << endl;
        exit(1);
    }
    
    ifstream archivoXmax(nArchivoXmax);
    if(!archivoXmax.is_open()){
        cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
        exit(1);
    }
    else{
        cout << "Extrayendo datos de Xmax de: " << nArchivoXmax << endl;
    }
    unsigned long id;
    float th, ra, dec, E, Xmax;
    int Z;
    vector<RayoCosmico> datosAuger;
    int nAuger = 0;
    while(archivoXmax >> id >> ra >> dec >> th >> E >> Z >> Xmax){
        RayoCosmico rc;
        rc.id = id;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        rc.Xmax = Xmax;
        datosAuger.push_back(rc);
        nAuger++;
    }
    archivoXmax.close();
    cout << "Numero de eventos total: " << nAuger << endl;

    map<unsigned long, vector<RayoCosmico>> eventosPorId = agruparPorID(datosAuger);
    cout << "Numero de eventos unicos (ID): " << eventosPorId.size() << endl;
    vector<RayoCosmico> muestraRandom_base = tomarMuestra(eventosPorId);
    vector<double> sen2ths;
    for(int i = 0; i < muestraRandom_base.size(); i++) sen2ths.push_back(sin(ang_a_rad(muestraRandom_base[i].th))*sin(ang_a_rad(muestraRandom_base[i].th)));
    vector<vector<RayoCosmico>> muestraBineada_random;
    muestraBineada_random.resize(nBinsth+1);
    vector<int> bins_sen2th = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
    for(int i = 0; i < muestraRandom_base.size(); i++){
        if(muestraRandom_base[i].Xmax == 0.0) bins_sen2th[i] = 0; // los eventos con Xmax == 0.0 (que son los que no tienen info de Xmax) van al bin 0
        int bin = bins_sen2th[i];
        muestraBineada_random[bin].push_back(muestraRandom_base[i]);
    }

    int nRC = 0, nRC_xMax = 0; // total con info de Xmax
    int evPorBin[nBinsth+1];
    for(int i = 0; i <= nBinsth; i++){
        evPorBin[i] = muestraBineada_random[i].size();
        nRC += evPorBin[i];
        if(i > 0) nRC_xMax += evPorBin[i];
    }

    vector<resultAcum> resultado_base = porPseudoRigidezAcumulado(nBinsth, muestraBineada_random, obj, pv, fracs, nSim);
    vector<float> nEsp_base;
    for(int i = 0; i < resultado_base.size(); i++) nEsp_base.push_back(resultado_base[i].nEsp);

    cout << "Guardando resultados en: " << guardarEn << endl;
    ofstream archivo2(guardarEn,ios::app);
    for(unsigned int n = 0; n < nSimRandom; n++){
        if(n % (nSimRandom < 10 ? 1:nSimRandom/10) == 0) barraProgreso(n, nSimRandom);
        vector<RayoCosmico> muestraRandom = tomarMuestra(eventosPorId);
        // Bineo los eventos por sen2(th)
        vector<vector<RayoCosmico>> muestraRandom_bineada;
        muestraRandom_bineada.resize(nBinsth+1);
        for(int i = 0; i < muestraRandom.size(); i++){
            muestraRandom_bineada[bins_sen2th[i]].push_back(muestraRandom[i]);
        }
        // Ordeno por pseudo-rigidez en cada bin
        for(int bin = 1; bin <= nBinsth; bin++){
            std::sort(muestraRandom_bineada[bin].begin(), muestraRandom_bineada[bin].end(), 
                    [](const RayoCosmico &a, const RayoCosmico &b) {
                        return pseudoRigidez(a.E,Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E,Xmax_a_Xmax19(b.E,b.Xmax));
                    });
        }
        int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque
        //loop sobre porcentaje de livianos que voy a descartar
        for(int p = 0; p < fracs.size(); p++){
            // Saco fracs[p] eventos de cada bin (= a sacar fracs[p] del total)
            for(int bin = 1; bin <= nBinsth; bin++){
                for(int i = (p == 0? 0:std::round(fracs[p-1]*evPorBin[bin])); i < std::round(fracs[p]*evPorBin[bin]); i++){
                    if(muestraRandom_bineada[bin].size() != 0) muestraRandom_bineada[bin].pop_back(), sacados++;
                }
            }
            // todo esto no hace falta puedo calcular directamente los eventos en el bin de interes
            int nRC_p = nRC - sacados;
            int n_ = 0;
            RayosCosmicos datosRC;
            datosRC.n = nRC_p;
            datosRC.E = new float[nRC_p];
            datosRC.posTierra = new coordEc[nRC_p];
            for(int bin = 0; bin <= nBinsth; bin++){
                for(int i = 0; i < muestraRandom_bineada[bin].size(); i++){
                    datosRC.E[n_] = muestraRandom_bineada[bin][i].E;
                    datosRC.posTierra[n_] = muestraRandom_bineada[bin][i].posTierra;
                    n_++;
                }
            }
            int *nEvs = new int[EBINS*ANGBINS]();
            separarEventos(obj, datosRC, nEvs);
            int ebin_pv = pv.Eth - EBusq[0];
            int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
            int idx = ebin_pv*ANGBINS + angbin;
            float nEsp = nEsp_base[p];
            float prob = nEsp/nRC_p;
            int nObs = nEvs[idx];
            float pvalue;
            if(nObs != 0) pvalue = binomialProbabilityGreaterThan(nRC_p, nObs, prob);
            else pvalue = 1.0;
            double postTrial = 0.0;
            // if(penalizar){
            //     float nEsp2[EBINS*ANGBINS];
            //     for(int idx = 0; idx < EBINS*ANGBINS; idx++) nEsp2[idx] = 1.0*h_nEvSim[idx]/nSim;
            //     postTrial = penalizacionAprox(nSim*100, pvalue, nEsp2, datosRC);
            // }
            archivo2 << 1.0*sacados/nRC_xMax << " " << pvalue << " " << nRC_p << " " << nObs << " " << nEsp << " " << postTrial << endl;
            delete[] nEvs;
        }
    }
    barraProgreso(nSimRandom, nSimRandom);
    archivo2.close();
}

vector<RayoCosmico2> agruparYTomarMuestra2(vector<RayoCosmico2> &eventos) {
    // Agrupar eventos por id
    map<unsigned long, vector<int>> eventosPorId;
    for (int i = 0; i < eventos.size(); i++) {
        eventosPorId[eventos[i].id].push_back(i);
    }

    // Tomar una muestra aleatoria de un evento por id
    set<int> indicesSeleccionados;
    random_device rd;
    mt19937 gen(rd());
    for (auto it = eventosPorId.begin(); it != eventosPorId.end(); ++it) {
        unsigned long id = it->first;
        vector<int>& indices = it->second;
        uniform_int_distribution<> dis(0, indices.size() - 1);
        indicesSeleccionados.insert(indices[dis(gen)]);
    }

    // Crear la nueva estructura RayosCosmicos con la muestra seleccionada
    int nMuestra = indicesSeleccionados.size();
    vector<RayoCosmico2> muestra(nMuestra);

    int idx = 0;
    for (int i : indicesSeleccionados) {
        muestra[idx].id = eventos[i].id;
        muestra[idx].posTierra = eventos[i].posTierra;
        muestra[idx].E = eventos[i].E;
        muestra[idx].th = eventos[i].th;
        muestra[idx].Xmax = eventos[i].Xmax;
        muestra[idx].Z = eventos[i].Z;
        idx++;
    }
    return muestra;
}


vector<resultAcum> Analisis::porRigidezAcumulado(int nBinsth, vector<vector<RayoCosmico2>> &datosRC_bin, const coordEc &obj, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim){
    // Chequeos
    if(datosRC_bin.size() != nBinsth+1){
        cout << "Error: datosRC_bin debe tener " << nBinsth+1 << " bins, pero tiene " << datosRC_bin.size() << endl;
        exit(1);
    }
    if(fracs.size() != nSim.size()){
        cout << "Error: fracs y nSim deben tener la misma cantidad de elementos" << endl;
        exit(1);
    }
    
    vector<resultAcum> resultado(fracs.size());
    // Ordeno por pseudo-rigidez en cada bin
    for (int bin = 1; bin <= nBinsth; bin++) {
        std::sort(datosRC_bin[bin].begin(), datosRC_bin[bin].end(), 
                  [](const RayoCosmico2 &a, const RayoCosmico2 &b) {
                      return a.E/a.Z > b.E/b.Z;
                  });
    }

    int nRC = 0, nRC_xMax = 0; // total con info de Xmax
    int evPorBin[nBinsth+1];
    for(int i = 0; i <= nBinsth; i++){
        evPorBin[i] = datosRC_bin[i].size();
        nRC += evPorBin[i];
        if(i > 0) nRC_xMax += evPorBin[i];
    }

    int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque
    //loop sobre porcentaje de livianos que voy a descartar
    for(int p = 0; p < fracs.size(); p++){
        // Saco fracs[p] eventos de cada bin (= a sacar fracs[p] del total)
        for(int bin = 1; bin <= nBinsth; bin++){
            for(int i = (p == 0? 0:std::round(fracs[p-1]*evPorBin[bin])); i < std::round(fracs[p]*evPorBin[bin]); i++){
                if(datosRC_bin[bin].size() != 0) datosRC_bin[bin].pop_back(), sacados++;
            }
        }
        // Me armo la nueva estructura de RayosCosmicos para calcular el histograma
        int nRC_p = nRC - sacados;
        int n_ = 0;
        RayosCosmicos datosRC;
        datosRC.n = nRC_p;
        datosRC.E = new float[nRC_p];
        datosRC.th = new float[nRC_p];
        datosRC.posTierra = new coordEc[nRC_p];
        for(int bin = 0; bin <= nBinsth; bin++){
            for(int i = 0; i < datosRC_bin[bin].size(); i++){
                datosRC.E[n_] = datosRC_bin[bin][i].E;
                datosRC.th[n_] = datosRC_bin[bin][i].th;
                datosRC.posTierra[n_] = datosRC_bin[bin][i].posTierra;
                n_++;
            }
        }
        // Calculo el p-value para este caso
        cambiarSemilla(p); // cambio la semilla para que cada fraccion tenga una simulacion distinta (es necesario antes de cada llamada a calcularHistograma)
        pvalueData pvalue = pvaluePuntual(datosRC, obj, nSim[p], pv, false);
        resultado[p] = {1.0*sacados/nRC_xMax, pvalue.pv, nRC_p, pvalue.nObs, pvalue.nEsp, pvalue.postTrial};
    }
    return resultado;
}   

void Analisis::porRigidezEscenario(string nArchivoXmax, unsigned int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth){
    // Chequeos
    if(fracs.size() != nSim.size()){
        cout << "Error: fracs y nSim deben tener la misma cantidad de elementos" << endl;
        exit(1);
    }
    
    ifstream archivoXmax(nArchivoXmax);
    if(!archivoXmax.is_open()){
        cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
        exit(1);
    }
    else{
        cout << "Extrayendo datos de Xmax de: " << nArchivoXmax << endl;
    }
    unsigned long id;
    float th, ra, dec, E, Xmax;
    int Z;
    vector<RayoCosmico2> datosAuger;
    int nAuger = 0;
    while(archivoXmax >> id >> ra >> dec >> th >> E >> Z >> Xmax){
        RayoCosmico2 rc;
        rc.id = id;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        rc.Xmax = Xmax;
        rc.Z = Z;
        datosAuger.push_back(rc);
        nAuger++;
    }
    archivoXmax.close();
    cout << "Numero de eventos total: " << nAuger << endl;

    vector<RayoCosmico2> muestraRandom_base = agruparYTomarMuestra2(datosAuger);
    vector<double> sen2ths;
    for(int i = 0; i < muestraRandom_base.size(); i++) sen2ths.push_back(sin(ang_a_rad(muestraRandom_base[i].th))*sin(ang_a_rad(muestraRandom_base[i].th)));
    vector<vector<RayoCosmico2>> muestraBineada_random;
    muestraBineada_random.resize(nBinsth+1);
    vector<int> bins_sen2th_base = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
    for(int i = 0; i < muestraRandom_base.size(); i++){
        int bin = bins_sen2th_base[i];
        if(muestraRandom_base[i].Xmax == 0.0) bin = 0; // los eventos con Xmax == 0.0 (que son los que no tienen info de Xmax) van al bin 0
        muestraBineada_random[bin].push_back(muestraRandom_base[i]);
    }
    vector<resultAcum> resultado_base = porRigidezAcumulado(nBinsth, muestraBineada_random, obj, pv, fracs, nSim);
    vector<float> nEsp_base;
    for(int i = 0; i < resultado_base.size(); i++) nEsp_base.push_back(resultado_base[i].nEsp);

    string guardarEn = "Resultados/Univ/5bst/Rigidez/sc1_A27E38.dat";
    cout << "Guardando resultados en: " << guardarEn << endl;
    ofstream archivo2(guardarEn,ios::app);
    for(unsigned int n = 0; n < nSimRandom; n++){
        if(n % (nSimRandom < 10 ? 1:nSimRandom/10) == 0) barraProgreso(n, nSimRandom);
        //!!!! NO TIENE SENTIDO AGRUPAR Y TOMAR MUESTRA TODO EL RATO, AGRUPAR AL PRINCIPIO Y DESPUES SOLO TOMAR
        vector<RayoCosmico2> muestraRandom = agruparYTomarMuestra2(datosAuger); // deberia asegurarme que cada muestra sea distinta
        // Bineo los eventos por sen2(th)
        vector<vector<RayoCosmico2>> muestraRandom_bineada;
        muestraRandom_bineada.resize(nBinsth+1);
        vector<int> bins_sen2th = digitize(sen2ths, linspace(0.0, sin(ang_a_rad(60.0))*sin(ang_a_rad(60.0)), nBinsth+1));
        for(int i = 0; i < muestraRandom.size(); i++){
            int bin = bins_sen2th[i];
            if(muestraRandom[i].Xmax == 0.0) bin = 0, bins_sen2th[i] = 0; // los eventos con Xmax == 0.0 (que son los que no tienen info de Xmax) van al bin 0
            muestraRandom_bineada[bin].push_back(muestraRandom[i]);
        }
        // Ordeno por rigidez en cada bin
        for(int bin = 1; bin <= nBinsth; bin++){
            std::sort(muestraRandom_bineada[bin].begin(), muestraRandom_bineada[bin].end(), 
                    [](const RayoCosmico2 &a, const RayoCosmico2 &b) {
                        return a.E/a.Z > b.E/b.Z;
                    });
        }
        int nRC = 0, nRC_xMax = 0; // total con info de Xmax
        int evPorBin[nBinsth+1];
        for(int i = 0; i <= nBinsth; i++){
            evPorBin[i] = muestraRandom_bineada[i].size();
            nRC += evPorBin[i];
            if(i > 0) nRC_xMax += evPorBin[i];
        }
        int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque
        //loop sobre porcentaje de livianos que voy a descartar
        for(int p = 0; p < fracs.size(); p++){
            // Saco fracs[p] eventos de cada bin (= a sacar fracs[p] del total)
            for(int bin = 1; bin <= nBinsth; bin++){
                for(int i = (p == 0? 0:std::round(fracs[p-1]*evPorBin[bin])); i < std::round(fracs[p]*evPorBin[bin]); i++){
                    if(muestraRandom_bineada[bin].size() != 0) muestraRandom_bineada[bin].pop_back(), sacados++;
                }
            }
            // todo esto no hace falta puedo calcular directamente los eventos en el bin de interes
            int nRC_p = nRC - sacados;
            int n_ = 0;
            RayosCosmicos datosRC;
            datosRC.n = nRC_p;
            datosRC.E = new float[nRC_p];
            datosRC.posTierra = new coordEc[nRC_p];
            for(int bin = 0; bin <= nBinsth; bin++){
                for(int i = 0; i < muestraRandom_bineada[bin].size(); i++){
                    datosRC.E[n_] = muestraRandom_bineada[bin][i].E;
                    datosRC.posTierra[n_] = muestraRandom_bineada[bin][i].posTierra;
                    n_++;
                }
            }
            int *nEvs = new int[EBINS*ANGBINS]();
            separarEventos(obj, datosRC, nEvs);
            int ebin_pv = pv.Eth - EBusq[0];
            int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
            int idx = ebin_pv*ANGBINS + angbin;
            float nEsp = nEsp_base[p];
            int nObs = nEvs[idx];
            float pvalue;
            if(nObs != 0) pvalue = binomialProbabilityGreaterThan(nRC_p, nObs, nEsp/nRC_p);
            else pvalue = 1.0;
            double postTrial = 0.0;
            // if(penalizar){
            //     float nEsp2[EBINS*ANGBINS];
            //     for(int idx = 0; idx < EBINS*ANGBINS; idx++) nEsp2[idx] = 1.0*h_nEvSim[idx]/nSim;
            //     postTrial = penalizacionAprox(nSim*100, pvalue, nEsp2, datosRC);
            // }
            archivo2 << 1.0*sacados/nRC_xMax << " " << pvalue << " " << nRC_p << " " << nObs << " " << nEsp << " " << postTrial << endl;
            delete[] nEvs;
        }
    }
    barraProgreso(nSimRandom, nSimRandom);
    archivo2.close();
}