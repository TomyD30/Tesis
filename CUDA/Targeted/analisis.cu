/*
    Codigo que va a contener todos los analisis
*/

#include "analisis.cuh"

Analisis::Analisis(coordEc obj) : obj(obj) {
    cout << "Analisis Targeted con objeto de interes: " << obj.ra << ", " << obj.dec << endl;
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

void Analisis::targetedPValue(int nSim){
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
    histG *nEvSim; //guarda el numero de eventos simulados por cada bin de energia y angulo
    CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(histG)));
    CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(histG)));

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
    float pvalue = 1.0;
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

__global__ void precalcularProbBin(float *probs, int nObsMax, float *nEsp, int *nEvxE){ //aca nEvxE podria ser shared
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
__global__ void calcularPostTrial(int *postTrial, hist *nEvSims, float pvalue, float *probs, int nSim){
    int idxSim = threadIdx.x + blockIdx.x * blockDim.x;
    if(idxSim >= nSim) return;
    // sumarCumulativo(nEvSims,EBINS,ANGBINS,nSim);  //! usar algebra lineal (F(x,y)=d^2/dxdy p(x,y), SPARSE) o Fourier
    //Comparacion entre la simulacion y los valores medios obtenidos en p-value
    float localMin = 1.0;
    float prob;
    for(int e = 0; e < EBINS; e++){ //! podria hacer esto kernel y usar shared memory entre bins de energia
        for(int a = 0; a < ANGBINS; a++){
            int nObs = nEvSims[idxSim*EBINS*ANGBINS + e*ANGBINS + a]; //! OJO: deberia ver que hago si nObs > nObsMax (seria raro que pase igual)
            prob = probs[nObs*EBINS*ANGBINS + e*ANGBINS + a];
            // prob = probs[(e*ANGBINS + a)*1024 + nObs];
            if(prob < localMin) localMin = prob;
        }
    }
    if(localMin <= pvalue) atomicAdd(&postTrial[0],1);
}

void Analisis::targetedPenalization(int nSim, float pvalue){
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
    int *postTrial;
    CUDA_CALL(cudaMalloc(&postTrial, 1*sizeof(int)));
    CUDA_CALL(cudaMemset(postTrial, 0, 1*sizeof(int)));
    int numBloques = (nSim+99999)/100000;
    for(int b = 0; b < numBloques; b++){
        int nSimBloque = min(100000, nSim - b*100000);
        inicializarNumerosAleatorios(time(NULL) | b);
        hist *nEvSims; //aca uso unsigned int por tema de memoria
        CUDA_CALL(cudaMalloc(&nEvSims, nSimBloque*EBINS*ANGBINS*sizeof(hist)));
        CUDA_CALL(cudaMemset(nEvSims, 0, nSimBloque*EBINS*ANGBINS*sizeof(hist)));
        dim3 threadsPerBlock(NUMTHREADS);
        dim3 numBlocks2(nSimBloque,(nAuger + NUMTHREADS - 1)/NUMTHREADS);
        calcularHistogramas<<<numBlocks2,threadsPerBlock>>>(nEvSims, nAuger, d_energias, d_EBusq, obj, nSimBloque);
        CUDA_CALL(cudaDeviceSynchronize());
        kernels::sumarCumulativo(nEvSims,EBINS,ANGBINS,nSimBloque); //sumo lo que falta (cumulativo)
        calcularPostTrial<<<(nSimBloque+NUMTHREADS-1)/NUMTHREADS,NUMTHREADS>>>(postTrial, nEvSims, pvalue, probs, nSim);
        CUDA_CALL(cudaDeviceSynchronize());
        CUDA_CALL(cudaFree(nEvSims));
    }

    int *h_postTrial = new int[1];
    CUDA_CALL(cudaMemcpy(h_postTrial, postTrial, 1*sizeof(int), cudaMemcpyDeviceToHost));

    cout << "Post-trial: " << 1.0*h_postTrial[0]/nSim << endl;

    CUDA_CALL(cudaFree(d_energias));
    CUDA_CALL(cudaFree(d_EBusq));
    CUDA_CALL(cudaFree(d_nEvxE));
    CUDA_CALL(cudaFree(d_nEsp));
    CUDA_CALL(cudaFree(probs));
    CUDA_CALL(cudaFree(postTrial));
}

const double xref = 742.0, l = 22.3;
double pseudoRigidez(double E, double Xmax19){
    return E*(2*exp((Xmax19-xref)/l));
}
const double D10 = 58.0;
double Xmax_a_Xmax19(double E, double Xmax){
    return Xmax - D10*log10(E/10.0);
}

pvalueData Analisis::pvaluePuntual(RayosCosmicos &datosRC, coordEc obj, int nSim, const pvalueData &pv){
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

    // Copio al host
    histG *h_nEvSim = new histG[EBINS*ANGBINS];
    CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(histG), cudaMemcpyDeviceToHost));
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
    CUDA_CALL(cudaFree(d_energias));
    CUDA_CALL(cudaFree(nEvSim));
    free(nEvs); 
    return {pvalue, pv.Eth, pv.ang, nObs};
}

vector<resultAcum> Analisis::porRigidezAcumulado(int nBinsth, vector<vector<RayoCosmico>> &datosRC_bin, const coordEc &obj, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim){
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

    int nRC = 0, nRC_xMax = 0; // total, total con info de Xmax
    int evPorBin[nBinsth+1];
    for(int i = 0; i <= nBinsth; i++){
        evPorBin[i] = datosRC_bin[i].size();
        nRC += evPorBin[i];
        if(i > 0) nRC_xMax += evPorBin[i];
    }

    //loop sobre porcentaje de livianos que voy a descartar
    int sacados = 0; //como la division en bins puede no ser entera, cuento cuantos eventos saque
    for(int p = 0; p < fracs.size(); p++){
        // Saco fracs[p] eventos de cada bin (= a sacar fracs[p] del total)
        if(p != 0){ //! no me gusta todo esto asi, ver de mejorar
            for(int bin = 1; bin <= nBinsth; bin++){
                for(int i = std::round(fracs[p-1]*evPorBin[bin]); i < std::round(fracs[p]*evPorBin[bin]); i++){
                    if(datosRC_bin[bin].size() != 0) datosRC_bin[bin].pop_back(), sacados++;
                }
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
        pvalueData pvalue = pvaluePuntual(datosRC, obj, nSim[p], pv);
        resultado[p] = {1.0*sacados/nRC_xMax, pvalue.pv, nRC_p, pvalue.nObs};
    }
    return resultado;
}   

vector<resultData2> Analisis::porRigidezNoAcumulado(int nRC, int Nbinsth, vector<vector<RayoCosmico>> &datosRC_bin, const coordEc &obj, float *EBusq, int nSim){
    vector<resultData2> resultado;
    // Ordeno por pseudo-rigidez en cada bin
    for (int bin = 1; bin <= Nbinsth; bin++) {
        std::sort(datosRC_bin[bin].begin(), datosRC_bin[bin].end(), 
                  [](const RayoCosmico &a, const RayoCosmico &b) {
                      return pseudoRigidez(a.E,Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E,Xmax_a_Xmax19(b.E,b.Xmax));
                  });
    }

    int N = nRC - datosRC_bin[0].size();

    int evPorBin[Nbinsth+1];
    for(int i = 0; i <= Nbinsth; i++) evPorBin[i] = datosRC_bin[i].size();

    pvalueData pv = {2.1e-7, 38.0, 27.0}; //!

    //loop sobre porcentaje de livianos que voy a descartar
    vector<vector<float>> rangos = {{0.0,0.1},{0.1,0.2},
                                    {0.2,0.3},{0.3,0.4},
                                    {0.4,0.5},{0.5,0.6},
                                    {0.6,0.7},{0.7,0.8},
                                    {0.8,0.9},{0.9,1.0}};
    // int nSimm[10] = {100000,1000000,1000000,100000,100000,100000,100000,100000,100000,100000}; //numero de simulaciones para cada fraccion (temporal)
    for(int r = 0; r < rangos.size(); r++){
        float p1 = rangos[r][0], p2 = rangos[r][1];
        vector<vector<RayoCosmico>> datosRC_bin_rango;
        datosRC_bin_rango.resize(Nbinsth+1);
        int nRC_rango = 0;
        // Saco tantos eventos como determine el rango
        for(int bin = 1; bin <= Nbinsth; bin++){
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
        for(int bin = 0; bin <= Nbinsth; bin++){
            for(int i = 0; i < datosRC_bin_rango[bin].size(); i++){
                datosRC.E[n_] = datosRC_bin_rango[bin][i].E;
                datosRC.th[n_] = datosRC_bin_rango[bin][i].th;
                datosRC.posTierra[n_] = datosRC_bin_rango[bin][i].posTierra;
                n_++;
            }
        }
        // Calculo el p-value para este caso
        cambiarSemilla(r); // cambio la semilla para que cada rango tenga una simulacion distinta (es necesario antes de cada llamada a calcularHistograma)
        pvalueData pvalue = pvaluePuntual(datosRC, obj, nSim, pv);
        resultado.push_back({rangos[r], pvalue.pv, nRC_rango, pvalue.nObs});
    }
    return resultado;
}

void Analisis::porRigidezRandom(string nArchivoXmax, int nSimRandom, const pvalueData &pv, vector<float> fracs, vector<int> nSim, bool acumulado, int nBinsth){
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
    vector<resultAcum> resultadoAcumulado;
    vector<resultData2> resultadoNoAcumulado;
    // Escribo los resultados en un archivo
    string guardarEn = "Resultados/Univ/5bst/pR_40s_gpushort.dat";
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
        if(acumulado){
            resultadoAcumulado = porRigidezAcumulado(nBinsth, datosRC_bin, obj, pv, fracs, nSim);
            for(int i = 0; i < resultadoAcumulado.size(); i++) archivo2 << resultadoAcumulado[i].f << " " << resultadoAcumulado[i].pv << " " << 
                                                                resultadoAcumulado[i].nRC << " " << resultadoAcumulado[i].nObs << endl;
        }
        else{
            // resultadoNoAcumulado = porRigidezNoAcumulado(nAuger, Nbinsth, datosRC_bin, obj, EBusq, nSim);
            // for(int i = 0; i < resultadoNoAcumulado.size(); i++) archivo2 << resultadoNoAcumulado[i].rango[0] << " " << resultadoNoAcumulado[i].rango[1] << " " 
                                                                    // << resultadoNoAcumulado[i].pv << " " << resultadoNoAcumulado[i].nRC << " " << resultadoNoAcumulado[i].nObs << endl;
        }
    }
    barraProgreso(nSimRandom, nSimRandom);
    archivo2.close();
}