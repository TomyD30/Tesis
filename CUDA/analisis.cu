/*
    Codigo que va a contener todos los analisis
*/

#define CUDA_CALL(call) \
do { \
    cudaError_t err = call; \
    if(err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in file '%s' in line %i: %s.\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#include "analisis.cuh"

void Analisis::cargarDatosAuger(string NarchivoAuger , float Emin){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    float E, ra, dec;
    float Eth = EBusq[EBINS-1];
    int i = 1;
    vector<RayoCosmico> aux;
    while(archivoAuger >> ra >> dec >> E){
        if(E < Emin) break;
        if(E < Eth){ //cuento cuantos eventos hay en cada energia
            nEvxE[(int)(Eth-Emin)] = nAuger; 
            i++; 
            Eth = EBusq[EBINS-i];
        }
        nAuger++;
        RayoCosmico rc({ang_a_rad(ra), ang_a_rad(dec)}, E);
        aux.push_back(rc);
    }
    nEvxE[0] = nAuger;
    archivoAuger.close();
    evAuger = new RayoCosmico[nAuger];
    for(int i = 0; i < nAuger; i++) evAuger[i] = aux[i];
}

 __host__ __device__ void Analisis::separarEventos(coordEc obj, int* nEvxEyA){
    for(int i = 0; i < nAuger; i++){
        float d = anguloEntreDosPuntos(obj, evAuger[i].posTierra)*180/M_PI;
        int angbin = angBin(d);
        int ebin = min(evAuger[i].E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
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

__global__ void calcularHistograma(int nAuger, RayoCosmico *evAuger, float *nEvSim, float *EBusq, coordEc obj, int nSim){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i < nAuger){
        float E = evAuger[i].E;
        int e = min(E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        coordEc posTierra = angsIsotropicos();
        float d = anguloEntreDosPuntos(obj, posTierra)*180/M_PI;
        int angbin = angBin(d);
        if(angbin < ANGBINS) atomicAdd(&nEvSim[e*ANGBINS + angbin],1.0/nSim); //primero solo sumo en el bin limite y despues sumo lo que falta
    }
}

__global__ void sumarCumulativo2(int *vec, int nbins1, int nbins2){
    for(int e = nbins1-1 ; e >= 0 ; e--){
        for(int a = 0 ; a < nbins2 ; a++){
            if(a > 0) vec[e*nbins2 + a] += vec[e*nbins2 + (a-1)]; //sumo el angulo anterior
            if(e < nbins1-1) vec[e*nbins2 + a] += vec[(e+1)*nbins2 + a]; //sumo el threshold superior
            if(a > 0 && e < nbins1-1) vec[e*nbins2 + a] -= vec[(e+1)*nbins2 + a-1]; //esto es para no sumar 2 veces
        }
    }
}

// (Por ahora) Solo Cen A
void Analisis::targetedPValue(){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    int *nEvAuger = new int[EBINS*ANGBINS](); //guarda el numero de eventos observados por el Auger por cada bin de energia y angulo
    separarEventos(obj, nEvAuger);
    ofstream archivo("evAuger_CenA");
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
    // int *nEvSim; //guarda el numero de eventos simulados por cada bin de energia y angulo
    // CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(int)));
    // CUDA_CALL(cudaDeviceSynchronize());
    // CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(int)));
    // CUDA_CALL(cudaDeviceSynchronize());
    //cambio a float por temas del int maximo
    float *nEvSim; //guarda el numero de eventos simulados por cada bin de energia y angulo
    CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(float)));
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(float)));
    CUDA_CALL(cudaDeviceSynchronize());

    RayoCosmico *d_evAuger;
    CUDA_CALL(cudaMalloc(&d_evAuger, nAuger*sizeof(RayoCosmico)));
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaMemcpy(d_evAuger, evAuger, nAuger*sizeof(RayoCosmico), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaDeviceSynchronize());
    cout << "nAuger: " << nAuger << endl;

    float* d_EBusq;
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaDeviceSynchronize());

    // curandStatePhilox4_32_10_t *devStates;

    //Loop sobre el numero de simulaciones isotropicas
    for(int n = 0; n < nSim; n++){
        // if(n%1000 == 0) initCurand(n, nAuger*1000*4, devStates);
        calcularHistograma<<<(nAuger + 255) / 256, 256>>>(nAuger, d_evAuger, nEvSim, d_EBusq, obj, nSim);
        cudaDeviceSynchronize();
    }
    cout << "Histograma calculado" << endl;
    // int *h_nEvSim = new int[EBINS*ANGBINS]; //esto es temporal, se que es mejor hacer todo en el device
    // CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(int), cudaMemcpyDeviceToHost));
    float *h_nEvSim = new float[EBINS*ANGBINS]; //esto es temporal, se que es mejor hacer todo en el device
    CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(float), cudaMemcpyDeviceToHost));
    // cudaFree(nEvSim);
    // sumo lo que falta (cumulativo)
    sumarCumulativo(h_nEvSim,EBINS,ANGBINS);
    // sumarCumulativo2<<<1,1>>>(nEvSim,EBINS,ANGBINS);
    cout << "Histograma finalizado" << endl;
    // Comparacion entre simulaciones y los datos del Auger
    for(int e = 0; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            float nEsp = h_nEvSim[idx]; //numero de eventos promedio esperado en la distribucion isotropica
            int nObs = nEvAuger[idx];
            // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
            if(nObs != 0) prob[idx] = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp/nEvxE[e]); //? cual es el n de la binomial y por que  
            else prob[idx] = 1.0;
        }
    }
    ofstream archivo2("pvalues");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo2 << prob[e*ANGBINS+a] << " ";
        }
        archivo2 << endl;
    }
    archivo2.close();
    ofstream archivo3("nEsp");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo3 << h_nEvSim[e*ANGBINS+a] << " ";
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
    cout << "Se observan " << nEvAuger[eMin*ANGBINS+aMin] << " eventos y se esperaban " << 1.0*h_nEvSim[eMin*ANGBINS+aMin] << endl;
}

void Analisis::porRigidez(){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    ifstream archivo("../Datos/datos2022_38EeV_R.dat");
    float ra, dec, E, R;
    int binth;
    int Nbinsth = 5; //la cantidad de bins que separo en sen2(th)
    vector<RayoCosmico> datosAuger_bin[Nbinsth+1];
    while(archivo >> ra >> dec >> E >> R >> binth){
        // if(E < 41.0) continue;
        RayoCosmico rc;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        datosAuger_bin[binth].push_back(rc);
        nAuger++; //! ojo que esto deberia ver que no se solape con cargarDatosAuger();
    }
    cout << "Numero de eventos total: " << nAuger << endl;
    int N = nAuger - datosAuger_bin[0].size();
    cout << "Datos con rigidez: " << N << endl;

    float* d_EBusq;
    CUDA_CALL(cudaMalloc(&d_EBusq, EBINS*sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_EBusq, EBusq, EBINS*sizeof(float), cudaMemcpyHostToDevice));

    pvalueData pv = {2.1e-7, 38.0, 27.0}; //!

    ofstream archivo2("Resultados/pvalues_R.dat");
    //loop sobre porcentaje de livianos que voy a descartar
    int evASacar_prev = 0;
    for(int p = 0; p <= 100; p += 10){
        int evASacar = (1.0*p/100)*N/Nbinsth; // numero de eventos a sacar por bin
        for(int bin = 1; bin <= Nbinsth; bin++){
            for(int i = 0; i < evASacar - evASacar_prev; i++){
                if(datosAuger_bin[bin].size() != 0) datosAuger_bin[bin].pop_back();
            }
        }
        evASacar_prev = evASacar;
        int nAuger_2 = nAuger - evASacar*Nbinsth;
        int n_ = 0;
        RayoCosmico *datosAuger = new RayoCosmico[nAuger_2];
        for(int bin = 0; bin <= Nbinsth; bin++){
            for(int i = 0; i < datosAuger_bin[bin].size(); i++){
                datosAuger[n_] = datosAuger_bin[bin][i];
                n_++;
            }
        }
        RayoCosmico *d_evAuger;
        CUDA_CALL(cudaMalloc(&d_evAuger, nAuger_2*sizeof(RayoCosmico)));
        CUDA_CALL(cudaMemcpy(d_evAuger, datosAuger, nAuger_2*sizeof(RayoCosmico), cudaMemcpyHostToDevice));
        int nEvxE_2[EBINS]; //temporal
        for(int i = 0; i < EBINS; i++) nEvxE_2[i] = 0;
        calcularnEvxE(nEvxE_2,datosAuger,nAuger_2);
        int *nEvAuger_2 = new int[EBINS*ANGBINS]();
        separarEventos2(obj, nEvAuger_2, datosAuger,nAuger_2);
        float *nEvSim;
        CUDA_CALL(cudaMalloc(&nEvSim, EBINS*ANGBINS*sizeof(float)));
        CUDA_CALL(cudaMemset(nEvSim, 0, EBINS*ANGBINS*sizeof(float)));
        for(int n = 0; n < nSim; n++){ //! hace falta generarlo para cada porcentaje? capaz puedo usar el mismo
            calcularHistograma<<<(nAuger_2 + 255) / 256, 256>>>(nAuger_2, d_evAuger, nEvSim, d_EBusq, obj, nSim);
        }
        float *h_nEvSim = new float[EBINS*ANGBINS];
        CUDA_CALL(cudaMemcpy(h_nEvSim, nEvSim, EBINS*ANGBINS*sizeof(float), cudaMemcpyDeviceToHost));
        sumarCumulativo(h_nEvSim,EBINS,ANGBINS);
        int ebin_pv = pv.Eth - EBusq[0];
        int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
        int idx = ebin_pv*ANGBINS + angbin;
        float nEsp = h_nEvSim[idx];
        int nObs = nEvAuger_2[idx];
        float pvalue_2;
        if(nObs != 0) pvalue_2 = binomialProbabilityGreaterThan(nEvxE_2[ebin_pv], nObs, nEsp/nEvxE_2[ebin_pv]);
        else pvalue_2 = 1.0;
        cout << "Porcentaje: " << p << " | nEv: " << nAuger_2 << " | p-value: " << pvalue_2 << endl;
        archivo2 << p << " " << pvalue_2 << endl;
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