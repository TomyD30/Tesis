#include "likelihood.cuh"

void SCAN2DCompleto(float Eth, string modelo, string archivoAuger){
    clock_t start, end;
    start = clock();

    // Exposicion
    fstream archivoExpo("Resultados/expoAuger.dat", ios::in | ios::out);
    Mapa exposicion = obtenerMapa(NSIDE);
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    if(!archivoExpo.is_open()){
        cerr << "Archivo de exposicion no existe. Creando uno nuevo..." << endl;
        vector<double> expoVert(npix);
        vector<double> expoHor(npix);
        double dec;
        for(int i = 0; i < npix; i++){
            coordEsf pixPos = exposicion.pixeles[i];
            dec = cambioDeCoordenadas(pixPos,"gal","eq").ang2;
            expoVert[i] = expoAuger(dec, theta_minV, theta_maxV);
            expoHor[i] = expoAuger(dec, theta_minI, theta_maxI);
        }
        double expoVertTotal = sumar(expoVert.data(), npix);
        double expoHorTotal = sumar(expoHor.data(), npix);
        for(int i = 0; i < npix; i++) exposicion.valores[i] = expoVert[i]/expoVertTotal*fracVert + expoHor[i]/expoHorTotal*(1-fracVert);
        for(int i = 0; i < npix; i++) archivoExpo << exposicion.valores[i] << endl;
    }else{
        cout << "Cargando exposicion desde archivo..." << endl;
        for(int i = 0; i < npix; i++) archivoExpo >> exposicion.valores[i];
    }
    archivoExpo.close();

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    string archivoModelo = "Catalogos Atenuados/" + modelo + "/HECF2023.dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");
    // RayosCosmicos evsAuger = cargarDatosAuger_porRigidez("Datos/2022_38EeV_100He.dat", 20.0, "eq", "gal", "deg", true);
    RayosCosmicos evsAuger = cargarDatosAuger(archivoAuger, Eth, "eq", "gal", "deg", true);

    // evsAuger = agruparYTomarMuestra(evsAuger);

    int nAuger = evsAuger.n;
    cout << "Eventos Auger: " << nAuger << endl;
    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    // Paso a device
    coordEsf *pixeles_d;
    CUDA_CALL(cudaMalloc((void**)&pixeles_d, npix*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(pixeles_d, exposicion.pixeles, npix*sizeof(coordEsf), cudaMemcpyHostToDevice));
    double *exposicion_d;
    cudaMalloc((void**)&exposicion_d, npix*sizeof(double));
    cudaMemcpy(exposicion_d, exposicion.valores, npix*sizeof(double), cudaMemcpyHostToDevice);
    delete[] exposicion.pixeles; 
    delete[] exposicion.valores;
    double *n_H0_d;
    cudaMalloc((void**)&n_H0_d, npix*sizeof(double));
    cudaMemcpy(n_H0_d, n_H0, npix*sizeof(double), cudaMemcpyHostToDevice);
    delete[] n_H0;
    coordEsf *obj_pos;
    cudaMalloc((void**)&obj_pos, objetos.n*sizeof(coordEsf));
    cudaMemcpy(obj_pos, objetos.pos, objetos.n*sizeof(coordEsf), cudaMemcpyHostToDevice);
    delete[] objetos.pos;
    double *obj_flujo_aten;
    cudaMalloc((void**)&obj_flujo_aten, objetos.n*sizeof(double));
    cudaMemcpy(obj_flujo_aten, objetos.flujo_aten, objetos.n*sizeof(double), cudaMemcpyHostToDevice);
    delete[] objetos.flujo_aten;

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;
    
    // Calculo la señal de los objetos para todos los thetas y luego recorro alpha (no es facil mandar todo de una ya que ocupa mucha memoria)
    // vector<double> TSs, thetas, alphas;
    clock_t start_s, end_s;
    // Sumo las señales de los objetos en cada pixel y theta
    start_s = clock();
    thrust::device_vector<double> s_por_pix(npix*nThetas, 0.0);
    dim3 gridSize((npix + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, npix, pixeles_d, exposicion_d, nObj, obj_pos, obj_flujo_aten, thrust::raw_pointer_cast(s_por_pix.data()));
    CUDA_CALL(cudaDeviceSynchronize()); 
    // Calculo la normalizacion de la señal
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / npix;});
    thrust::reduce_by_key(keys_aux, keys_aux + npix*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
    end_s = clock();
    double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;

    // thrust::host_vector<double> s_por_pix_h = s_por_pix;
    // ofstream archivoSenal("Resultados/HECF2023/" + modelo + "_senal.txt");
    // double thetaAGuardar = 15.0;
    // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
    // for(int i = npix*(idxThetaAGuardar-1); i < npix*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
    // archivoSenal.close();
    // cout << "Señal con theta=" << thetaAGuardar << " guardada en Resultados/HECF2023/" + modelo + "_senal.txt" << endl;

    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());
    int *conteoEventos = new int[npix]();
    int npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
    vector<int> pixelesDatos; // Vector para almacenar los pixeles con datos
    for(int i = 0; i < evsAuger.n; i++){
        coordEsf pos = evsAuger.posTierra[i]; // estas coordenadas estan en galacticas
        int pix = ang2pix(pos, true);
        conteoEventos[pix]++;
        if(conteoEventos[pix] == 1){
            npixDatos++;
            pixelesDatos.push_back(pix);
        }
    }
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    cudaMemcpy(conteoEventos_d, conteoEventos, npix*sizeof(int), cudaMemcpyHostToDevice);
    delete[] conteoEventos;
    int *pixelesDatos_d;
    cudaMalloc((void**)&pixelesDatos_d, npixDatos*sizeof(int));
    cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice);
    // Calculo la hipotesis n_H1 a testear
            
    // resultTS resultado = calcularTSmax(npix, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
    //                                     normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d);

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    calcularTSs(npix, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                        normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
    auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
    int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
    double tsmax = *max_iter; // Valor del máximo en el bloque
    double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
    double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
    resultTS resultado = {tsmax, thetamax, alphamax};
    // Guardo los ts, thetas y alpha para crear un mapa
    ofstream salida("Resultados/HECF2023_test/" + to_string(Eth) + "EeV_" + modelo + "_mapaTSs.txt");
    thrust::host_vector<double> TSs_h = TSs;
    salida << "theta alpha TS" << endl;
    for(int i = 0; i < nThetas; i++){
        double theta = limtheta1 + i*steptheta;
        for(int j = 0; j < nAlphas; j++){
            double alpha = limalpha1 + j*stepalpha;
            salida << theta << " " << alpha << " " << TSs_h[j*nThetas + i] << endl;
        }
    }
    salida.close();

    cudaFree(conteoEventos_d);
    cudaFree(pixelesDatos_d);

    string guardarEn = "Resultados/HECF2023_test/" + to_string(Eth) + "EeV_" + modelo + ".txt";
    ofstream archivoTSs(guardarEn);
    archivoTSs << "theta alpha TS" << endl;
    archivoTSs << resultado.thetamax << " " << resultado.alphamax << " " << resultado.tsmax << endl;
    cout << "Theta máximo: " << resultado.thetamax << " grados" << endl;
    cout << "Alpha máximo: " << resultado.alphamax << endl;
    cout << "Máximo TS encontrado: " << resultado.tsmax << endl;
    archivoTSs.close();
    cout << "Resultados guardados en " << guardarEn << endl;

    // cout << "Máximo TS encontrado: " << tsmax << endl;
    // cout << "Theta máximo: " << thetamax << " grados" << endl;    
    // cout << "Alpha máximo: " << alphamax << endl;

    // // Copio el mapa en un archivo
    // ofstream salida("Resultados/mapaTSs.txt");
    // salida << "theta alpha TS" << endl;
    // for(size_t i = 0; i < TSs.size(); i++){
    //     salida << thetas[i] << " " << alphas[i] << " " << TSs[i] << endl;
    // }

    end = clock();
    double tiempo = double(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << tiempo << " segundos." << endl;
}

void SCAN2DyEth(const string catalogo, const vector<double> &energias){
    // Exposicion
    fstream archivoExpo("Resultados/expoAuger.dat", ios::in | ios::out);
    Mapa exposicion = obtenerMapa(NSIDE);
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    if(!archivoExpo.is_open()){
        cerr << "Archivo de exposicion no existe. Creando uno nuevo..." << endl;
        vector<double> expoVert(npix);
        vector<double> expoHor(npix);
        double dec;
        for(int i = 0; i < npix; i++){
            coordEsf pixPos = exposicion.pixeles[i];
            dec = cambioDeCoordenadas(pixPos,"gal","eq").ang2;
            expoVert[i] = expoAuger(dec, theta_minV, theta_maxV);
            expoHor[i] = expoAuger(dec, theta_minI, theta_maxI);
        }
        double expoVertTotal = sumar(expoVert.data(), npix);
        double expoHorTotal = sumar(expoHor.data(), npix);
        for(int i = 0; i < npix; i++) exposicion.valores[i] = expoVert[i]/expoVertTotal*fracVert + expoHor[i]/expoHorTotal*(1-fracVert);
        for(int i = 0; i < npix; i++) archivoExpo << exposicion.valores[i] << endl;
    }else{
        cout << "Cargando exposicion desde archivo..." << endl;
        for(int i = 0; i < npix; i++) archivoExpo >> exposicion.valores[i];
    }
    archivoExpo.close();

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    string archivoModelo = "Catalogos/" + catalogo + ".dat";
    cout << "Cargando catalogo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el catalogo: " << nObj << endl;

    // Paso a device
    coordEsf *pixeles_d;
    CUDA_CALL(cudaMalloc((void**)&pixeles_d, npix*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(pixeles_d, exposicion.pixeles, npix*sizeof(coordEsf), cudaMemcpyHostToDevice));
    double *exposicion_d;
    cudaMalloc((void**)&exposicion_d, npix*sizeof(double));
    cudaMemcpy(exposicion_d, exposicion.valores, npix*sizeof(double), cudaMemcpyHostToDevice);
    delete[] exposicion.pixeles; 
    delete[] exposicion.valores;
    double *n_H0_d;
    cudaMalloc((void**)&n_H0_d, npix*sizeof(double));
    cudaMemcpy(n_H0_d, n_H0, npix*sizeof(double), cudaMemcpyHostToDevice);
    delete[] n_H0;
    coordEsf *obj_pos;
    cudaMalloc((void**)&obj_pos, objetos.n*sizeof(coordEsf));
    cudaMemcpy(obj_pos, objetos.pos, objetos.n*sizeof(coordEsf), cudaMemcpyHostToDevice);
    delete[] objetos.pos;
    double *obj_flujo_aten;
    cudaMalloc((void**)&obj_flujo_aten, objetos.n*sizeof(double));

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    thrust::device_vector<double> s_por_pix(npix*nThetas);
    thrust::device_vector<double> normas(nThetas);
    dim3 gridSize((npix + NUMTHREADS - 1) / NUMTHREADS, nThetas);

    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    int *pixelesDatos_d;
    cudaMalloc((void**)&pixelesDatos_d, npix*sizeof(int));
    vector<int> conteoEventos(npix);
    vector<int> pixelesDatos; // Vector para almacenar los pixeles con datos

    thrust::device_vector<double> TSs(nThetas*nAlphas);

    RayosCosmicos evsAuger = cargarDatosAuger("../../Datos/2022_32EeV.dat", 32.0, "eq", "gal", "deg", true);
    cout << "Eventos Auger cargados: " << evsAuger.n << endl;

    string guardarEn = "Resultados/ScanEnE/HECF2023/" + catalogo + ".dat";
    crearCarpeta("Resultados/ScanEnE/HECF2023/");
    ofstream archivoTSs(guardarEn);
    archivoTSs << "Eth theta alpha TS" << endl;
    vector<resultTS> resultados;
    for(size_t i = 0; i < energias.size(); i++){
        double eth = energias[i];
        ostringstream oss;
        oss << fixed << setprecision(1) << eth;
        string carpetaEth = oss.str() + "EeV";
        // cout << "----- Eth = " << eth << " EeV -----" << endl;
        // cargar datos Auger con corte en eth
        // cout << "Eventos Auger con Eth=" << eth << " EeV: " << evsAuger.n << endl;
        actualizarFlujos(objetos, "Catalogos Atenuados/" + catalogo + "/" + carpetaEth + "/HECF2023.dat");

        CUDA_CALL(cudaMemcpy(obj_flujo_aten, objetos.flujo_aten, objetos.n*sizeof(double), cudaMemcpyHostToDevice));

        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, npix, pixeles_d, exposicion_d, nObj, obj_pos, obj_flujo_aten, thrust::raw_pointer_cast(s_por_pix.data()));
        CUDA_CALL(cudaDeviceSynchronize()); 
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / npix;});
        thrust::reduce_by_key(keys_aux, keys_aux + npix*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());

        int npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        pixelesDatos.clear();
        fill(conteoEventos.begin(), conteoEventos.end(), 0);
        for(int i = 0; i < evsAuger.n; i++){
            if(evsAuger.E[i] < eth) continue;
            coordEsf pos = evsAuger.posTierra[i]; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            conteoEventos[pix]++;
            if(conteoEventos[pix] == 1){
                npixDatos++;
                pixelesDatos.push_back(pix);
            }
        }
        cudaMemcpy(conteoEventos_d, conteoEventos.data(), npix*sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice);

        thrust::fill(TSs.begin(), TSs.end(), 0.0);
        calcularTSs(npix, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                        normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo

        archivoTSs << eth << " " << thetamax << " " << alphamax << " " << tsmax << endl;
        resultados.push_back({tsmax, thetamax, alphamax});
    }
    archivoTSs.close();
    cout << "Resultados guardados en " << guardarEn << endl;
    double EthMax = energias[0];
    double TSmax = resultados[0].tsmax;
    double thetaMax = resultados[0].thetamax;
    double alphaMax = resultados[0].alphamax;
    for(size_t i = 1; i < resultados.size(); i++){
        if(resultados[i].tsmax > TSmax){
            TSmax = resultados[i].tsmax;
            EthMax = energias[i];
            thetaMax = resultados[i].thetamax;
            alphaMax = resultados[i].alphamax;
        }
    }
    cout << "Máximo TS encontrado: " << TSmax << " para Eth = " << EthMax << " EeV" << endl;
    cout << "Theta máximo: " << thetaMax << " grados" << endl;
    cout << "Alpha máximo: " << alphaMax << " grados" << endl;
}