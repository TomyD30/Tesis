void probandoDistintasResol(string modelo, int idxEscenario_, int X_, int X_res_){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = idxEscenario_; // 0: CF2023 | 1: sc1 | 2: sc2

    string escenario = escenarios[idxEscenario];

    string parametros = "HECF2023"; // para la atenuacion

    float delta = deltas[idxEscenario]; // magnitud de la deflexion | CF2023: 4.5, sc1: 7.0, sc2: 12.0

    //Cargo las abundancias para la parte ISO
    Abundancias abundanciasISO;
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasISO);
    
    //Cargo la parte del catalogo
    Abundancias abundanciasCatalogo;
    // cargarAbundancias("Escenarios/Abundancias/" + modelo + "/" + escenario + ".dat", abundanciasCatalogo);
    // cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasCatalogo);
    cargarAbundancias("Escenarios/Abundancias/CenA/" + escenario + ".dat", abundanciasCatalogo);

    // Precargo posiciones del modelo
    string archivoModelo = "Catalogos/" + modelo + ".dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    // discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int X = X_; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    int X_res = X_res_;
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal";
    if(X == 1) subCarpeta = "Univ";
    if(X == 2) subCarpeta = "AixNet";
    if(X == 3) subCarpeta = "FD";
    subCarpeta += "_X" + to_string(X_res);

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/distintaResol/" + subCarpeta + "/";
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger);

    int nAuger = evsAuger.size();
    float alpha = 0.055; //fije esta fraccion para que el numero de eventos en 27 grados alredor de CenA sea la misma que en los datos
    int nCatalogo = (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;
    coordEsf cenA_gal = cambioDeCoordenadas({ang_a_rad(201.37), ang_a_rad(-43.02)}, "eq", "gal");

    // genero las muestras
    int nMuestras = 1000;
    cout << "Generando " << nMuestras << " muestras..." << endl;

    //Pregenero Xmaxs
    clock_t start_x, end_x;
    start_x = clock();
    inicializarGenerador(seed);
    int MODEL = 0; // {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"}
    vector<pair<int,int>> elem_posibles = {{1, 1}, {2, 4}, {7, 14}, {14, 28}, {26, 56}}; // (Z, A)
    set<float> energiasUnicas;
    int nAugerConXmax = 0, nVertConXmax = 0, nIncConXmax = 0;
    int nAugerSinXmax = 0, nVertSinXmax = 0, nIncSinXmax = 0;
    for(const auto& ev : evsAuger){
        if(X != 0 && ev.Xmax == 0.0){
            nAugerSinXmax++;
            if(ev.th <= ang_a_rad(60.0)) nVertSinXmax++;
            else nIncSinXmax++;
            continue; //si no estoy generando Solo Gumbel y no tiene info de Xmax no la uso
        }
        energiasUnicas.insert(ev.E);
        nAugerConXmax++;
        if(ev.th <= ang_a_rad(60.0)) nVertConXmax++;
        else nIncConXmax++;
    }
    cout << "Eventos con Xmax: " << nAugerConXmax << " (Vert: " << nVertConXmax << ", Inc: " << nIncConXmax << ")" << endl;
    cout << "Eventos sin Xmax: " << nAugerSinXmax << " (Vert: " << nVertSinXmax << ", Inc: " << nIncSinXmax << ")" << endl;

    int nVertAuger = nVertConXmax + nVertSinXmax, nIncAuger = nIncConXmax + nIncSinXmax;

    int nXmaxs = min(nAuger*nMuestras, 1000); //limito la cantidad de Xmaxs pregenerados para no usar tanta memoria
    map<pair<float,int>, double*> Xmaxs; // clave: (E,Z), valor: Xmax19
    for(auto E : energiasUnicas){
        for(auto elem : elem_posibles){
            int Z = elem.first;
            int A = elem.second;
            double *Xmaxs_aux = new double[nXmaxs];
            GenXmax(nXmaxs, E*1e18, A, MODEL, X_res, Xmaxs_aux);
            Xmaxs[{E,Z}] = Xmaxs_aux;
        }
    }
    end_x = clock();
    double tiempo_x = double(end_x - start_x) / CLOCKS_PER_SEC;
    cout << "Xmaxs pregenerados en " << tiempo_x << " segundos." << endl;

    random_device rd;
    mt19937 gen(seed ? seed : rd());

    clock_t start_m, end_m;
    start_m = clock();
    vector<vector<RCDet2>> muestras(nMuestras, vector<RCDet2>(nAuger));
    // vector<int> conteoPorObjeto(nObj, 0);
    vector<int> eventosPorPixel(NPIX, 0); 
    uniform_real_distribution<> rand01(0.0, 1.0);
    for(int n = 0; n < nMuestras; n++){
        shuffle(evsAuger.begin(), evsAuger.end(), gen);
        vector<RCDet2> &muestra = muestras[n];
        pair<float,int> key;
        int idx_Xmax;
        float fVert;
        for (int i = 0; i < nIso; ++i){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.Z = calcularZ(rc.E, abundanciasISO, gen);
            if(X != 0 and evsAuger[i].Xmax == 0.0){
                rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
                fVert = 1.0*nVertSinXmax/nAugerSinXmax;
            }else{
                key = {rc.E,rc.Z};
                // if(Xmaxs.find(key) == Xmaxs.end()) {
                //     cerr << "Error: No se encontró Xmax para E=" << E << ", Z=" << Z << endl;
                //     exit(1);
                // }
                idx_Xmax = rand01(gen)*nXmaxs;
                rc.Xmax = Xmaxs[key][idx_Xmax];
                fVert = 1.0*nVertConXmax/nAugerConXmax;
            }
            rc.posTierra = cambioDeCoordenadas(angsIsotropicos(gen, fVert),"eq","gal");
            eventosPorPixel[ang2pix(rc.posTierra, true)]++;
            rc.fuente = "iso";
            muestra[i] = rc;
        }
        for (int i = nIso; i < nAuger; ++i){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.Z = calcularZ(rc.E, abundanciasCatalogo, gen);
            if(X != 0 and evsAuger[i].Xmax == 0.0) rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
            else{
                key = {rc.E,rc.Z};
                // if(Xmaxs.find(key) == Xmaxs.end()) {
                //     cerr << "Error: No se encontró Xmax para E=" << E << ", Z=" << Z << endl;
                //     exit(1);
                // }
                idx_Xmax = rand01(gen)*nXmaxs;
                rc.Xmax = Xmaxs[key][idx_Xmax];
            }
            // conteoPorObjeto[idx_obj]++;
            rc.posTierra = cenA_gal;
            interaccionInterGalactica(rc, gen, delta);
            eventosPorPixel[ang2pix(rc.posTierra, true)]++;
            //chequeo que no se salga de rango
            // if(pos.ang2 > M_PI/2) pos.ang2 = M_PI - pos.ang2;
            // if(pos.ang2 < -M_PI/2) pos.ang2 = -M_PI - pos.ang2;
            // if(pos.ang1 > 2*M_PI) pos.ang1 -= 2*M_PI;
            // if(pos.ang1 < 0) pos.ang1 += 2*M_PI;
            rc.fuente = "CenA";
            muestra[i] = rc;
        }
        sort(muestra.begin(), muestra.end(), [](const RCDet2 &a, const RCDet2 &b){
        if (a.Xmax == 0.0 && b.Xmax != 0.0) return true;   // a primero
        if (a.Xmax != 0.0 && b.Xmax == 0.0) return false;  // b primero
        if (a.Xmax == 0.0 && b.Xmax == 0.0) return false;  // no reordenar entre ceros            
        return pseudoRigidez(a.E, Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E, Xmax_a_Xmax19(b.E,b.Xmax)); //ordeno por pseudo-rigidez
        });
        // shuffle(muestra.begin(), muestra.end(), gen);
        if(n == 0){
            ofstream archivoMuestra(carpetaResultados + "muestra_" + escenario + ".dat");
            for(const auto &rc : muestra){
                archivoMuestra << rc.E << " " << rc.Z << " " << rc.Xmax << " " << rc.posTierra.ang1 << " " << rc.posTierra.ang2 << " " << rc.fuente << endl;
            }
            archivoMuestra.close();
        }
    }
    end_m = clock();
    double tiempo_m = double(end_m - start_m) / CLOCKS_PER_SEC;
    cout << "Tiempo de creacion de muestras: " << tiempo_m << " segundos." << endl;
    // return;

    ofstream archivoEventosPorPixel(carpetaResultados + escenario + "_eventosPorPixel.dat");
    for(int i = 0; i < NPIX; i++) archivoEventosPorPixel << eventosPorPixel[i] << endl;
    archivoEventosPorPixel.close();
    // return

    // float flujoTotal = 0.0;
    // for(int i = 0; i < nObj; i++) flujoTotal += objetos.flujo_aten[i];
    // for(int i = 0; i < nObj; i++){
    //     cout << "Objeto " << i << ": " << conteoPorObjeto[i] << "(" << (100.0*conteoPorObjeto[i])/(nMuestras*nCatalogo) << "%)" << "(" << objetos.flujo_aten[i]/flujoTotal*100.0 << "%)" << endl;
    // }
    // return;

    //cuento la cantidad de eventos alrededor de una ventana angular de 27 grados alrededor de Cen A
    vector<int> conteo(nMuestras, 0);
    double anguloVentana = ang_a_rad(27.0);
    for(int n = 0; n < nMuestras; n++){
        vector<RCDet2> &muestra = muestras[n];
        for(int i = 0; i < nAuger; i++){
            double angulo = anguloEntreDosPuntos(muestra[i].posTierra, cenA_gal);
            if(angulo < anguloVentana) conteo[n]++;
        }
    }
    int conteoProm = 0;
    for(int n = 0; n < nMuestras; n++) conteoProm += conteo[n];
    conteoProm /= nMuestras;
    float conteoDesv = 0.0;
    for(int n = 0; n < nMuestras; n++) conteoDesv += (conteo[n]-conteoProm)*(conteo[n]-conteoProm);
    conteoDesv = sqrt(conteoDesv/nMuestras);
    cout << "Conteo promedio alrededor de Cen A en 27 grados: " << conteoProm << " +/- " << conteoDesv << endl;
    // return;

    vector<coordEsf> pixeles(NPIX);
    for(int i = 0; i < NPIX ; i++) pixeles[i] = pix2ang(i), pixeles[i].ang2 = M_PI/2 - pixeles[i].ang2;
    cout << "Número de píxeles: " << NPIX << endl;

    // Paso a device
    coordEsf *pixeles_d;
    CUDA_CALL(cudaMalloc((void**)&pixeles_d, NPIX*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(pixeles_d, pixeles.data(), NPIX*sizeof(coordEsf), cudaMemcpyHostToDevice));
    coordEsf *obj_pos;
    cudaMalloc((void**)&obj_pos, objetos.n*sizeof(coordEsf));
    cudaMemcpy(obj_pos, objetos.pos, objetos.n*sizeof(coordEsf), cudaMemcpyHostToDevice);
    delete[] objetos.pos;

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;

    // Hasta aca comparten todo

    // Declaraciones previas
    vector<int> conteoEventos(NPIX);
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, NPIX*sizeof(int));

    thrust::device_vector<double> s_por_pix(NPIX*nThetas);
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s+
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    vector<float> percentiles = {0.0, 30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    //hipotesis nula
    vector<double> exposicion(NPIX);
    coordEsf pixPos;
    double dec;
    vector<double> expoVert(NPIX);
    vector<double> expoInc(NPIX);
    for(int pix = 0; pix < NPIX; pix++){
        pixPos = pixeles[pix];
        dec = cambioDeCoordenadas(pixPos,"gal","eq").ang2;
        expoVert[pix] = expoAuger(dec, theta_minV, theta_maxV);
        expoInc[pix] = expoAuger(dec, theta_minI, theta_maxI);
    }
    double expoVertTotal = sumar(expoVert.data(), NPIX);
    double expoIncTotal = sumar(expoInc.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicion[pix] = expoVert[pix]/expoVertTotal*nVertAuger + expoInc[pix]/expoIncTotal*nIncAuger;
    double *expo;
    CUDA_CALL(cudaMalloc((void**)&expo, NPIX*sizeof(double)));
    cudaMemcpy(expo, exposicion.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);
    exposicion.clear();
    vector<double> atenuacion(nObj);
    double *flujo;
    CUDA_CALL(cudaMalloc((void**)&flujo, nObj*sizeof(double)));
    double *n_H0 = new double[NPIX];
    double normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));
    for(int i = 0; i < NPIX; i++) n_H0[i] = exposicion[i];
    normaH0 = sumar(n_H0, NPIX);
    for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
    CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    float fDesc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = nAuger*(1.0-fDesc); //descarto solo los eventos con info de Xmax

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacion[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujo, atenuacion.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);

        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo, nObj, obj_pos, flujo, s_por_pix_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / NPIX;});
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = NPIX*(idxThetaAGuardar-1); i < NPIX*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        ofstream resultadosMuestras(carpetaResultados + nombreResultado + "_" + escenario + "_CenA.dat"); // ios::app
        cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
        for(int n = 0; n < nMuestras; n++){
            // gen.seed(seedInicial | n); // otra forma de asegurarse la misma muestra
            if(n%(nMuestras/5) == 0){
                barraProgreso(n, nMuestras);
                cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
            }
            vector<RCDet2> &muestra = muestras[n];
            // resultTS resultado = calcularTS(muestra, NPIX, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
            npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
            fill(conteoEventos.begin(), conteoEventos.end(), 0);
            pixelesDatos.clear();
            for(int i = 0; i < nEv; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos[pix]++;
                if(conteoEventos[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            cudaMemcpy(conteoEventos_d, conteoEventos.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice);
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            thrust::fill(TSs.begin(), TSs.end(), 0.0);
            calcularTSs(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
            auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
            int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
            double tsmax = *max_iter; // Valor del máximo en el bloque
            double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
            double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
            resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
            // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
            thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());
        }
        resultadosMuestras.close();
        ofstream archivoTSpromedio(carpetaResultados + nombreResultado + "_" + escenario + "_CenA_promedio.dat");
        thrust::host_vector<double> TSs_promedio_h = TSs_promedio;
        archivoTSpromedio << "theta alpha TS" << endl;
        for(int i = 0; i < nThetas; i++){
            double theta = limtheta1 + i*steptheta;
            for(int j = 0; j < nAlphas; j++){
                double alpha = limalpha1 + j*stepalpha;
                archivoTSpromedio << theta << " " << alpha << " " << TSs_promedio_h[j*nThetas + i]/nMuestras << endl;
            }
        }
        archivoTSpromedio.close();
    }
}

void manteniendoEstadistica(string modelo, int idxEscenario_, int X_){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = idxEscenario_; // 0: CF2023 | 1: sc1 | 2: sc2

    string escenario = escenarios[idxEscenario];

    string parametros = "HECF2023"; // para la atenuacion

    float delta = deltas[idxEscenario]; // magnitud de la deflexion | CF2023: 4.5, sc1: 7.0, sc2: 12.0

    //Cargo las abundancias para la parte ISO
    Abundancias abundanciasISO;
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasISO);
    
    //Cargo la parte del catalogo
    Abundancias abundanciasCatalogo;
    // cargarAbundancias("Escenarios/Abundancias/" + modelo + "/" + escenario + ".dat", abundanciasCatalogo);
    // cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasCatalogo);
    cargarAbundancias("Escenarios/Abundancias/CenA/" + escenario + ".dat", abundanciasCatalogo);

    // Precargo posiciones del modelo
    string archivoModelo = "Catalogos/" + modelo + ".dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    // discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int X = X_; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    int X_res = X;
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal";
    if(X == 1) subCarpeta = "Univ";
    if(X == 2) subCarpeta = "AixNet";
    if(X == 3) subCarpeta = "FD";

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/manteniendoEstadistica/" + subCarpeta + "/";
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);

    int nAuger = evsAuger.size();
    float alpha = 0.055; //fije esta fraccion para que el numero de eventos en 27 grados alredor de CenA sea la misma que en los datos
    int nCatalogo = (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;
    coordEsf cenA_gal = cambioDeCoordenadas({ang_a_rad(201.37), ang_a_rad(-43.02)}, "eq", "gal");

    // genero las muestras
    int nMuestras = 1000;
    cout << "Generando " << nMuestras << " muestras..." << endl;

    //Pregenero Xmaxs
    clock_t start_x, end_x;
    start_x = clock();
    inicializarGenerador(seed);
    int MODEL = 0; // {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"}
    vector<pair<int,int>> elem_posibles = {{1, 1}, {2, 4}, {7, 14}, {14, 28}, {26, 56}}; // (Z, A)
    set<float> energiasUnicas;
    int nAugerConXmax = 0, nVertConXmax = 0, nIncConXmax = 0;
    int nAugerSinXmax = 0, nVertSinXmax = 0, nIncSinXmax = 0;
    for(const auto& ev : evsAuger){
        if(X != 0 && ev.Xmax == 0.0){
            nAugerSinXmax++;
            if(ev.th <= ang_a_rad(60.0)) nVertSinXmax++;
            else nIncSinXmax++;
            continue; //si no estoy generando Solo Gumbel y no tiene info de Xmax no la uso
        }
        energiasUnicas.insert(ev.E);
        nAugerConXmax++;
        if(ev.th <= ang_a_rad(60.0)) nVertConXmax++;
        else nIncConXmax++;
    }
    cout << "Eventos con Xmax: " << nAugerConXmax << " (Vert: " << nVertConXmax << ", Inc: " << nIncConXmax << ")" << endl;
    cout << "Eventos sin Xmax: " << nAugerSinXmax << " (Vert: " << nVertSinXmax << ", Inc: " << nIncSinXmax << ")" << endl;

    int nVertAuger = nVertConXmax + nVertSinXmax, nIncAuger = nIncConXmax + nIncSinXmax;

    int nXmaxs = min(nAuger*nMuestras, 1000); //limito la cantidad de Xmaxs pregenerados para no usar tanta memoria
    map<pair<float,int>, double*> Xmaxs; // clave: (E,Z), valor: Xmax19
    for(auto E : energiasUnicas){
        for(auto elem : elem_posibles){
            int Z = elem.first;
            int A = elem.second;
            double *Xmaxs_aux = new double[nXmaxs];
            GenXmax(nXmaxs, E*1e18, A, MODEL, X_res, Xmaxs_aux);
            Xmaxs[{E,Z}] = Xmaxs_aux;
        }
    }
    end_x = clock();
    double tiempo_x = double(end_x - start_x) / CLOCKS_PER_SEC;
    cout << "Xmaxs pregenerados en " << tiempo_x << " segundos." << endl;

    random_device rd;
    mt19937 gen(seed ? seed : rd());

    clock_t start_m, end_m;
    start_m = clock();
    vector<vector<RCDet2>> muestras(nMuestras, vector<RCDet2>(nAuger));
    // vector<int> conteoPorObjeto(nObj, 0);
    vector<int> eventosPorPixel(NPIX, 0); 
    uniform_real_distribution<> rand01(0.0, 1.0);
    for(int n = 0; n < nMuestras; n++){
        shuffle(evsAuger.begin(), evsAuger.end(), gen);
        vector<RCDet2> &muestra = muestras[n];
        pair<float,int> key;
        int idx_Xmax;
        float fVert;
        for (int i = 0; i < nIso; ++i){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.Z = calcularZ(rc.E, abundanciasISO, gen);
            if(X != 0 and evsAuger[i].Xmax == 0.0){
                rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
                fVert = 1.0*nVertSinXmax/nAugerSinXmax;
            }else{
                key = {rc.E,rc.Z};
                // if(Xmaxs.find(key) == Xmaxs.end()) {
                //     cerr << "Error: No se encontró Xmax para E=" << E << ", Z=" << Z << endl;
                //     exit(1);
                // }
                idx_Xmax = rand01(gen)*nXmaxs;
                rc.Xmax = Xmaxs[key][idx_Xmax];
                fVert = 1.0*nVertConXmax/nAugerConXmax;
            }
            rc.posTierra = cambioDeCoordenadas(angsIsotropicos(gen, fVert),"eq","gal");
            eventosPorPixel[ang2pix(rc.posTierra, true)]++;
            rc.fuente = "iso";
            muestra[i] = rc;
        }
        for (int i = nIso; i < nAuger; ++i){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.Z = calcularZ(rc.E, abundanciasCatalogo, gen);
            if(X != 0 and evsAuger[i].Xmax == 0.0) rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
            else{
                key = {rc.E,rc.Z};
                // if(Xmaxs.find(key) == Xmaxs.end()) {
                //     cerr << "Error: No se encontró Xmax para E=" << E << ", Z=" << Z << endl;
                //     exit(1);
                // }
                idx_Xmax = rand01(gen)*nXmaxs;
                rc.Xmax = Xmaxs[key][idx_Xmax];
            }
            // conteoPorObjeto[idx_obj]++;
            rc.posTierra = cenA_gal;
            interaccionInterGalactica(rc, gen, delta);
            eventosPorPixel[ang2pix(rc.posTierra, true)]++;
            //chequeo que no se salga de rango
            // if(pos.ang2 > M_PI/2) pos.ang2 = M_PI - pos.ang2;
            // if(pos.ang2 < -M_PI/2) pos.ang2 = -M_PI - pos.ang2;
            // if(pos.ang1 > 2*M_PI) pos.ang1 -= 2*M_PI;
            // if(pos.ang1 < 0) pos.ang1 += 2*M_PI;
            rc.fuente = "CenA";
            muestra[i] = rc;
        }
        sort(muestra.begin(), muestra.end(), [](const RCDet2 &a, const RCDet2 &b){
        if (a.Xmax == 0.0 && b.Xmax != 0.0) return true;   // a primero
        if (a.Xmax != 0.0 && b.Xmax == 0.0) return false;  // b primero
        if (a.Xmax == 0.0 && b.Xmax == 0.0) return false;  // no reordenar entre ceros            
        return pseudoRigidez(a.E, Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E, Xmax_a_Xmax19(b.E,b.Xmax)); //ordeno por pseudo-rigidez
        });
        // shuffle(muestra.begin(), muestra.end(), gen);
        if(n == 0){
            ofstream archivoMuestra(carpetaResultados + "muestra_" + escenario + ".dat");
            for(const auto &rc : muestra){
                archivoMuestra << rc.E << " " << rc.Z << " " << rc.Xmax << " " << rc.posTierra.ang1 << " " << rc.posTierra.ang2 << " " << rc.fuente << endl;
            }
            archivoMuestra.close();
        }
    }
    end_m = clock();
    double tiempo_m = double(end_m - start_m) / CLOCKS_PER_SEC;
    cout << "Tiempo de creacion de muestras: " << tiempo_m << " segundos." << endl;
    // return;

    ofstream archivoEventosPorPixel(carpetaResultados + escenario + "_eventosPorPixel.dat");
    for(int i = 0; i < NPIX; i++) archivoEventosPorPixel << eventosPorPixel[i] << endl;
    archivoEventosPorPixel.close();
    // return

    // float flujoTotal = 0.0;
    // for(int i = 0; i < nObj; i++) flujoTotal += objetos.flujo_aten[i];
    // for(int i = 0; i < nObj; i++){
    //     cout << "Objeto " << i << ": " << conteoPorObjeto[i] << "(" << (100.0*conteoPorObjeto[i])/(nMuestras*nCatalogo) << "%)" << "(" << objetos.flujo_aten[i]/flujoTotal*100.0 << "%)" << endl;
    // }
    // return;

    //cuento la cantidad de eventos alrededor de una ventana angular de 27 grados alrededor de Cen A
    vector<int> conteo(nMuestras, 0);
    double anguloVentana = ang_a_rad(27.0);
    for(int n = 0; n < nMuestras; n++){
        vector<RCDet2> &muestra = muestras[n];
        for(int i = 0; i < nAuger; i++){
            double angulo = anguloEntreDosPuntos(muestra[i].posTierra, cenA_gal);
            if(angulo < anguloVentana) conteo[n]++;
        }
    }
    int conteoProm = 0;
    for(int n = 0; n < nMuestras; n++) conteoProm += conteo[n];
    conteoProm /= nMuestras;
    float conteoDesv = 0.0;
    for(int n = 0; n < nMuestras; n++) conteoDesv += (conteo[n]-conteoProm)*(conteo[n]-conteoProm);
    conteoDesv = sqrt(conteoDesv/nMuestras);
    cout << "Conteo promedio alrededor de Cen A en 27 grados: " << conteoProm << " +/- " << conteoDesv << endl;
    // return;

    vector<coordEsf> pixeles(NPIX);
    for(int i = 0; i < NPIX ; i++) pixeles[i] = pix2ang(i), pixeles[i].ang2 = M_PI/2 - pixeles[i].ang2;
    cout << "Número de píxeles: " << NPIX << endl;

    // Paso a device
    coordEsf *pixeles_d;
    CUDA_CALL(cudaMalloc((void**)&pixeles_d, NPIX*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(pixeles_d, pixeles.data(), NPIX*sizeof(coordEsf), cudaMemcpyHostToDevice));
    coordEsf *obj_pos;
    cudaMalloc((void**)&obj_pos, objetos.n*sizeof(coordEsf));
    cudaMemcpy(obj_pos, objetos.pos, objetos.n*sizeof(coordEsf), cudaMemcpyHostToDevice);
    delete[] objetos.pos;

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    // Hasta aca comparten todo

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;

    // Declaraciones previas
    vector<int> conteoEventos(NPIX);
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, NPIX*sizeof(int));

    thrust::device_vector<double> s_por_pix(NPIX*nThetas);
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s+
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    //hipotesis nula
    vector<double> exposicion(NPIX);
    vector<double> exposicion_evDesc(NPIX);
    vector<double> exposicion_evNoDesc(NPIX);
    coordEsf pixPos;
    double dec;
    vector<double> expoVert(NPIX);
    vector<double> expoInc(NPIX);
    for(int pix = 0; pix < NPIX; pix++){
        pixPos = pixeles[pix];
        dec = cambioDeCoordenadas(pixPos,"gal","eq").ang2;
        expoVert[pix] = expoAuger(dec, theta_minV, theta_maxV);
        expoInc[pix] = expoAuger(dec, theta_minI, theta_maxI);
    }
    double expoVertTotal = sumar(expoVert.data(), NPIX);
    double expoIncTotal = sumar(expoInc.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicion[pix] = expoVert[pix]/expoVertTotal*nVertAuger + expoInc[pix]/expoIncTotal*nIncAuger;
    double *expo_evDesc;
    CUDA_CALL(cudaMalloc((void**)&expo_evDesc, NPIX*sizeof(double)));
    double *expo_evNoDesc;
    CUDA_CALL(cudaMalloc((void**)&expo_evNoDesc, NPIX*sizeof(double)));
    vector<double> atenuacion_evDesc(nObj);
    vector<double> atenuacion_evNoDesc(nObj);
    for(int i = 0; i < nObj; i++) atenuacion_evDesc[i] = objetos.flujo_aten[i]; // se fija
    double *flujo_evDesc;
    double *flujo_evNoDesc;
    CUDA_CALL(cudaMalloc((void**)&flujo_evDesc, nObj*sizeof(double)));
    CUDA_CALL(cudaMalloc((void**)&flujo_evNoDesc, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo_evDesc, atenuacion_evDesc.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    double *n_H0 = new double[NPIX];
    double normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));
    for(int i = 0; i < NPIX; i++) n_H0[i] = exposicion[i];
    normaH0 = sumar(n_H0, NPIX);
    for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
    CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    float fDesc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = nAuger; // no descarto

        for(int pix = 0; pix < NPIX; pix++){
            exposicion_evDesc[pix] = exposicion[pix]*fDesc;
            exposicion_evNoDesc[pix] = exposicion[pix]*(1.0-fDesc);
        }
        CUDA_CALL(cudaMemcpy(expo_evDesc, exposicion_evDesc.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(expo_evNoDesc, exposicion_evNoDesc.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacion_evNoDesc[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujo_evNoDesc, atenuacion_evNoDesc.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);

        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos2<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_evNoDesc,expo_evDesc, nObj, obj_pos, flujo_evNoDesc, flujo_evDesc, s_por_pix_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / NPIX;});
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = NPIX*(idxThetaAGuardar-1); i < NPIX*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        ofstream resultadosMuestras(carpetaResultados + nombreResultado + "_" + escenario + "_CenA.dat"); // ios::app
        cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
        for(int n = 0; n < nMuestras; n++){
            // gen.seed(seedInicial | n); // otra forma de asegurarse la misma muestra
            if(n%(nMuestras/5) == 0){
                barraProgreso(n, nMuestras);
                cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
            }
            vector<RCDet2> &muestra = muestras[n];
            // resultTS resultado = calcularTS(muestra, NPIX, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
            npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
            fill(conteoEventos.begin(), conteoEventos.end(), 0);
            pixelesDatos.clear();
            for(int i = 0; i < nEv; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos[pix]++;
                if(conteoEventos[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            cudaMemcpy(conteoEventos_d, conteoEventos.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice);
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            thrust::fill(TSs.begin(), TSs.end(), 0.0);
            calcularTSs(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
            auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
            int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
            double tsmax = *max_iter; // Valor del máximo en el bloque
            double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
            double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
            resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
            // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
            thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());
        }
        resultadosMuestras.close();
        ofstream archivoTSpromedio(carpetaResultados + nombreResultado + "_" + escenario + "_CenA_promedio.dat");
        thrust::host_vector<double> TSs_promedio_h = TSs_promedio;
        archivoTSpromedio << "theta alpha TS" << endl;
        for(int i = 0; i < nThetas; i++){
            double theta = limtheta1 + i*steptheta;
            for(int j = 0; j < nAlphas; j++){
                double alpha = limalpha1 + j*stepalpha;
                archivoTSpromedio << theta << " " << alpha << " " << TSs_promedio_h[j*nThetas + i]/nMuestras << endl;
            }
        }
        archivoTSpromedio.close();
    }
}

void manteniendoEstadistica2Pob(string modelo, int idxEscenario_, int X_){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = idxEscenario_; // 0: CF2023 | 1: sc1 | 2: sc2

    string escenario = escenarios[idxEscenario];

    string parametros = "HECF2023"; // para la atenuacion

    float delta = deltas[idxEscenario]; // magnitud de la deflexion | CF2023: 4.5, sc1: 7.0, sc2: 12.0

    //Cargo las abundancias para la parte ISO
    Abundancias abundanciasISO;
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasISO);
    
    //Cargo la parte del catalogo
    Abundancias abundanciasCatalogo;
    // cargarAbundancias("Escenarios/Abundancias/" + modelo + "/" + escenario + ".dat", abundanciasCatalogo);
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasCatalogo);
    // cargarAbundancias("Escenarios/Abundancias/CenA/" + escenario + ".dat", abundanciasCatalogo);

    // Precargo posiciones del modelo
    string archivoModelo = "Catalogos/" + modelo + ".dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    // discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int X = X_; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    int X_res = X;
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal";
    if(X == 1) subCarpeta = "Univ";
    if(X == 2) subCarpeta = "AixNet";
    if(X == 3) subCarpeta = "FD";

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/descarteRandom/" + subCarpeta + "/";
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);

    int nAuger = evsAuger.size();
    float alpha = 0.055; //fije esta fraccion para que el numero de eventos en 27 grados alredor de CenA sea la misma que en los datos
    int nCatalogo = (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;
    coordEsf cenA_gal = cambioDeCoordenadas({ang_a_rad(201.37), ang_a_rad(-43.02)}, "eq", "gal");

    // genero las muestras
    int nMuestras = 1000;
    cout << "Generando " << nMuestras << " muestras..." << endl;

    //Pregenero Xmaxs
    clock_t start_x, end_x;
    start_x = clock();
    inicializarGenerador(seed);
    int MODEL = 0; // {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"}
    vector<pair<int,int>> elem_posibles = {{1, 1}, {2, 4}, {7, 14}, {14, 28}, {26, 56}}; // (Z, A)
    set<float> energiasUnicas;
    int nAugerConXmax = 0, nVertConXmax = 0, nIncConXmax = 0;
    int nAugerSinXmax = 0, nVertSinXmax = 0, nIncSinXmax = 0;
    for(const auto& ev : evsAuger){
        if(X != 0 && ev.Xmax == 0.0){
            nAugerSinXmax++;
            if(ev.th <= ang_a_rad(60.0)) nVertSinXmax++;
            else nIncSinXmax++;
            continue; //si no estoy generando Solo Gumbel y no tiene info de Xmax no la uso
        }
        energiasUnicas.insert(ev.E);
        nAugerConXmax++;
        if(ev.th <= ang_a_rad(60.0)) nVertConXmax++;
        else nIncConXmax++;
    }
    cout << "Eventos con Xmax: " << nAugerConXmax << " (Vert: " << nVertConXmax << ", Inc: " << nIncConXmax << ")" << endl;
    cout << "Eventos sin Xmax: " << nAugerSinXmax << " (Vert: " << nVertSinXmax << ", Inc: " << nIncSinXmax << ")" << endl;

    int nVertAuger = nVertConXmax + nVertSinXmax, nIncAuger = nIncConXmax + nIncSinXmax;

    int nXmaxs = min(nAuger*nMuestras, 1000); //limito la cantidad de Xmaxs pregenerados para no usar tanta memoria
    map<pair<float,int>, double*> Xmaxs; // clave: (E,Z), valor: Xmax19
    for(auto E : energiasUnicas){
        for(auto elem : elem_posibles){
            int Z = elem.first;
            int A = elem.second;
            double *Xmaxs_aux = new double[nXmaxs];
            GenXmax(nXmaxs, E*1e18, A, MODEL, X_res, Xmaxs_aux);
            Xmaxs[{E,Z}] = Xmaxs_aux;
        }
    }
    end_x = clock();
    double tiempo_x = double(end_x - start_x) / CLOCKS_PER_SEC;
    cout << "Xmaxs pregenerados en " << tiempo_x << " segundos." << endl;

    random_device rd;
    mt19937 gen(seed ? seed : rd());

    clock_t start_m, end_m;
    start_m = clock();
    vector<vector<RCDet2>> muestras(nMuestras, vector<RCDet2>(nAuger));
    // vector<int> conteoPorObjeto(nObj, 0);
    vector<int> eventosPorPixel(NPIX, 0); 
    uniform_real_distribution<> rand01(0.0, 1.0);
    for(int n = 0; n < nMuestras; n++){
        shuffle(evsAuger.begin(), evsAuger.end(), gen);
        vector<RCDet2> &muestra = muestras[n];
        pair<float,int> key;
        int idx_Xmax;
        float fVert;
        for (int i = 0; i < nIso; ++i){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.Z = calcularZ(rc.E, abundanciasISO, gen);
            if(X != 0 and evsAuger[i].Xmax == 0.0){
                rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
                fVert = 1.0*nVertSinXmax/nAugerSinXmax;
            }else{
                key = {rc.E,rc.Z};
                // if(Xmaxs.find(key) == Xmaxs.end()) {
                //     cerr << "Error: No se encontró Xmax para E=" << E << ", Z=" << Z << endl;
                //     exit(1);
                // }
                idx_Xmax = rand01(gen)*nXmaxs;
                rc.Xmax = Xmaxs[key][idx_Xmax];
                fVert = 1.0*nVertConXmax/nAugerConXmax;
            }
            rc.posTierra = cambioDeCoordenadas(angsIsotropicos(gen, fVert),"eq","gal");
            eventosPorPixel[ang2pix(rc.posTierra, true)]++;
            rc.fuente = "iso";
            muestra[i] = rc;
        }
        for (int i = nIso; i < nAuger; ++i){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.Z = calcularZ(rc.E, abundanciasCatalogo, gen);
            if(X != 0 and evsAuger[i].Xmax == 0.0) rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
            else{
                key = {rc.E,rc.Z};
                // if(Xmaxs.find(key) == Xmaxs.end()) {
                //     cerr << "Error: No se encontró Xmax para E=" << E << ", Z=" << Z << endl;
                //     exit(1);
                // }
                idx_Xmax = rand01(gen)*nXmaxs;
                rc.Xmax = Xmaxs[key][idx_Xmax];
            }
            // conteoPorObjeto[idx_obj]++;
            rc.posTierra = cenA_gal;
            interaccionInterGalactica(rc, gen, delta);
            eventosPorPixel[ang2pix(rc.posTierra, true)]++;
            //chequeo que no se salga de rango
            // if(pos.ang2 > M_PI/2) pos.ang2 = M_PI - pos.ang2;
            // if(pos.ang2 < -M_PI/2) pos.ang2 = -M_PI - pos.ang2;
            // if(pos.ang1 > 2*M_PI) pos.ang1 -= 2*M_PI;
            // if(pos.ang1 < 0) pos.ang1 += 2*M_PI;
            rc.fuente = "CenA";
            muestra[i] = rc;
        }
        // sort(muestra.begin(), muestra.end(), [](const RCDet2 &a, const RCDet2 &b){
        // if (a.Xmax == 0.0 && b.Xmax != 0.0) return true;   // a primero
        // if (a.Xmax != 0.0 && b.Xmax == 0.0) return false;  // b primero
        // if (a.Xmax == 0.0 && b.Xmax == 0.0) return false;  // no reordenar entre ceros            
        // return pseudoRigidez(a.E, Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E, Xmax_a_Xmax19(b.E,b.Xmax)); //ordeno por pseudo-rigidez
        // });
        shuffle(muestra.begin(), muestra.end(), gen);
        if(n == 0){
            ofstream archivoMuestra(carpetaResultados + "muestra_" + escenario + ".dat");
            for(const auto &rc : muestra){
                archivoMuestra << rc.E << " " << rc.Z << " " << rc.Xmax << " " << rc.posTierra.ang1 << " " << rc.posTierra.ang2 << " " << rc.fuente << endl;
            }
            archivoMuestra.close();
        }
    }
    end_m = clock();
    double tiempo_m = double(end_m - start_m) / CLOCKS_PER_SEC;
    cout << "Tiempo de creacion de muestras: " << tiempo_m << " segundos." << endl;
    // return;

    ofstream archivoEventosPorPixel(carpetaResultados + escenario + "_eventosPorPixel.dat");
    for(int i = 0; i < NPIX; i++) archivoEventosPorPixel << eventosPorPixel[i] << endl;
    archivoEventosPorPixel.close();
    // return

    // float flujoTotal = 0.0;
    // for(int i = 0; i < nObj; i++) flujoTotal += objetos.flujo_aten[i];
    // for(int i = 0; i < nObj; i++){
    //     cout << "Objeto " << i << ": " << conteoPorObjeto[i] << "(" << (100.0*conteoPorObjeto[i])/(nMuestras*nCatalogo) << "%)" << "(" << objetos.flujo_aten[i]/flujoTotal*100.0 << "%)" << endl;
    // }
    // return;

    //cuento la cantidad de eventos alrededor de una ventana angular de 27 grados alrededor de Cen A
    vector<int> conteo(nMuestras, 0);
    double anguloVentana = ang_a_rad(27.0);
    for(int n = 0; n < nMuestras; n++){
        vector<RCDet2> &muestra = muestras[n];
        for(int i = 0; i < nAuger; i++){
            double angulo = anguloEntreDosPuntos(muestra[i].posTierra, cenA_gal);
            if(angulo < anguloVentana) conteo[n]++;
        }
    }
    int conteoProm = 0;
    for(int n = 0; n < nMuestras; n++) conteoProm += conteo[n];
    conteoProm /= nMuestras;
    float conteoDesv = 0.0;
    for(int n = 0; n < nMuestras; n++) conteoDesv += (conteo[n]-conteoProm)*(conteo[n]-conteoProm);
    conteoDesv = sqrt(conteoDesv/nMuestras);
    cout << "Conteo promedio alrededor de Cen A en 27 grados: " << conteoProm << " +/- " << conteoDesv << endl;
    // return;

    vector<coordEsf> pixeles(NPIX);
    for(int i = 0; i < NPIX ; i++) pixeles[i] = pix2ang(i), pixeles[i].ang2 = M_PI/2 - pixeles[i].ang2;
    cout << "Número de píxeles: " << NPIX << endl;

    // Paso a device
    coordEsf *pixeles_d;
    CUDA_CALL(cudaMalloc((void**)&pixeles_d, NPIX*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(pixeles_d, pixeles.data(), NPIX*sizeof(coordEsf), cudaMemcpyHostToDevice));
    coordEsf *obj_pos;
    cudaMalloc((void**)&obj_pos, objetos.n*sizeof(coordEsf));
    cudaMemcpy(obj_pos, objetos.pos, objetos.n*sizeof(coordEsf), cudaMemcpyHostToDevice);
    delete[] objetos.pos;

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    // Hasta aca comparten todo

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;

    // Declaraciones previas
    vector<int> conteoEventos_evDesc(NPIX);
    vector<int> conteoEventos_evNoDesc(NPIX);
    int *conteoEventos_evDesc_d;
    int *conteoEventos_evNoDesc_d;
    cudaMalloc((void**)&conteoEventos_evDesc_d, NPIX*sizeof(int));
    cudaMalloc((void**)&conteoEventos_evNoDesc_d, NPIX*sizeof(int));

    thrust::device_vector<double> s_por_theta_y_pix_evDesc(NPIX*nThetas);
    thrust::device_vector<double> s_por_theta_y_pix_evNoDesc(NPIX*nThetas);
    thrust::device_vector<double> normas_evDesc(nThetas); // Vector para almacenar las normas de s+
    thrust::device_vector<double> normas_evNoDesc(nThetas); // Vector para almacenar las normas de s-
    double *s_por_theta_y_pix_evDesc_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_evDesc.data());
    double *s_por_theta_y_pix_evNoDesc_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_evNoDesc.data());
    double *normas_evDesc_ptr = thrust::raw_pointer_cast(normas_evDesc.data());
    double *normas_evNoDesc_ptr = thrust::raw_pointer_cast(normas_evNoDesc.data());

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    //hipotesis nula
    vector<double> exposicion(NPIX);
    vector<double> exposicion_evDesc(NPIX);
    vector<double> exposicion_evNoDesc(NPIX);
    coordEsf pixPos;
    double dec;
    vector<double> expoVert(NPIX);
    vector<double> expoInc(NPIX);
    for(int pix = 0; pix < NPIX; pix++){
        pixPos = pixeles[pix];
        dec = cambioDeCoordenadas(pixPos,"gal","eq").ang2;
        expoVert[pix] = expoAuger(dec, theta_minV, theta_maxV);
        expoInc[pix] = expoAuger(dec, theta_minI, theta_maxI);
    }
    double expoVertTotal = sumar(expoVert.data(), NPIX);
    double expoIncTotal = sumar(expoInc.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicion[pix] = expoVert[pix]/expoVertTotal*nVertAuger + expoInc[pix]/expoIncTotal*nIncAuger;
    double *expo_evDesc;
    CUDA_CALL(cudaMalloc((void**)&expo_evDesc, NPIX*sizeof(double)));
    double *expo_evNoDesc;
    CUDA_CALL(cudaMalloc((void**)&expo_evNoDesc, NPIX*sizeof(double)));
    vector<double> atenuacion_evDesc(nObj);
    vector<double> atenuacion_evNoDesc(nObj);
    for(int i = 0; i < nObj; i++) atenuacion_evDesc[i] = objetos.flujo_aten[i]; // se fija
    double *flujo_evDesc;
    double *flujo_evNoDesc;
    CUDA_CALL(cudaMalloc((void**)&flujo_evDesc, nObj*sizeof(double)));
    CUDA_CALL(cudaMalloc((void**)&flujo_evNoDesc, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo_evDesc, atenuacion_evDesc.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    double *n_H0 = new double[NPIX];
    double normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));
    for(int i = 0; i < NPIX; i++) n_H0[i] = exposicion[i];
    normaH0 = sumar(n_H0, NPIX);
    for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
    CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    float fDesc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = nAuger*(1.0-fDesc);

        for(int pix = 0; pix < NPIX; pix++){
            exposicion_evDesc[pix] = exposicion[pix]*fDesc;
            exposicion_evNoDesc[pix] = exposicion[pix]*(1.0-fDesc);
        }
        CUDA_CALL(cudaMemcpy(expo_evDesc, exposicion_evDesc.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(expo_evNoDesc, exposicion_evNoDesc.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacion_evNoDesc[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujo_evNoDesc, atenuacion_evNoDesc.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);

        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_theta_y_pix_evDesc.begin(), s_por_theta_y_pix_evDesc.end(), 0.0);
        thrust::fill(s_por_theta_y_pix_evNoDesc.begin(), s_por_theta_y_pix_evNoDesc.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos2Pob<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, 
                                                NPIX, pixeles_d,
                                                nObj, obj_pos, 
                                                expo_evDesc, expo_evNoDesc,
                                                flujo_evDesc, flujo_evNoDesc,
                                                s_por_theta_y_pix_evDesc_ptr, s_por_theta_y_pix_evNoDesc_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / NPIX;});
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_evDesc.begin(), thrust::make_discard_iterator(), normas_evDesc.begin());
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_evNoDesc.begin(), thrust::make_discard_iterator(), normas_evNoDesc.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = NPIX*(idxThetaAGuardar-1); i < NPIX*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        ofstream resultadosMuestras(carpetaResultados + nombreResultado + "_" + escenario + "_CenA.dat"); // ios::app
        cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
        for(int n = 0; n < nMuestras; n++){
            // gen.seed(seedInicial | n); // otra forma de asegurarse la misma muestra
            if(n%(nMuestras/5) == 0){
                barraProgreso(n, nMuestras);
                cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
            }
            vector<RCDet2> &muestra = muestras[n];
            // resultTS resultado = calcularTS(muestra, NPIX, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
            npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
            fill(conteoEventos_evDesc.begin(), conteoEventos_evDesc.end(), 0);
            fill(conteoEventos_evNoDesc.begin(), conteoEventos_evNoDesc.end(), 0);
            pixelesDatos.clear();
            for(int i = 0; i < nEv; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos_evNoDesc[pix]++;
                if(conteoEventos_evNoDesc[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            for(int i = nEv; i < nAuger; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos_evDesc[pix]++;
                if(conteoEventos_evNoDesc[pix] + conteoEventos_evDesc[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            cudaMemcpy(conteoEventos_evDesc_d, conteoEventos_evDesc.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(conteoEventos_evNoDesc_d, conteoEventos_evNoDesc.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice);
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                n_H0_d, n_H0_d,
                                                s_por_theta_y_pix_evDesc_ptr, s_por_theta_y_pix_evNoDesc_ptr,
                                                normas_evDesc_ptr, normas_evNoDesc_ptr, 
                                                conteoEventos_evDesc_d, conteoEventos_evNoDesc_d, 
                                                // 15.0, 0.07,
                                                TSs);
            auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
            int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
            double tsmax = *max_iter; // Valor del máximo en el bloque
            double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
            double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
            resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
            // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
            thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());
        }
        resultadosMuestras.close();
        ofstream archivoTSpromedio(carpetaResultados + nombreResultado + "_" + escenario + "_CenA_promedio.dat");
        thrust::host_vector<double> TSs_promedio_h = TSs_promedio;
        archivoTSpromedio << "theta alpha TS" << endl;
        for(int i = 0; i < nThetas; i++){
            double theta = limtheta1 + i*steptheta;
            for(int j = 0; j < nAlphas; j++){
                double alpha = limalpha1 + j*stepalpha;
                archivoTSpromedio << theta << " " << alpha << " " << TSs_promedio_h[j*nThetas + i]/nMuestras << endl;
            }
        }
        archivoTSpromedio.close();
    }
}