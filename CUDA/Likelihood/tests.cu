void test(string modelo){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = 2;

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

    int X = 1; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/conAtenuacion/" + subCarpeta;
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger);

    int nAuger = evsAuger.size();
    float alpha = 0.055; //fije esta fraccion para que el numero de eventos en 27 grados alredor de CenA sea la misma que en los datos
    int nCatalogo= (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;
    coordEsf cenA_gal = cambioDeCoordenadas({ang_a_rad(201.37), ang_a_rad(-43.02)}, "eq", "gal");

    // genero las muestras
    int nMuestras = 100;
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
            GenXmax(nXmaxs, E*1e18, A, MODEL, 0, Xmaxs_aux);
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
            coordEsf posObj = cenA_gal; // en galacticas
            rc.posTierra = posObj;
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
        return pseudoRigidez(a.E, Xmax_a_Xmax19(a.E,a.Xmax)) < pseudoRigidez(b.E, Xmax_a_Xmax19(b.E,b.Xmax)); //ordeno por pseudo-rigidez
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

    // Declaraciones previas
    vector<int> conteoEventos(NPIX);
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, NPIX*sizeof(int));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    thrust::device_vector<double> s_por_pix(NPIX*nThetas);
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    Mapa exposicion = obtenerMapa(NSIDE);

    vector<double> expoVert(NPIX);
    vector<double> expoInc(NPIX);
    double dec;
    for(int i = 0; i < NPIX; i++){
        coordEsf pixPos = exposicion.pixeles[i];
        dec = cambioDeCoordenadas(pixPos,"gal","eq").ang2;
        expoVert[i] = expoAuger(dec, theta_minV, theta_maxV);
        expoInc[i] = expoAuger(dec, theta_minI, theta_maxI);
    }
    double expoVertTotal = sumar(expoVert.data(), NPIX);
    double expoIncTotal = sumar(expoInc.data(), NPIX);
    for(int i = 0; i < NPIX; i++) exposicion.valores[i] = expoVert[i]/expoVertTotal*nVertAuger + expoInc[i]/expoIncTotal*nIncAuger;

    double *expo;
    CUDA_CALL(cudaMalloc((void**)&expo, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expo, exposicion.valores, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    //hipotesis nula
    double *n_H0 = new double[NPIX];
    double normaH0 = sumar(exposicion.valores, NPIX);
    for(int i = 0; i < NPIX; i++) n_H0[i] = exposicion.valores[i]/normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    vector<double> tsBase(nMuestras, 0.0); //guardo el ts de los eventos que voy a descartar

    double *obj_flujo_aten;
    CUDA_CALL(cudaMalloc((void**)&obj_flujo_aten, nObj*sizeof(double)));
    
    thrust::host_vector<double> normas_h;
    thrust::host_vector<double> s_por_pix_h;

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    //calculo para 0% de descarte
    int nEv = nAuger; //eventos a considerar

    float fDesc = 0.0, fDescSig = percentiles[0]/100.0;
    int nDesc = 0, nDescSig = nAugerSinXmax + nAugerConXmax*fDescSig;

    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    CUDA_CALL(cudaMemcpy(obj_flujo_aten, objetos.flujo_aten, nObj*sizeof(double), cudaMemcpyHostToDevice));

    clock_t start_s, end_s;
    // Sumo las señales de los objetos en cada pixel y theta
    start_s = clock();
    thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo,
                                                    nObj, obj_pos, obj_flujo_aten, s_por_pix_ptr);
    CUDA_CALL(cudaDeviceSynchronize()); 
    // Calculo la normalizacion de la señal
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
    end_s = clock();
    double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
    s_por_pix_h = s_por_pix;
    normas_h = normas;

    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
    string nombreResultado = oss.str() + "pR";

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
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
        for(int i = nDesc; i < nAuger; i++){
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

        calcularTSs(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                            normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo

        int idxTheta = (int)((thetamax - limtheta1)/steptheta);
        for(int i = nDesc; i < nDescSig; i++){
            coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            double s = s_por_pix_h[idxTheta*NPIX + pix];
            double nH0 = n_H0[pix];
            double alphaReal = alphamax;
            double nH1 = (1.0-alphaReal)*nH0 + alphaReal*s/normas_h[idxTheta];
            if(nH0 != 0.0) tsBase[n] += 2.0*log(nH1/nH0);
        }

        resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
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

    // cuando descarto, cambia tanto la expo como la hipotesis nula
    // for(int i = 0; i < NPIX; i++) exposicion.valores[i] = expoVert[i]/expoVertTotal*nVertConXmax + expoInc[i]/expoIncTotal*nIncConXmax;
    // normaH0 = sumar(exposicion.valores, NPIX);
    // for(int i = 0; i < NPIX; i++) n_H0[i] = exposicion.valores[i]/normaH0;
    // CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));
    // CUDA_CALL(cudaMemcpy(expo, exposicion.valores, NPIX*sizeof(double), cudaMemcpyHostToDevice));
    // ofstream archivoNH0(carpetaResultados + "nH0_" + escenario + "_CenA.dat");
    // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
    // archivoNH0.close();

    for(int p = 0; p < percentiles.size(); p++){
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = nAugerConXmax*(1.0-fDesc); //eventos a considerar
        int nDesc = nAugerSinXmax + nAugerConXmax*fDesc; //numero de eventos que se se van a descartar

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        cudaMemcpy(obj_flujo_aten, objetos.flujo_aten, nObj*sizeof(double), cudaMemcpyHostToDevice);

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo,
                                                    nObj, obj_pos, obj_flujo_aten, s_por_pix_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / NPIX;});
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s)/CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
        s_por_pix_h = s_por_pix;
        normas_h = normas;
        // ofstream archivoSenal(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = NPIX*(idxThetaAGuardar-1); i < NPIX*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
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
            for(int i = nDesc ; i < nAuger; i++){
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

            // thrust::fill(TSs.begin(), TSs.end(), 0.0);
            calcularTSs(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
            auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
            int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
            double tsmax = *max_iter; // Valor del máximo en el bloque
            double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
            double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo

            tsmax += tsBase[n];

            if(p < percentiles.size()-1){
                fDescSig = percentiles[p+1]/100.0;
                nDescSig = nAugerSinXmax + nAugerConXmax*fDescSig; //numero de eventos que se se van a descartar en la siguiente fracción
                int idxTheta = (int)((thetamax - limtheta1)/steptheta);
                for(int i = nDesc; i < nDescSig; i++){
                    coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                    int pix = ang2pix(pos, true);
                    double s = s_por_pix_h[idxTheta*NPIX + pix];
                    double nH0 = n_H0[pix];
                    double alphaReal = alphamax;
                    double nH1 = (1.0-alphaReal)*nH0 + alphaReal*s/normas_h[idxTheta];
                    if(nH0 != 0.0) tsBase[n] += 2.0*log(nH1/nH0);
                }
            }
            resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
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
    cudaFree(pixelesDatos_d);
}

// para generacion de escenarios
void test(string modelo){
    clock_t start;
    start = clock();

    string escenario = "sc2";

    string parametros = "sc2"; // para la atenuacion

    float delta = 12.0; // magnitud de la deflexion | CF2023: 4.5, sc1: 7.0, sc2: 12.0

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

    discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int X = 2; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/test/" + subCarpeta;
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

    // genero las muestras
    int nMuestras = 1000;
    cout << "Generando " << nMuestras << " muestras..." << endl;

    //Pregenero Xmaxs
    clock_t start_x, end_x;
    start_x = clock();
    inicializarGenerador();
    int MODEL = 0; // {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"}
    vector<pair<int,int>> elem_posibles = {{1, 1}, {2, 4}, {7, 14}, {14, 28}, {26, 56}}; // (Z, A)
    set<float> energiasUnicas;
    int nAugerConXmax = 0, nVertConXmax = 0, nHorConXmax = 0;
    int nAugerSinXmax = 0, nVertSinXmax = 0, nHorSinXmax = 0;
    for(const auto& ev : evsAuger){
        if(X != 0 && ev.Xmax == 0.0){
            nAugerSinXmax++;
            if(ev.th <= ang_a_rad(60.0)) nVertSinXmax++;
            else nHorSinXmax++;
            continue; //si no estoy generando Solo Gumbel y no tiene info de Xmax no la uso
        }
        energiasUnicas.insert(ev.E);
        nAugerConXmax++;
        if(ev.th <= ang_a_rad(60.0)) nVertConXmax++;
        else nHorConXmax++;
    }
    cout << "Eventos con Xmax: " << nAugerConXmax << " (Vert: " << nVertConXmax << ", Hor: " << nHorConXmax << ")" << endl;
    cout << "Eventos sin Xmax: " << nAugerSinXmax << " (Vert: " << nVertSinXmax << ", Hor: " << nHorSinXmax << ")" << endl;

    int nXmaxs = min(nAuger*nMuestras, 1000); //limito la cantidad de Xmaxs pregenerados para no usar tanta memoria
    map<pair<float,int>, double*> Xmaxs; // clave: (E,Z), valor: Xmax19
    for(auto E : energiasUnicas){
        for(auto elem : elem_posibles){
            int Z = elem.first;
            int A = elem.second;
            double *Xmaxs_aux = new double[nXmaxs];
            GenXmax(nXmaxs, E*1e18, A, MODEL, X, Xmaxs_aux);
            Xmaxs[{E,Z}] = Xmaxs_aux;
        }
    }
    end_x = clock();
    double tiempo_x = double(end_x - start_x) / CLOCKS_PER_SEC;
    cout << "Xmaxs pregenerados en " << tiempo_x << " segundos." << endl;

    random_device rd;
    mt19937 gen(rd());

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
            int idx_obj = objs_dist(gen);
            // conteoPorObjeto[idx_obj]++;
            coordEsf posObj = objetos.pos[2]; // en galacticas
            rc.posTierra = posObj;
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
    coordEsf cenA_gal = objetos.pos[2];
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

    // Declaraciones previas
    vector<int> conteoEventos(NPIX);
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, NPIX*sizeof(int));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    vector<float> percentiles = {0.0, 30.0, 60.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat",
        // "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };
    // vector<float> percentiles = {0.0};
    // vector<string> archivosPorRigidez = {
    //     "Catalogos Atenuados/" + modelo + "/38.0EeV/HECF2023.dat"
    // };

    thrust::device_vector<double> s_por_pix(NPIX*nThetas);
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    //precalculo la exposicion y la atenuacion para los eventos sin info
    double fracSinXmax = 1.0*nAugerSinXmax/nAuger;
    double thetaSinXmax = ang_a_rad(15.0); //angulo medio para los eventos sin Xmax
    double alphaSinXmax = 0.08;
    vector<double> exposicionSinXmax(NPIX);
    coordEsf pixPos;
    double dec;
    vector<double> expoVert(NPIX);
    vector<double> expoHor(NPIX);
    for(int pix = 0; pix < NPIX; pix++){
        pixPos = pixeles[pix];
        dec = cambioDeCoordenadas(pixPos,"gal","eq").ang2;
        expoVert[pix] = expoAuger(dec, theta_minV, theta_maxV);
        expoHor[pix] = expoAuger(dec, theta_minI, theta_maxI);
    }
    double expoVertTotal = sumar(expoVert.data(), NPIX);
    double expoHorTotal = sumar(expoHor.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoHor[pix]/expoHorTotal*nHorSinXmax;
    double *expoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&expoSinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    exposicionSinXmax.clear();

    vector<double> atenuacionSinXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacionSinXmax[i] = objetos.flujo_aten[i];
    double *flujoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoSinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoSinXmax, atenuacionSinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    atenuacionSinXmax.clear();

    double *s_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&s_sinXmax, NPIX*sizeof(double)));
    calcularSenalObjetos(thetaSinXmax, pixeles_d, expoSinXmax, nObj, obj_pos, flujoSinXmax, s_sinXmax);
    double normaSinXmax = thrust::reduce(thrust::device_pointer_cast(s_sinXmax), thrust::device_pointer_cast(s_sinXmax + NPIX), 0.0, thrust::plus<double>());

    vector<double> exposicionConXmax(NPIX);
    double *expoConXmax;
    CUDA_CALL(cudaMalloc((void**)&expoConXmax, NPIX*sizeof(double)));
    vector<double> atenuacionConXmax(nObj);
    double *flujoConXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoConXmax, nObj*sizeof(double)));

    //hipotesis nula
    double *n_H0 = new double[NPIX];
    double normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));

    float fDesc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = (nAuger-nAugerConXmax) + nAugerConXmax*(1.0-fDesc); //descarto solo los eventos con info de Xmax

        // exposicion y atenuacion para las cosas con info
        for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] = (1.0-fDesc)*(expoVert[pix]/expoVertTotal*nVertConXmax + expoHor[pix]/expoHorTotal*nHorConXmax);
        cudaMemcpy(expoConXmax, exposicionConXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);

        for(int i = 0; i < NPIX; i++) n_H0[i] = exposicionSinXmax[i] + exposicionConXmax[i];
        normaH0 = sumar(n_H0, NPIX);
        for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
        cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice);
        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expoConXmax,
                                                    nObj, obj_pos, flujoConXmax, s_por_pix_ptr);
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
        ofstream resultadosMuestras(carpetaResultados + to_string(percentiles[p]) + "pR_" + escenario + "_CenA.dat"); // ios::app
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
            calcularTSs2(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, 
                                                fracSinXmax, s_sinXmax, normaSinXmax,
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
        ofstream archivoTSpromedio(carpetaResultados + to_string(percentiles[p]) + "pR_" + escenario + "_CenA_promedio.dat");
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

    cudaFree(pixelesDatos_d);
}

// para generacion de escenarios
void porPseudoRigidez(string modelo){
    clock_t start;
    start = clock();

    string escenario = "sc2";

    string parametros = "sc2"; // para la atenuacion

    float delta = 12.0; // magnitud de la deflexion | CF2023: 4.5, sc1: 7.0, sc2: 12.0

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

    discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int X = 2; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/test/" + subCarpeta;
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger);

    int nAuger = evsAuger.size();
    float alpha = 0.055; //fije esta fraccion para que el numero de eventos en 27 grados alredor de CenA sea la misma que en los datos
    int nCatalogo= (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;

    // genero las muestras
    int nMuestras = 1000;
    cout << "Generando " << nMuestras << " muestras..." << endl;

    //Pregenero Xmaxs
    clock_t start_x, end_x;
    start_x = clock();
    inicializarGenerador();
    int MODEL = 0; // {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"}
    vector<pair<int,int>> elem_posibles = {{1, 1}, {2, 4}, {7, 14}, {14, 28}, {26, 56}}; // (Z, A)
    set<float> energiasUnicas;
    int nAugerConXmax = 0, nVertConXmax = 0, nHorConXmax = 0;
    int nAugerSinXmax = 0, nVertSinXmax = 0, nHorSinXmax = 0;
    for(const auto& ev : evsAuger){
        if(X != 0 && ev.Xmax == 0.0){
            nAugerSinXmax++;
            if(ev.th <= ang_a_rad(60.0)) nVertSinXmax++;
            else nHorSinXmax++;
            continue; //si no estoy generando Solo Gumbel y no tiene info de Xmax no la uso
        }
        energiasUnicas.insert(ev.E);
        nAugerConXmax++;
        if(ev.th <= ang_a_rad(60.0)) nVertConXmax++;
        else nHorConXmax++;
    }
    cout << "Eventos con Xmax: " << nAugerConXmax << " (Vert: " << nVertConXmax << ", Hor: " << nHorConXmax << ")" << endl;
    cout << "Eventos sin Xmax: " << nAugerSinXmax << " (Vert: " << nVertSinXmax << ", Hor: " << nHorSinXmax << ")" << endl;

    int nXmaxs = min(nAuger*nMuestras, 1000); //limito la cantidad de Xmaxs pregenerados para no usar tanta memoria
    map<pair<float,int>, double*> Xmaxs; // clave: (E,Z), valor: Xmax19
    for(auto E : energiasUnicas){
        for(auto elem : elem_posibles){
            int Z = elem.first;
            int A = elem.second;
            double *Xmaxs_aux = new double[nXmaxs];
            GenXmax(nXmaxs, E*1e18, A, MODEL, 1, Xmaxs_aux);
            Xmaxs[{E,Z}] = Xmaxs_aux;
        }
    }
    end_x = clock();
    double tiempo_x = double(end_x - start_x) / CLOCKS_PER_SEC;
    cout << "Xmaxs pregenerados en " << tiempo_x << " segundos." << endl;

    random_device rd;
    mt19937 gen(rd());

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
            int idx_obj = objs_dist(gen);
            // conteoPorObjeto[idx_obj]++;
            coordEsf posObj = objetos.pos[2]; // en galacticas
            rc.posTierra = posObj;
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
    coordEsf cenA_gal = objetos.pos[2];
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

    // Declaraciones previas
    vector<int> conteoEventos(NPIX);
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, NPIX*sizeof(int));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    vector<float> percentiles = {0.0, 30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };
    // vector<float> percentiles = {0.0};
    // vector<string> archivosPorRigidez = {
    //     "Catalogos Atenuados/" + modelo + "/38.0EeV/HECF2023.dat"
    // };

    thrust::device_vector<double> s_por_pix(NPIX*nThetas);
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    //precalculo la exposicion y la atenuacion para los eventos sin info
    double theta2 = ang_a_rad(15.0); //angulo medio para los eventos sin Xmax
    double alpha2 = 0.08;
    vector<double> exposicionSinXmax(NPIX);
    coordEsf pixPos;
    double dec;
    vector<double> expoVert(NPIX);
    vector<double> expoHor(NPIX);
    for(int pix = 0; pix < NPIX; pix++){
        pixPos = pixeles[pix];
        dec = cambioDeCoordenadas(pixPos,"gal","eq").ang2;
        expoVert[pix] = expoAuger(dec, theta_minV, theta_maxV);
        expoHor[pix] = expoAuger(dec, theta_minI, theta_maxI);
    }
    double expoVertTotal = sumar(expoVert.data(), NPIX);
    double expoHorTotal = sumar(expoHor.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoHor[pix]/expoHorTotal*nHorSinXmax;
    double *expoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&expoSinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));

    vector<double> atenuacionSinXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacionSinXmax[i] = objetos.flujo_aten[i];
    double *flujoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoSinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoSinXmax, atenuacionSinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    atenuacionSinXmax.clear();

    vector<double> exposicionConXmax(NPIX);
    double *expoConXmax;
    CUDA_CALL(cudaMalloc((void**)&expoConXmax, NPIX*sizeof(double)));
    vector<double> atenuacionConXmax(nObj);
    double *flujoConXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoConXmax, nObj*sizeof(double)));

    //hipotesis nula
    double *n_H0 = new double[NPIX];
    double normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));

    float fDesc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = (nAuger-nAugerConXmax) + nAugerConXmax*(1.0-fDesc); //descarto solo los eventos con info de Xmax

        // exposicion y atenuacion para las cosas con info
        for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] = (1.0-fDesc)*(expoVert[pix]/expoVertTotal*nVertConXmax + expoHor[pix]/expoHorTotal*nHorConXmax);
        cudaMemcpy(expoConXmax, exposicionConXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);

        for(int i = 0; i < NPIX; i++) n_H0[i] = exposicionSinXmax[i] + exposicionConXmax[i];
        normaH0 = sumar(n_H0, NPIX);
        for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
        cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice);
        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos2<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, 
        expoConXmax, expoSinXmax,
                                                    nObj, obj_pos, flujoConXmax, flujoSinXmax, s_por_pix_ptr);
        // precalcularSenalObjetos3<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expoConXmax, expoSinXmax, theta2,
        //                                                     nObj, obj_pos, flujoConXmax, flujoSinXmax, s_por_pix_ptr);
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
        ofstream resultadosMuestras(carpetaResultados + to_string(percentiles[p]) + "pR_" + escenario + "_CenA.dat"); // ios::app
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
        ofstream archivoTSpromedio(carpetaResultados + to_string(percentiles[p]) + "pR_" + escenario + "_CenA_promedio.dat");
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

    cudaFree(pixelesDatos_d);
}

const vector<string> escenarios = {"CF2023", "sc1", "sc2"};
const vector<double> deltas = {4.5, 7.0, 12.0};
void test(string modelo){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = 2;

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

    int X = 0; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/test/" + subCarpeta;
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
            GenXmax(nXmaxs, E*1e18, A, MODEL, X, Xmaxs_aux);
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

    // Declaraciones previas
    vector<int> conteoEventos(NPIX);
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, NPIX*sizeof(int));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    thrust::device_vector<double> s_por_pix(NPIX*nThetas);
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    //precalculo la exposicion y la atenuacion para los eventos sin info
    double fracSinXmax = 1.0*nAugerSinXmax/nAuger;
    // double thetaSinXmax = ang_a_rad(15.0); //angulo medio para los eventos sin Xmax
    // double alphaSinXmax = 0.08;
    vector<double> exposicionSinXmax(NPIX);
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
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double *expoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&expoSinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    exposicionSinXmax.clear();

    vector<double> atenuacionSinXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacionSinXmax[i] = objetos.flujo_aten[i];
    double *flujoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoSinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoSinXmax, atenuacionSinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    atenuacionSinXmax.clear();

    thrust::device_vector<double> s_sinXmax(NPIX);
    double *s_sinXmax_ptr = thrust::raw_pointer_cast(s_sinXmax.data());

    vector<double> exposicionConXmax(NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] = expoVert[pix]/expoVertTotal*nVertConXmax + expoInc[pix]/expoIncTotal*nIncConXmax;
    double *expoConXmax;
    CUDA_CALL(cudaMalloc((void**)&expoConXmax, NPIX*sizeof(double)));
    cudaMemcpy(expoConXmax, exposicionConXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);
    exposicionConXmax.clear();
    vector<double> atenuacionConXmax(nObj);
    double *flujoConXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoConXmax, nObj*sizeof(double)));

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    //hipotesis nula
    vector<double> exposicion(NPIX);
    for(int i = 0; i < NPIX; i++) exposicion[i] = exposicionSinXmax[i] + exposicionConXmax[i];
    double *expo;
    CUDA_CALL(cudaMalloc((void**)&expo, NPIX*sizeof(double)));
    cudaMemcpy(expo, exposicion.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);
    double *n_H0 = new double[NPIX];
    double normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));
    for(int i = 0; i < NPIX; i++) n_H0[i] = exposicion[i];
    normaH0 = sumar(n_H0, NPIX);
    for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
    CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    vector<double> thetas0(nMuestras), alphas0(nMuestras);
    //calculo para 0% de descarte
    int nEv = nAuger; //eventos a considerar

    float fDesc = 0.0, fDescSig = percentiles[0]/100.0;
    int nDesc = 0, nDescSig = nAugerSinXmax + nAugerConXmax*fDescSig;

    clock_t start_s, end_s;
    // Sumo las señales de los objetos en cada pixel y theta
    start_s = clock();
    thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo,
                                                    nObj, obj_pos, flujoSinXmax, s_por_pix_ptr);
    CUDA_CALL(cudaDeviceSynchronize()); 
    // Calculo la normalizacion de la señal
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
    end_s = clock();
    double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;

    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
    string nombreResultado = oss.str() + "pR";

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
    ofstream resultadosMuestras(carpetaResultados + nombreResultado + "_" + escenario + "_CenA.dat"); // ios::app
    cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
    for(int n = 0; n < nMuestras; n++){
        if(n%(nMuestras/5) == 0){
            barraProgreso(n, nMuestras);
            cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
        }
        vector<RCDet2> &muestra = muestras[n];
        // resultTS resultado = calcularTS(muestra, NPIX, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
        npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        fill(conteoEventos.begin(), conteoEventos.end(), 0);
        pixelesDatos.clear();
        for(int i = nDesc; i < nAuger; i++){
            coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            conteoEventos[pix]++;
            if(conteoEventos[pix] == 1){
                npixDatos++;
                pixelesDatos.push_back(pix);
            }
        }
        CUDA_CALL(cudaMemcpy(conteoEventos_d, conteoEventos.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

        calcularTSs(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                            normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo

        thetas0[n] = ang_a_rad(thetamax);
        alphas0[n] = alphamax;

        resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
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

    double thetaSinXmax, alphaSinXmax;
    double fracConXmax;
    for(int p = 0; p < percentiles.size(); p++){
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nDesc = nAugerConXmax*fDesc;
        int nEv = nAuger - nDesc;
        fracSinXmax = 1.0*nAugerSinXmax/nEv;
        fracConXmax = 1.0*(nAugerConXmax - nDesc)/nEv;

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);
        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expoConXmax,
                                                    nObj, obj_pos, flujoConXmax, s_por_pix_ptr);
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

        // for(int i = 0; i < NPIX; i++) n_H0[i] = exposicionSinXmax[i]/sumar(exposicionSinXmax.data(), NPIX)*fracSinXmax + exposicionConXmax[i]/sumar(exposicionConXmax.data(), NPIX)*fracConXmax;
        // normaH0 = sumar(n_H0, NPIX);
        // for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
        // CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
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
            for(int i = 0; i < nAuger-nDesc; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos[pix]++;
                if(conteoEventos[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            CUDA_CALL(cudaMemcpy(conteoEventos_d, conteoEventos.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            thetaSinXmax = thetas0[n];
            alphaSinXmax = alphas0[n];

            thrust::fill(s_sinXmax.begin(), s_sinXmax.end(), 0.0);
            calcularSenalObjetos<<<(NPIX + NUMTHREADS - 1)/NUMTHREADS, NUMTHREADS>>>(thetaSinXmax, pixeles_d, expoSinXmax, nObj, obj_pos, flujoSinXmax, s_sinXmax_ptr);
            CUDA_CALL(cudaDeviceSynchronize());
            double normaSinXmax = thrust::reduce(s_sinXmax.begin(), s_sinXmax.end(), 0.0);

            calcularTSs2(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, 
                                                fracConXmax, fracSinXmax, s_sinXmax_ptr, normaSinXmax, alphaSinXmax,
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

    cudaFree(pixelesDatos_d);
}

void test2Pob(string modelo){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = 2;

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

    int X = 1; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/test2Pob/" + subCarpeta;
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
    int nMuestras = 100;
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
            GenXmax(nXmaxs, E*1e18, A, MODEL, X, Xmaxs_aux);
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


    // --------------------------------------------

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

    //precalculo la exposicion y la atenuacion para los eventos sin info
    double fracSinXmax = 1.0*nAugerSinXmax/nAuger;
    // double thetaSinXmax = ang_a_rad(15.0); //angulo medio para los eventos sin Xmax
    // double alphaSinXmax = 0.08;
    vector<double> exposicionSinXmax(NPIX);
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
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double norm_w1 = sumar(exposicionSinXmax.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] /= norm_w1;
    double *expoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&expoSinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    exposicionSinXmax.clear();

    vector<double> atenuacionSinXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacionSinXmax[i] = objetos.flujo_aten[i];
    double *flujoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoSinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoSinXmax, atenuacionSinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    atenuacionSinXmax.clear();

    vector<double> exposicionConXmax(NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] = expoVert[pix]/expoVertTotal*nVertConXmax + expoInc[pix]/expoIncTotal*nIncConXmax;
    double norm_w2 = sumar(exposicionConXmax.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] /= norm_w2;
    double *expoConXmax;
    CUDA_CALL(cudaMalloc((void**)&expoConXmax, NPIX*sizeof(double)));
    cudaMemcpy(expoConXmax, exposicionConXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);
    exposicionConXmax.clear();
    vector<double> atenuacionConXmax(nObj);
    for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i]; // para 0% es la mism
    double *flujoConXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoConXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    // Declaraciones previas
    vector<int> conteoEventos_sinXmax(NPIX), conteoEventos_conXmax(NPIX);
    int *conteoEventos_sinXmax_d, *conteoEventos_conXmax_d;
    CUDA_CALL(cudaMalloc((void**)&conteoEventos_sinXmax_d, NPIX*sizeof(int)));
    CUDA_CALL(cudaMalloc((void**)&conteoEventos_conXmax_d, NPIX*sizeof(int)));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;

    thrust::device_vector<double> s_por_theta_y_pix_sinXmax(NPIX*nThetas), s_por_theta_y_pix_conXmax(NPIX*nThetas);
    thrust::device_vector<double> norm_sinXmax(nThetas), norm_conXmax(nThetas); // Vector para almacenar las normas de s
    double *norm_sinXmax_ptr = thrust::raw_pointer_cast(norm_sinXmax.data());
    double *norm_conXmax_ptr = thrust::raw_pointer_cast(norm_conXmax.data());
    double *s_por_theta_y_pix_sinXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_sinXmax.data());
    double *s_por_theta_y_pix_conXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_conXmax.data());

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    vector<double> thetas0(nMuestras), alphas0(nMuestras);
    //calculo para 0% de descarte
    int nEv = nAuger; //eventos a considerar

    float fDesc = 0.0, fDescSig = percentiles[0]/100.0;
    int nDesc = 0, nDescSig = nAugerSinXmax + nAugerConXmax*fDescSig;

    clock_t start_s, end_s;
    // Sumo las señales de los objetos en cada pixel y theta
    start_s = clock();
    thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
    thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos2Pob<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d,
                                                    nObj, obj_pos, expoSinXmax, expoConXmax, flujoSinXmax, flujoConXmax, s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr);
    CUDA_CALL(cudaDeviceSynchronize()); 
    // Calculo la normalizacion de la señal
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), norm_sinXmax.begin());
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), norm_conXmax.begin());
    end_s = clock();
    double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;

    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
    string nombreResultado = oss.str() + "pR";

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
    ofstream resultadosMuestras(carpetaResultados + nombreResultado + "_" + escenario + "_CenA.dat"); // ios::app
    cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
    for(int n = 0; n < nMuestras; n++){
        if(n%(nMuestras/5) == 0){
            barraProgreso(n, nMuestras);
            cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
        }
        vector<RCDet2> &muestra = muestras[n];
        // resultTS resultado = calcularTS(muestra, NPIX, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
        npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
        fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
        pixelesDatos.clear();
        for(int i = nDesc; i < nAuger; i++){
            coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            if(muestra[i].Xmax == 0.0) conteoEventos_sinXmax[pix]++;
            else conteoEventos_conXmax[pix]++;
            if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 1){
                npixDatos++;
                pixelesDatos.push_back(pix);
            }
        }
        CUDA_CALL(cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

        calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                            expoSinXmax, expoConXmax,
                                            s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                            norm_sinXmax_ptr, norm_conXmax_ptr, 
                                            conteoEventos_sinXmax_d, conteoEventos_conXmax_d, 
                                            TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo

        thetas0[n] = ang_a_rad(thetamax);
        alphas0[n] = alphamax;

        resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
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

    double fracConXmax;
    for(int p = 0; p < percentiles.size(); p++){
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nDesc = nAugerConXmax*fDesc;
        int nEv = nAuger - nDesc;
        fracSinXmax = 1.0*nAugerSinXmax/nEv;
        fracConXmax = 1.0*(nAugerConXmax - nDesc)/nEv;

        // thrust::transform(thrust::device, expoConXmax, expoConXmax + NPIX, expoConXmax, [=] __device__ (double val) -> double {
        //     return val * fDesc;});

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);
        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expoConXmax,
                                                        nObj, obj_pos, flujoConXmax, s_por_theta_y_pix_conXmax_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), norm_conXmax.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = NPIX*(idxThetaAGuardar-1); i < NPIX*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();

        // for(int i = 0; i < NPIX; i++) n_H0[i] = exposicionSinXmax[i]/sumar(exposicionSinXmax.data(), NPIX)*fracSinXmax + exposicionConXmax[i]/sumar(exposicionConXmax.data(), NPIX)*fracConXmax;
        // normaH0 = sumar(n_H0, NPIX);
        // for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
        // CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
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
            fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
            fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
            pixelesDatos.clear();
            for(int i = 0; i < nAuger-nDesc; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                if(muestra[i].Xmax == 0.0) conteoEventos_sinXmax[pix]++;
                else conteoEventos_conXmax[pix]++;
                if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            CUDA_CALL(cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            // thetaSinXmax = thetas0[n];
            // alphaSinXmax = alphas0[n];

            // thrust::fill(s_sinXmax.begin(), s_sinXmax.end(), 0.0);
            // calcularSenalObjetos<<<(NPIX + NUMTHREADS - 1)/NUMTHREADS, NUMTHREADS>>>(thetaSinXmax, pixeles_d, expoSinXmax, nObj, obj_pos, flujoSinXmax, s_sinXmax_ptr);
            // CUDA_CALL(cudaDeviceSynchronize());
            // double normaSinXmax = thrust::reduce(s_sinXmax.begin(), s_sinXmax.end(), 0.0);

            calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                expoSinXmax, expoConXmax,
                                                s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                                norm_sinXmax_ptr, norm_conXmax_ptr, 
                                                conteoEventos_sinXmax_d, conteoEventos_conXmax_d, 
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

void test2Pob_2(string modelo){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = 2;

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

    int X = 1; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/test2Pob_2/" + subCarpeta;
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
    int nMuestras = 100;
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
            GenXmax(nXmaxs, E*1e18, A, MODEL, X, Xmaxs_aux);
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


    // --------------------------------------------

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

    //precalculo la exposicion y la atenuacion para los eventos sin info
    double fracSinXmax = 1.0*nAugerSinXmax/nAuger;
    // double thetaSinXmax = ang_a_rad(15.0); //angulo medio para los eventos sin Xmax
    // double alphaSinXmax = 0.08;
    vector<double> exposicionSinXmax(NPIX);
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
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double norm_w1 = sumar(exposicionSinXmax.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] /= norm_w1;
    double *expoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&expoSinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    exposicionSinXmax.clear();

    vector<double> atenuacionSinXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacionSinXmax[i] = objetos.flujo_aten[i];
    double *flujoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoSinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoSinXmax, atenuacionSinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    atenuacionSinXmax.clear();

    vector<double> exposicionConXmax(NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] = expoVert[pix]/expoVertTotal*nVertConXmax + expoInc[pix]/expoIncTotal*nIncConXmax;
    double norm_w2 = sumar(exposicionConXmax.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] /= norm_w2;
    double *expoConXmax;
    CUDA_CALL(cudaMalloc((void**)&expoConXmax, NPIX*sizeof(double)));
    cudaMemcpy(expoConXmax, exposicionConXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);
    exposicionConXmax.clear();
    vector<double> atenuacionConXmax(nObj);
    for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i]; // para 0% es la mism
    double *flujoConXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoConXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    // Declaraciones previas
    vector<int> conteoEventos_sinXmax(NPIX), conteoEventos_conXmax(NPIX);
    int *conteoEventos_sinXmax_d, *conteoEventos_conXmax_d;
    CUDA_CALL(cudaMalloc((void**)&conteoEventos_sinXmax_d, NPIX*sizeof(int)));
    CUDA_CALL(cudaMalloc((void**)&conteoEventos_conXmax_d, NPIX*sizeof(int)));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;

    thrust::device_vector<double> s_por_theta_y_pix_sinXmax(NPIX*nThetas), s_por_theta_y_pix_conXmax(NPIX*nThetas);
    thrust::device_vector<double> norm_sinXmax(nThetas), norm_conXmax(nThetas); // Vector para almacenar las normas de s
    double *norm_sinXmax_ptr = thrust::raw_pointer_cast(norm_sinXmax.data());
    double *norm_conXmax_ptr = thrust::raw_pointer_cast(norm_conXmax.data());
    double *s_por_theta_y_pix_sinXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_sinXmax.data());
    double *s_por_theta_y_pix_conXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_conXmax.data());

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    vector<double> thetas0(nMuestras), alphas0(nMuestras);
    //calculo para 0% de descarte
    int nEv = nAuger; //eventos a considerar

    float fDesc = 0.0, fDescSig = percentiles[0]/100.0;
    int nDesc = 0, nDescSig = nAugerSinXmax + nAugerConXmax*fDescSig;

    clock_t start_s, end_s;
    // Sumo las señales de los objetos en cada pixel y theta
    start_s = clock();
    thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
    thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos2Pob<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d,
                                                    nObj, obj_pos, expoSinXmax, expoConXmax, flujoSinXmax, flujoConXmax, s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr);
    CUDA_CALL(cudaDeviceSynchronize()); 
    // Calculo la normalizacion de la señal
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), norm_sinXmax.begin());
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), norm_conXmax.begin());
    end_s = clock();
    double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;

    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
    string nombreResultado = oss.str() + "pR";

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
    ofstream resultadosMuestras(carpetaResultados + nombreResultado + "_" + escenario + "_CenA.dat"); // ios::app
    cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
    for(int n = 0; n < nMuestras; n++){
        if(n%(nMuestras/5) == 0){
            barraProgreso(n, nMuestras);
            cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
        }
        vector<RCDet2> &muestra = muestras[n];
        // resultTS resultado = calcularTS(muestra, NPIX, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
        npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
        fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
        pixelesDatos.clear();
        for(int i = nDesc; i < nAuger; i++){
            coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            if(muestra[i].Xmax == 0.0) conteoEventos_sinXmax[pix]++;
            else conteoEventos_conXmax[pix]++;
            if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 1){
                npixDatos++;
                pixelesDatos.push_back(pix);
            }
        }
        CUDA_CALL(cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

        calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                            expoSinXmax, expoConXmax,
                                            s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                            norm_sinXmax_ptr, norm_conXmax_ptr, 
                                            conteoEventos_sinXmax_d, conteoEventos_conXmax_d, 
                                            TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo

        thetas0[n] = thetamax;
        alphas0[n] = alphamax;

        resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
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

    double fracConXmax;
    for(int p = 0; p < percentiles.size(); p++){
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nDesc = nAugerConXmax*fDesc;
        int nEv = nAuger - nDesc;
        fracSinXmax = 1.0*nAugerSinXmax/nEv;
        fracConXmax = 1.0*(nAugerConXmax - nDesc)/nEv;

        // thrust::transform(thrust::device, expoConXmax, expoConXmax + NPIX, expoConXmax, [=] __device__ (double val) -> double {
        //     return val * fDesc;});

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);
        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expoConXmax,
                                                        nObj, obj_pos, flujoConXmax, s_por_theta_y_pix_conXmax_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), norm_conXmax.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl; 
        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = NPIX*(idxThetaAGuardar-1); i < NPIX*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();

        // for(int i = 0; i < NPIX; i++) n_H0[i] = exposicionSinXmax[i]/sumar(exposicionSinXmax.data(), NPIX)*fracSinXmax + exposicionConXmax[i]/sumar(exposicionConXmax.data(), NPIX)*fracConXmax;
        // normaH0 = sumar(n_H0, NPIX);
        // for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
        // CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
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
            fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
            fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
            pixelesDatos.clear();
            for(int i = 0; i < nAuger-nDesc; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                if(muestra[i].Xmax == 0.0) conteoEventos_sinXmax[pix]++;
                else conteoEventos_conXmax[pix]++;
                if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            CUDA_CALL(cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            // thetaSinXmax = thetas0[n];
            // alphaSinXmax = alphas0[n];

            // thrust::fill(s_sinXmax.begin(), s_sinXmax.end(), 0.0);
            // calcularSenalObjetos<<<(NPIX + NUMTHREADS - 1)/NUMTHREADS, NUMTHREADS>>>(thetaSinXmax, pixeles_d, expoSinXmax, nObj, obj_pos, flujoSinXmax, s_sinXmax_ptr);
            // CUDA_CALL(cudaDeviceSynchronize());
            // double normaSinXmax = thrust::reduce(s_sinXmax.begin(), s_sinXmax.end(), 0.0);

            calcularTSs2Pob_2(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                expoSinXmax, expoConXmax,
                                                s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                                norm_sinXmax_ptr, norm_conXmax_ptr, 
                                                conteoEventos_sinXmax_d, conteoEventos_conXmax_d, 
                                                15, 0.07,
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

// intentando mantener la estadistica
void test2Pob_3(string modelo){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = 2;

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

    int X = 1; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/test2Pob_3_3/" + subCarpeta;
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger);

    int nAuger = evsAuger.size();
    float alpha = 0.055; //fije esta fraccion para que el numero de eventos en 27 grados alredor de CenA sea la misma que en los datos
    int nCatalogo = (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;
    coordEsf cenA_gal = cambioDeCoordenadas({ang_a_rad(201.37), ang_a_rad(-43.02)}, "eq", "gal");

    // genero las muestras
    int nMuestras = 100;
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
            GenXmax(nXmaxs, E*1e18, A, MODEL, X, Xmaxs_aux);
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


    // --------------------------------------------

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

    //precalculo la exposicion y la atenuacion para los eventos sin info
    double fracSinXmax = 1.0*nAugerSinXmax/nAuger;
    // double thetaSinXmax = ang_a_rad(15.0); //angulo medio para los eventos sin Xmax
    // double alphaSinXmax = 0.08;
    vector<double> exposicionSinXmax(NPIX);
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
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double norm_w1 = sumar(exposicionSinXmax.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] /= norm_w1;
    double *expoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&expoSinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));

    vector<double> atenuacionSinXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacionSinXmax[i] = objetos.flujo_aten[i];
    double *flujoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoSinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoSinXmax, atenuacionSinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    atenuacionSinXmax.clear();

    vector<double> exposicionConXmax(NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] = expoVert[pix]/expoVertTotal*nVertConXmax + expoInc[pix]/expoIncTotal*nIncConXmax;
    double norm_w2 = sumar(exposicionConXmax.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] /= norm_w2;
    double *expoConXmax;
    CUDA_CALL(cudaMalloc((void**)&expoConXmax, NPIX*sizeof(double)));
    cudaMemcpy(expoConXmax, exposicionConXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);
    exposicionConXmax.clear();
    vector<double> atenuacionConXmax(nObj);
    for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i]; // para 0% es la mism
    double *flujoConXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoConXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    // Declaraciones previas
    vector<int> conteoEventos_sinXmax(NPIX), conteoEventos_conXmax(NPIX);
    int *conteoEventos_sinXmax_d, *conteoEventos_conXmax_d;
    CUDA_CALL(cudaMalloc((void**)&conteoEventos_sinXmax_d, NPIX*sizeof(int)));
    CUDA_CALL(cudaMalloc((void**)&conteoEventos_conXmax_d, NPIX*sizeof(int)));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;

    thrust::device_vector<double> s_por_theta_y_pix_sinXmax(NPIX*nThetas), s_por_theta_y_pix_conXmax(NPIX*nThetas);
    thrust::device_vector<double> norm_sinXmax(nThetas), norm_conXmax(nThetas); // Vector para almacenar las normas de s
    double *norm_sinXmax_ptr = thrust::raw_pointer_cast(norm_sinXmax.data());
    double *norm_conXmax_ptr = thrust::raw_pointer_cast(norm_conXmax.data());
    double *s_por_theta_y_pix_sinXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_sinXmax.data());
    double *s_por_theta_y_pix_conXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_conXmax.data());

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    vector<double> thetas0(nMuestras), alphas0(nMuestras);
    //calculo para 0% de descarte
    int nEv = nAuger; //eventos a considerar

    float fDesc = 0.0, fDescSig = percentiles[0]/100.0;
    int nDesc = 0, nDescSig = nAugerSinXmax + nAugerConXmax*fDescSig;

    clock_t start_s, end_s;
    // Sumo las señales de los objetos en cada pixel y theta
    start_s = clock();
    thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
    thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos2Pob<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d,
                                                    nObj, obj_pos, expoSinXmax, expoConXmax, flujoSinXmax, flujoConXmax, s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr);
    CUDA_CALL(cudaDeviceSynchronize()); 
    // Calculo la normalizacion de la señal
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), norm_sinXmax.begin());
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), norm_conXmax.begin());
    end_s = clock();
    double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;

    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
    string nombreResultado = oss.str() + "pR";

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
    ofstream resultadosMuestras(carpetaResultados + nombreResultado + "_" + escenario + "_CenA.dat"); // ios::app
    cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
    for(int n = 0; n < nMuestras; n++){
        if(n%(nMuestras/5) == 0){
            barraProgreso(n, nMuestras);
            cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
        }
        vector<RCDet2> &muestra = muestras[n];
        // resultTS resultado = calcularTS(muestra, NPIX, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
        npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
        fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
        pixelesDatos.clear();
        for(int i = nDesc; i < nAuger; i++){
            coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            if(muestra[i].Xmax == 0.0) conteoEventos_sinXmax[pix]++;
            else conteoEventos_conXmax[pix]++;
            if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 1){
                npixDatos++;
                pixelesDatos.push_back(pix);
            }
        }
        CUDA_CALL(cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

        calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                            expoSinXmax, expoConXmax,
                                            s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                            norm_sinXmax_ptr, norm_conXmax_ptr, 
                                            conteoEventos_sinXmax_d, conteoEventos_conXmax_d, 
                                            TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo

        thetas0[n] = ang_a_rad(thetamax);
        alphas0[n] = alphamax;

        resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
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

    double fracConXmax;
    for(int p = 0; p < percentiles.size(); p++){
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nDesc = nAugerConXmax*fDesc;
        int nEv = nAuger - nDesc;
        fracSinXmax = 1.0*nAugerSinXmax/nEv;
        fracConXmax = 1.0*(nAugerConXmax - nDesc)/nEv;

        for(int i = 0; i < NPIX; i++) exposicionSinXmax[i] += exposicionConXmax[i]*fDesc;
        double norm_w1 = sumar(exposicionSinXmax.data(), NPIX);
        for(int i = 0; i < NPIX; i++) exposicionSinXmax[i] /= norm_w1;
        cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);

        // thrust::transform(thrust::device, expoConXmax, expoConXmax + NPIX, expoConXmax, [=] __device__ (double val) -> double {
        //     return val * fDesc;});

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);
        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
        thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos2Pob<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d,
                                                    nObj, obj_pos, expoSinXmax, expoConXmax, flujoSinXmax, flujoConXmax, s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), norm_conXmax.begin());
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), norm_sinXmax.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = NPIX*(idxThetaAGuardar-1); i < NPIX*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();

        // for(int i = 0; i < NPIX; i++) n_H0[i] = exposicionSinXmax[i]/sumar(exposicionSinXmax.data(), NPIX)*fracSinXmax + exposicionConXmax[i]/sumar(exposicionConXmax.data(), NPIX)*fracConXmax;
        // normaH0 = sumar(n_H0, NPIX);
        // for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
        // CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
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
            fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
            fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
            pixelesDatos.clear();
            for(int i = 0; i < nAuger-nDesc; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                if(muestra[i].Xmax == 0.0) conteoEventos_sinXmax[pix]++;
                else conteoEventos_conXmax[pix]++;
                if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            // mando todo lo descartado a la parte sin Xmax
            for(int i = nAuger-nDesc; i < nAuger; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos_sinXmax[pix]++;
                if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            CUDA_CALL(cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            // thetaSinXmax = thetas0[n];
            // alphaSinXmax = alphas0[n];

            // thrust::fill(s_sinXmax.begin(), s_sinXmax.end(), 0.0);
            // calcularSenalObjetos<<<(NPIX + NUMTHREADS - 1)/NUMTHREADS, NUMTHREADS>>>(thetaSinXmax, pixeles_d, expoSinXmax, nObj, obj_pos, flujoSinXmax, s_sinXmax_ptr);
            // CUDA_CALL(cudaDeviceSynchronize());
            // double normaSinXmax = thrust::reduce(s_sinXmax.begin(), s_sinXmax.end(), 0.0);

            calcularTSs2Pob_2(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                expoSinXmax, expoConXmax,
                                                s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                                norm_sinXmax_ptr, norm_conXmax_ptr, 
                                                conteoEventos_sinXmax_d, conteoEventos_conXmax_d, 
                                                15.0, 0.07,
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

// peso de cada evento segun la rigidez
void test2Pob_4(string modelo){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = 2;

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

    int X = 1; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Ideal/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/test2Pob_4_2/" + subCarpeta;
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
    int nMuestras = 100;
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
            GenXmax(nXmaxs, E*1e18, A, MODEL, X, Xmaxs_aux);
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


    // --------------------------------------------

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

    //precalculo la exposicion y la atenuacion para los eventos sin info
    double fracSinXmax = 1.0*nAugerSinXmax/nAuger;
    // double thetaSinXmax = ang_a_rad(15.0); //angulo medio para los eventos sin Xmax
    // double alphaSinXmax = 0.08;
    vector<double> exposicionSinXmax(NPIX);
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
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double norm_w1 = sumar(exposicionSinXmax.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionSinXmax[pix] /= norm_w1;
    double *expoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&expoSinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));

    vector<double> atenuacionSinXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacionSinXmax[i] = objetos.flujo_aten[i];
    double *flujoSinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoSinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoSinXmax, atenuacionSinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    atenuacionSinXmax.clear();

    vector<double> exposicionConXmax(NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] = expoVert[pix]/expoVertTotal*nVertConXmax + expoInc[pix]/expoIncTotal*nIncConXmax;
    double norm_w2 = sumar(exposicionConXmax.data(), NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicionConXmax[pix] /= norm_w2;
    double *expoConXmax;
    CUDA_CALL(cudaMalloc((void**)&expoConXmax, NPIX*sizeof(double)));
    cudaMemcpy(expoConXmax, exposicionConXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);
    exposicionConXmax.clear();
    vector<double> atenuacionConXmax(nObj);
    for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i]; // para 0% es la mism
    double *flujoConXmax;
    CUDA_CALL(cudaMalloc((void**)&flujoConXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    // Declaraciones previas
    vector<int> conteoEventos_sinXmax(NPIX), conteoEventos_conXmax(NPIX);
    int *conteoEventos_sinXmax_d, *conteoEventos_conXmax_d;
    CUDA_CALL(cudaMalloc((void**)&conteoEventos_sinXmax_d, NPIX*sizeof(int)));
    CUDA_CALL(cudaMalloc((void**)&conteoEventos_conXmax_d, NPIX*sizeof(int)));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;

    thrust::device_vector<double> s_por_theta_y_pix_sinXmax(NPIX*nThetas), s_por_theta_y_pix_conXmax(NPIX*nThetas);
    thrust::device_vector<double> norm_sinXmax(nThetas), norm_conXmax(nThetas); // Vector para almacenar las normas de s
    double *norm_sinXmax_ptr = thrust::raw_pointer_cast(norm_sinXmax.data());
    double *norm_conXmax_ptr = thrust::raw_pointer_cast(norm_conXmax.data());
    double *s_por_theta_y_pix_sinXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_sinXmax.data());
    double *s_por_theta_y_pix_conXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_conXmax.data());

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    vector<double> thetas0(nMuestras), alphas0(nMuestras);
    //calculo para 0% de descarte
    int nEv = nAuger; //eventos a considerar

    float fDesc = 0.0, fDescSig = percentiles[0]/100.0;
    int nDesc = 0, nDescSig = nAugerSinXmax + nAugerConXmax*fDescSig;

    clock_t start_s, end_s;
    // Sumo las señales de los objetos en cada pixel y theta
    start_s = clock();
    thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
    thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos2Pob<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d,
                                                    nObj, obj_pos, expoSinXmax, expoConXmax, flujoSinXmax, flujoConXmax, s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr);
    CUDA_CALL(cudaDeviceSynchronize()); 
    // Calculo la normalizacion de la señal
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), norm_sinXmax.begin());
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), norm_conXmax.begin());
    end_s = clock();
    double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;

    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
    string nombreResultado = oss.str() + "pR";

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
    ofstream resultadosMuestras(carpetaResultados + nombreResultado + "_" + escenario + "_CenA.dat"); // ios::app
    cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
    for(int n = 0; n < nMuestras; n++){
        if(n%(nMuestras/5) == 0){
            barraProgreso(n, nMuestras);
            cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
        }
        vector<RCDet2> &muestra = muestras[n];
        // resultTS resultado = calcularTS(muestra, NPIX, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
        npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
        fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
        pixelesDatos.clear();
        for(int i = nDesc; i < nAuger; i++){
            coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            if(muestra[i].Xmax == 0.0) conteoEventos_sinXmax[pix]++;
            else conteoEventos_conXmax[pix]++;
            if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 1){
                npixDatos++;
                pixelesDatos.push_back(pix);
            }
        }
        CUDA_CALL(cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

        calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                            expoSinXmax, expoConXmax,
                                            s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                            norm_sinXmax_ptr, norm_conXmax_ptr, 
                                            conteoEventos_sinXmax_d, conteoEventos_conXmax_d, 
                                            TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo

        thetas0[n] = ang_a_rad(thetamax);
        alphas0[n] = alphamax;

        resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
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

    double fracConXmax;
    for(int p = 0; p < percentiles.size(); p++){
        ostringstream oss;
        oss << fixed << setprecision(1) << percentiles[p];
        string nombreResultado = oss.str() + "pR";
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nDesc = nAugerConXmax*fDesc;
        int nEv = nAuger - nDesc;
        fracSinXmax = 1.0*nAugerSinXmax/nEv;
        fracConXmax = 1.0*(nAugerConXmax - nDesc)/nEv;

        // for(int i = 0; i < NPIX; i++) exposicionSinXmax[i] += exposicionConXmax[i]*fDesc;
        // double norm_w1 = sumar(exposicionSinXmax.data(), NPIX);
        // for(int i = 0; i < NPIX; i++) exposicionSinXmax[i] /= norm_w1;
        // cudaMemcpy(expoSinXmax, exposicionSinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice);


        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacionConXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujoConXmax, atenuacionConXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);
        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
        thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos2Pob_4<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d,
                                                    nObj, obj_pos, expoSinXmax, expoConXmax, flujoSinXmax, flujoConXmax, s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr, 0.7);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), norm_conXmax.begin());
        // thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), norm_sinXmax.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = NPIX*(idxThetaAGuardar-1); i < NPIX*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();

        // for(int i = 0; i < NPIX; i++) n_H0[i] = exposicionSinXmax[i]/sumar(exposicionSinXmax.data(), NPIX)*fracSinXmax + exposicionConXmax[i]/sumar(exposicionConXmax.data(), NPIX)*fracConXmax;
        // normaH0 = sumar(n_H0, NPIX);
        // for(int i = 0; i < NPIX; i++) n_H0[i] /= normaH0;
        // CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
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
            fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
            fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
            pixelesDatos.clear();
            for(int i = 0; i < nAuger-nDesc; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 0){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
                if(muestra[i].Xmax == 0.0) conteoEventos_sinXmax[pix]++;
                else conteoEventos_conXmax[pix]++; // para 30% sumo 1, para 60% sumo 2, para 90% sumo 3
            }
            // mando todo lo descartado a la parte sin Xmax
            // for(int i = nAuger-nDesc; i < nAuger; i++){
            //     coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
            //     int pix = ang2pix(pos, true);
            //     if(conteoEventos_sinXmax[pix] + conteoEventos_conXmax[pix] == 0){
            //         npixDatos++;
            //         pixelesDatos.push_back(pix);
            //     }
            //     conteoEventos_sinXmax[pix]++;
            // }
            CUDA_CALL(cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            // thetaSinXmax = thetas0[n];
            // alphaSinXmax = alphas0[n];

            // thrust::fill(s_sinXmax.begin(), s_sinXmax.end(), 0.0);
            // calcularSenalObjetos<<<(NPIX + NUMTHREADS - 1)/NUMTHREADS, NUMTHREADS>>>(thetaSinXmax, pixeles_d, expoSinXmax, nObj, obj_pos, flujoSinXmax, s_sinXmax_ptr);
            // CUDA_CALL(cudaDeviceSynchronize());
            // double normaSinXmax = thrust::reduce(s_sinXmax.begin(), s_sinXmax.end(), 0.0);

            calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                expoSinXmax, expoConXmax,
                                                s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                                norm_sinXmax_ptr, norm_conXmax_ptr, 
                                                conteoEventos_sinXmax_d, conteoEventos_conXmax_d, 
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

void incluyendoSinInfo2_2(string modelo, int idxEscenario_, int X_){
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

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/incluyendoSinInfo2/" + subCarpeta + "/";
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);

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

    thrust::device_vector<double> s_por_theta_y_pix(NPIX*nThetas); // Vector para almacenar s por theta y pixel
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s+
    double *s_por_theta_y_pix_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix.data());
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    //hipotesis nula
    vector<double> exposicion(NPIX);
    vector<double> exposicion_sinXmax(NPIX);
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
    for(int pix = 0; pix < NPIX; pix++) exposicion_sinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double *expo_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_sinXmax, NPIX*sizeof(double)));
    double *expo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_conXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expo_sinXmax, exposicion_sinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    vector<double> atenuacion_sinXmax(nObj);
    vector<double> atenuacion_conXmax(nObj);
    for(int i = 0; i < nObj; i++) atenuacion_sinXmax[i] = objetos.flujo_aten[i]; // se fija
    double *flujo_sinXmax;
    double *flujo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&flujo_sinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMalloc((void**)&flujo_conXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo_sinXmax, atenuacion_sinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    double *n_H0 = new double[NPIX];
    double normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));

    float fDesc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = nAugerSinXmax + nAugerConXmax*(1.0-fDesc);

        for(int pix = 0; pix < NPIX; pix++){
            exposicion_conXmax[pix] = expoVert[pix]/expoVertTotal*(nVertConXmax*(1.0-fDesc)) + expoInc[pix]/expoIncTotal*(nIncConXmax*(1.0-fDesc));
        }
        CUDA_CALL(cudaMemcpy(expo_conXmax, exposicion_conXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
        // actualizo las hipotesis nulas
        for(int pix = 0; pix < NPIX; pix++) n_H0[pix] = exposicion_conXmax[pix] + exposicion_sinXmax[pix];
        normaH0 = sumar(n_H0, NPIX);
        for(int pix = 0; pix < NPIX; pix++) n_H0[pix] /= normaH0;
        CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacion_conXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujo_conXmax, atenuacion_conXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);

        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos2<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_conXmax, exposicion_sinXmax, nObj, obj_pos, flujo_conXmax, flujo_sinXmax, s_por_theta_y_pix_evDesc_ptr, s_por_theta_y_pix_evNoDesc_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / NPIX;});
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix.begin(), thrust::make_discard_iterator(), normas.begin());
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
                                                normas_ptr, s_por_theta_y_pix_ptr,
                                                n_H0_d, conteoEventos_d, pixelesDatos_d,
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
