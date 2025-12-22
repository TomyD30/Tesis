#include "likelihood.cuh"

// int main(){
//     SCAN2DCompleto_v2();

//     return 0;
// }

struct RayosCosmicos2{
    int n;
    coordEsf* posTierra;
    float* E;
    int* Z;
};

resultTS calcularTS(RayosCosmicos2 &eventos, int npix, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha, double *normas_ptr, double *s_por_pix_ptr, double *n_H0_d){
    int *conteoEventos = new int[npix]();
    int npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
    vector<int> pixelesDatos; // Vector para almacenar los pixeles con datos
    for(int i = 0; i < eventos.n; i++){
        coordEsf pos = eventos.posTierra[i]; // estas coordenadas estan en galacticas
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

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    calcularTSs(npix, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                        normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
    auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
    int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
    double tsmax = *max_iter; // Valor del máximo en el bloque
    double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
    double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
    return {tsmax, thetamax, alphamax};
}

struct RCEmit{
    float E;
    int Z;
};
struct RCDet{
    coordEsf posTierra;
    float E;
    int Z;
};

struct Abundancia{
    double E;
    vector<double> probs; // pesos / probabilidades por elemento
};

struct Abundancias{
    vector<string> elementos; // nombres de columnas (excepto E)
    vector<Abundancia> abundancias; // filas ordenadas por E
};

void cargarAbundancias(string nombreArchivo, Abundancias &abundancias){
    ifstream archivo(nombreArchivo);
    if (!archivo.is_open()) {
        cerr << "No se pudo abrir el archivo de abundancias: " << nombreArchivo << endl;
        exit(1);
    }
    else{
        cout << "Cargando abundancias desde: " << nombreArchivo << endl;
    }

    // Leer encabezado (nombres de columnas)
    string line;
    getline(archivo, line);
    istringstream header(line);
    string col;
    vector<string> elementos;
    header >> col; // Ignorar la primera columna (energía)
    while (header >> col) {
        elementos.push_back(col);
    }
    abundancias.elementos = elementos;

    // Leer filas
    while (getline(archivo, line)) {
        istringstream ss(line);
        Abundancia data;
        ss >> data.E;
        double p;
        while (ss >> p) data.probs.push_back(p);
        abundancias.abundancias.push_back(data);
    }
    archivo.close();
}

vector<double> interpolarProbs(float E, Abundancias &abundancias){
    // Casos limites
    if (E <= abundancias.abundancias.front().E) return abundancias.abundancias.front().probs;
    if (E >= abundancias.abundancias.back().E)  return abundancias.abundancias.back().probs;

    // Buscar el primer row con E >= Estar
    auto it = std::lower_bound(abundancias.abundancias.begin(), abundancias.abundancias.end(), E,
                               [](const Abundancia& r, double val){ return r.E < val; });

    if (it != abundancias.abundancias.end() && it->E == E) return it->probs;

    // Interpolacion lineal entre it-1 e it
    auto it_prev = it - 1;
    float E1 = it_prev->E;
    float E2 = it->E;
    vector<double> probs1 = it_prev->probs;
    vector<double> probs2 = it->probs;
    vector<double> probs_interp(probs1.size());
    for(size_t i = 0; i < probs1.size(); i++){
        probs_interp[i] = probs1[i] + (probs2[i] - probs1[i]) * (E - E1) / (E2 - E1);
    }
    return probs_interp;
}

map<string, int> elementoAZ = {
    {"H", 1}, {"He", 2}, {"N", 7}, {"Si", 14}, {"Fe", 26}
};

int calcularZ(float E, Abundancias &abundancias, mt19937 &gen){
    vector<double> probs = interpolarProbs(E, abundancias);

    // Ahora selecciono un elemento basado en las probabilidades
    discrete_distribution<> dist(probs.begin(), probs.end());
    int idx = dist(gen);
    string elementoSeleccionado = abundancias.elementos[idx];
    if(elementoAZ.find(elementoSeleccionado) != elementoAZ.end()){
        return elementoAZ[elementoSeleccionado];
    } else {
        cerr << "Elemento desconocido: " << elementoSeleccionado << endl;
        exit(1);
    }
}

// para generacion de escenarios
void estudiarEscenario(){
    clock_t start, end;
    start = clock();

    string modelo = "swift_bat_agn"; // 2mass_hyperleda | fermi_lat_agn | sbg | swift_bat_agn

    //Cargo las abundancias para la parte ISO
    Abundancias abundanciasISO;
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasISO);

    //Cargo la parte del catalogo
    Abundancias abundanciasCatalogo;
    cargarAbundancias("Escenarios/Abundancias/" + modelo + "_HECF2023.dat", abundanciasCatalogo);

    RayosCosmicos evsAuger = cargarDatosAuger("../../Datos/datos2022_38EeV.dat", 38.0, "eq", "gal", "deg", true);

    // Precargo posiciones del modelo
    string archivoModelo = "Modelos/" + modelo + "/HECF2023.dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int nAuger = evsAuger.n;
    float alpha = 0.084;
    int nCatalogo= (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;

    vector<float> energiasAuger(nAuger);
    for(int i = 0; i < nAuger; i++) energiasAuger[i] = evsAuger.E[i];

    // genero las muestras
    int nMuestras = 1000;

    random_device rd;
    mt19937 gen(rd());

    clock_t start_m, end_m;
    start_m = clock();
    vector<vector<RCDet>> muestras(nMuestras, vector<RCDet>(nAuger));
    // vector<int> conteoPorObjeto(nObj, 0);
    normal_distribution<> gaussiana(0, 20.0*M_PI/180.0);
    uniform_real_distribution<> rand01(0.0, 1.0);
    for(int n = 0; n < nMuestras; n++){
        shuffle(energiasAuger.begin(), energiasAuger.end(), gen);
        vector<RCDet> &muestra = muestras[n];
        float E;
        int Z;
        coordEsf pos;
        for (int i = 0; i < nIso; ++i){
            E = energiasAuger[i];
            Z = calcularZ(E, abundanciasISO, gen);
            pos = angsIsotropicos(gen);
            muestra[i] = {cambioDeCoordenadas(pos,"eq","gal"), E, Z};
        }
        for (int i = nIso; i < nAuger; ++i){
            E = energiasAuger[i];
            Z = calcularZ(E, abundanciasCatalogo, gen);
            // Posicion de Cen A en galacticas
            // Genero un angulo aleatorio con una gaussiana de sigma 10 grados alrededor de Cen A
            float dtheta = gaussiana(gen);
            // float dtheta = ang_a_rad(11.45)*33/(E/Z);
            // float dtheta = ang_a_rad(16.2);
            float dphi = 2*M_PI*rand01(gen);
            int idx_obj = objs_dist(gen);
            // conteoPorObjeto[idx_obj]++;
            coordEsf posObj = objetos.pos[idx_obj]; // en galacticas
            coordEsf pos = {posObj.ang1 + dtheta*cos(dphi), posObj.ang2 + dtheta*sin(dphi)}; // me parece que es una aprox esta forma que funciona bien para angulos chicos, deberia chequear que no salga del rango tambien?
            //chequeo que no se salga de rango
            if(pos.ang2 > M_PI/2) pos.ang2 = M_PI - pos.ang2;
            if(pos.ang2 < -M_PI/2) pos.ang2 = -M_PI - pos.ang2;
            if(pos.ang1 > 2*M_PI) pos.ang1 -= 2*M_PI;
            if(pos.ang1 < 0) pos.ang1 += 2*M_PI;
            // coordEsf pos = angsIsotropicos();
            muestra[i] = {pos, E, Z};
        }
    }
    end_m = clock();
    double tiempo_m = double(end_m - start_m) / CLOCKS_PER_SEC;
    cout << "Tiempo de creacion de muestras: " << tiempo_m << " segundos." << endl;

    // float flujoTotal = 0.0;
    // for(int i = 0; i < nObj; i++) flujoTotal += objetos.flujo_aten[i];
    // for(int i = 0; i < nObj; i++){
    //     cout << "Objeto " << i << ": " << conteoPorObjeto[i] << "(" << (100.0*conteoPorObjeto[i])/(nMuestras*nCatalogo) << "%)" << "(" << objetos.flujo_aten[i]/flujoTotal*100.0 << "%)" << endl;
    // }
    // return;

    Mapa exposicion = obtenerMapa(NSIDE);
    for(int i = 0; i < exposicion.npix; i++){
        // coordEsf pixPos = exposicion.pixeles[i];
        // exposicion.valores[i] = expoAugerTotal(cambioDeCoordenadas(pixPos,"gal","eq").ang2, true); //creo que deberia calcular distinto la expo horizontal y la vertical
    }
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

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
    cudaMalloc((void**)&obj_flujo_aten, nObj*sizeof(double));
    cudaMemcpy(obj_flujo_aten, objetos.flujo_aten, nObj*sizeof(double), cudaMemcpyHostToDevice);
    delete[] objetos.flujo_aten;

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    // Declaraciones previas
    vector<int> conteoEventos(npix);
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas, 0.0); //voy a ver si tiene sentido promediar los TSs

    // Calculo la señal de los objetos para todos los thetas y luego recorro alpha (no es facil mandar todo de una ya que ocupa mucha memoria)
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
    // ofstream archivoSenal("test_" + modelo + "_senal.txt");
    // double thetaAGuardar = 15.0;
    // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
    // for(int i = npix*(idxThetaAGuardar-1); i < npix*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
    // archivoSenal.close();
    // cout << "Señal con theta=" << thetaAGuardar << " guardada en test_" + modelo + "_senal.txt" << endl;

    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    ofstream resultadosMuestras("Resultados/test2.dat");
    for(int n = 0; n < nMuestras; n++){
        if(n%(nMuestras/5) == 0){
            cout << "Muestra " << n << " de " << nMuestras << endl;
            cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
        }
        vector<RCDet> &muestra = muestras[n];
        npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        fill(conteoEventos.begin(), conteoEventos.end(), 0);
        for(size_t i = 0; i < conteoEventos.size(); i++){
            if(conteoEventos[i] != 0){
                cerr << "Error en conteoEventos" << endl;
                exit(1);
            }
        }
        pixelesDatos.clear();
        for(int i = 0; i < muestra.size(); i++){
            coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            if(pix < 0 || pix >= npix){
                cerr << "Error: pixel fuera de rango: " << pix << endl;
                cout << "pos (ang1, ang2) = (" << pos.ang1 << ", " << pos.ang2 << ")" << endl;
                exit(1);
            }
            conteoEventos[pix]++;
            if(conteoEventos[pix] == 1){
                npixDatos++;
                pixelesDatos.push_back(pix);
            }
        }
        cudaMemcpy(conteoEventos_d, conteoEventos.data(), npix*sizeof(int), cudaMemcpyHostToDevice);
        CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

        thrust::fill(TSs.begin(), TSs.end(), 0.0);
        calcularTSs(npix, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                            normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d, pixelesDatos_d, TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
        resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
        // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
        thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());

        //chequeo
        if(std::isinf(tsmax) || std::isnan(tsmax)){
            cerr << "TSmax es infinito o NaN en la muestra " << n << " (" << tsmax << ")" << endl;
            // for(int i = 0; i < muestra.size(); i++){
            //     cout << "Evento " << i << ": E = " << muestra[i].E << ", Z = " << muestra[i].Z << ", pos (ang1, ang2) = (" << muestra[i].posTierra.ang1 << ", " << muestra[i].posTierra.ang2 << ")" << endl;
            // }
            // ofstream archivoError("TS_error_muestra.dat");
            // archivoError << "theta alpha TS" << endl;
            // thrust::host_vector<double> TSs_h = TSs;
            // for(int i = 0; i < nThetas; i++){
            //     double theta = limtheta1 + i*steptheta;
            //     for(int j = 0; j < nAlphas; j++){
            //         double alpha = limalpha1 + j*stepalpha;
            //         archivoError << theta << " " << alpha << " " << TSs_h[j*nThetas + i] << endl;
            //     }
            // }
            // archivoError.close();
            for(int i = 0; i < conteoEventos.size(); i++){
                if(conteoEventos[i] > 0){
                    cout << conteoEventos[i] << " eventos en el pixel " << i << endl;
                }
            }
            exit(1);
        }
    }
    resultadosMuestras.close();

    cudaFree(pixelesDatos_d);

    ofstream archivoTSpromedio("Resultados/test2_promedio.dat");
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

    end = clock();
    double tiempo = double(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << tiempo << " segundos." << endl;
}

// para generacion de escenarios
void porRigidez(){
    clock_t start, end;
    start = clock();

    string modelo = "SwiftBAT105_AGN"; // 2mass_hyperleda | fermi_lat_agn | sbg | swift_bat_agn

    //Cargo las abundancias para la parte ISO
    Abundancias abundanciasISO;
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasISO);

    //Cargo la parte del catalogo
    Abundancias abundanciasCatalogo;
    cargarAbundancias("Escenarios/Abundancias/" + modelo + "/sc2.dat", abundanciasCatalogo);

    RayosCosmicos evsAuger = cargarDatosAuger("../../Datos/datos2022_38EeV.dat", 38.0, "eq", "gal", "deg", true);

    // Precargo posiciones del modelo
    string archivoModelo = "Modelos/" + modelo + "/swift_bat_agn";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int nAuger = evsAuger.n;
    float alpha = 0.084;
    int nCatalogo= (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;

    vector<float> energiasAuger(nAuger);
    for(int i = 0; i < nAuger; i++) energiasAuger[i] = evsAuger.E[i];

    // genero las muestras
    int nMuestras = 900;

    random_device rd;
    mt19937 gen(rd());

    clock_t start_m, end_m;
    start_m = clock();
    vector<vector<RCDet>> muestras(nMuestras, vector<RCDet>(nAuger));
    // vector<int> conteoPorObjeto(nObj, 0);
    normal_distribution<> gaussiana(0, 20.0*M_PI/180.0);
    uniform_real_distribution<> rand01(0.0, 1.0);
    for(int n = 0; n < nMuestras; n++){
        shuffle(energiasAuger.begin(), energiasAuger.end(), gen);
        vector<RCDet> &muestra = muestras[n];
        float E;
        int Z;
        coordEsf pos;
        for (int i = 0; i < nIso; ++i){
            E = energiasAuger[i];
            Z = calcularZ(E, abundanciasISO, gen);
            pos = angsIsotropicos(gen);
            muestra[i] = {cambioDeCoordenadas(pos,"eq","gal"), E, Z};
        }
        for (int i = nIso; i < nAuger; ++i){
            E = energiasAuger[i];
            Z = calcularZ(E, abundanciasCatalogo, gen);
            // Posicion de Cen A en galacticas
            // Genero un angulo aleatorio con una gaussiana de sigma 10 grados alrededor de Cen A
            // float dtheta = gaussiana(gen);
            float dtheta = ang_a_rad(11.45)*20/(E/Z);
            // float dtheta = ang_a_rad(16.2);
            float dphi = 2*M_PI*rand01(gen);
            int idx_obj = objs_dist(gen);
            // conteoPorObjeto[idx_obj]++;
            // coordEsf posObj = objetos.pos[idx_obj]; // en galacticas
            coordEsf posObj = objetos.pos[2]; // Cen A
            coordEsf pos = {posObj.ang1 + dtheta*cos(dphi), posObj.ang2 + dtheta*sin(dphi)}; // me parece que es una aprox esta forma que funciona bien para angulos chicos, deberia chequear que no salga del rango tambien?
            // coordEsf pos = angsIsotropicos();
            if(pos.ang2 > M_PI/2) pos.ang2 = M_PI - pos.ang2;
            if(pos.ang2 < -M_PI/2) pos.ang2 = -M_PI - pos.ang2;
            if(pos.ang1 > 2*M_PI) pos.ang1 -= 2*M_PI;
            if(pos.ang1 < 0) pos.ang1 += 2*M_PI;
            muestra[i] = {pos, E, Z};
        }
        sort(muestra.begin(), muestra.end(), [](const RCDet &a, const RCDet &b) {
            return a.E/a.Z > b.E/b.Z; //ordeno por rigidez
        });
    }
    end_m = clock();
    double tiempo_m = double(end_m - start_m) / CLOCKS_PER_SEC;
    cout << "Tiempo de creacion de muestras: " << tiempo_m << " segundos." << endl;

    // float flujoTotal = 0.0;
    // for(int i = 0; i < nObj; i++) flujoTotal += objetos.flujo_aten[i];
    // for(int i = 0; i < nObj; i++){
    //     cout << "Objeto " << i << ": " << conteoPorObjeto[i] << "(" << (100.0*conteoPorObjeto[i])/(nMuestras*nCatalogo) << "%)" << "(" << objetos.flujo_aten[i]/flujoTotal*100.0 << "%)" << endl;
    // }
    // return;

    Mapa exposicion = obtenerMapa(NSIDE);
    for(int i = 0; i < exposicion.npix; i++){
        // coordEsf pixPos = exposicion.pixeles[i];
        // exposicion.valores[i] = expoAugerTotal(cambioDeCoordenadas(pixPos,"gal","eq").ang2, true);
    }
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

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

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    // Declaraciones previas
    vector<int> conteoEventos(npix);
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    vector<float> percentiles = {90.0};
    vector<string> archivosPorRigidez = {
        // "Modelos/" + modelo + "/HECF2023.dat"
        "Modelos/" + modelo + "/porRigidez/HECF2023_90.00R.dat"
    };

    double *obj_flujo_aten;
    cudaMalloc((void**)&obj_flujo_aten, nObj*sizeof(double));
    thrust::device_vector<double> s_por_pix(npix*nThetas);
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());
    // vector<thrust::device_vector<double>> s_por_pix_por_perc;
    // vector<thrust::device_vector<double>> normas_por_perc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        //Cargo el modelo correspondiente al percentil
        Objetos objetos2 = cargarModelo(archivosPorRigidez[p], "eq", "gal", "deg"); //podria aprovechar aca y solo cambiar el flujo y no cargar todo de nuevo

        cudaMemcpy(obj_flujo_aten, objetos2.flujo_aten, objetos2.n*sizeof(double), cudaMemcpyHostToDevice);
        delete[] objetos2.flujo_aten;
        delete[] objetos2.pos; //aca va a ser mejor crear una funcion que solo actualice los pesos directamente
        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((npix + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, npix, pixeles_d, exposicion_d, nObj, obj_pos, obj_flujo_aten, s_por_pix_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / npix;});
        thrust::reduce_by_key(keys_aux, keys_aux + npix*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
        end_s = clock();
        double tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
        cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
        // s_por_pix_por_perc.push_back(s_por_pix);
        // normas_por_perc.push_back(normas);

        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal("Resultados/porRigidez/" + to_string(percentiles[p]) + "R_test2_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = npix*(idxThetaAGuardar-1); i < npix*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();
        // cout << "Señal con theta=" << thetaAGuardar << " guardada en " << to_string(percentiles[p]) + "R_test2_" + modelo + "_senal.txt" << endl;

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
        ofstream resultadosMuestras("Resultados/porRigidez/" + to_string(percentiles[p]) + "R_sc2_CenA.dat", ios::app);
        int nEv = nAuger*(1-percentiles[p]/100.0);
        cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
        for(int n = 0; n < nMuestras; n++){
            // gen.seed(seedInicial | n); // otra forma de asegurarse la misma muestra
            if(n%(nMuestras/5) == 0){
                cout << "Muestra " << n << " de " << nMuestras << endl;
                cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
            }
            vector<RCDet> &muestra = muestras[n];
            // resultTS resultado = calcularTS(muestra, npix, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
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
            cudaMemcpy(conteoEventos_d, conteoEventos.data(), npix*sizeof(int), cudaMemcpyHostToDevice);
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            thrust::fill(TSs.begin(), TSs.end(), 0.0);
            calcularTSs(npix, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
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
        ofstream archivoTSpromedio("Resultados/porRigidez/" + to_string(percentiles[p]) + "R_sc2_CenA_promedio.dat");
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

    end = clock();
    double tiempo = double(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << tiempo << " segundos." << endl;
}

__global__ void calcularSenalObjetos(double theta, int npix, coordEsf *pixeles, double *w, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    if(pix >= npix) return;
    theta *= M_PI/180.0; // Convertir a radianes
    for(int i = 0; i < nObj; i++) s[pix] += w[pix]*obj_flujo_aten[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta))));
}

void obtenerMapasDeSenal(vector<string> nombresArchivoModelo, double theta, vector<string> guardarEn, bool conExposure){
    fstream archivoExpo("Resultados/expoAuger.dat", ios::in | ios::out);
    Mapa exposicion = obtenerMapa(NSIDE);
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    if(!archivoExpo.is_open() and conExposure){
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
    }else if(conExposure){
        cout << "Cargando exposicion desde archivo..." << endl;
        for(int i = 0; i < npix; i++) archivoExpo >> exposicion.valores[i];
    }
    else{
        cout << "No se usa exposicion." << endl;
        for(int i = 0; i < npix; i++) exposicion.valores[i] = 1.0;
    }
    archivoExpo.close();

    coordEsf *pixeles_d;
    CUDA_CALL(cudaMalloc((void**)&pixeles_d, npix*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(pixeles_d, exposicion.pixeles, npix*sizeof(coordEsf), cudaMemcpyHostToDevice));
    double *exposicion_d;
    cudaMalloc((void**)&exposicion_d, npix*sizeof(double));
    cudaMemcpy(exposicion_d, exposicion.valores, npix*sizeof(double), cudaMemcpyHostToDevice);
    delete[] exposicion.pixeles; 
    delete[] exposicion.valores;

    thrust::device_vector<double> s_por_pix(npix);
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    for (size_t i = 0; i < nombresArchivoModelo.size(); i++) {
        Objetos objetos = cargarModelo(nombresArchivoModelo[i], "eq", "gal", "deg");

        int nObj = objetos.n;
        cout << "Calculando señal para modelo: " << nombresArchivoModelo[i] << " con " << nObj << " objetos." <<  endl;
        coordEsf *obj_pos;
        cudaMalloc((void**)&obj_pos, nObj*sizeof(coordEsf));
        cudaMemcpy(obj_pos, objetos.pos, nObj*sizeof(coordEsf), cudaMemcpyHostToDevice);
        delete[] objetos.pos;
        double *obj_flujo_aten;
        cudaMalloc((void**)&obj_flujo_aten, nObj*sizeof(double));
        cudaMemcpy(obj_flujo_aten, objetos.flujo_aten, nObj*sizeof(double), cudaMemcpyHostToDevice);
        delete[] objetos.flujo_aten;

        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);

        calcularSenalObjetos<<<(npix + NUMTHREADS - 1) / NUMTHREADS, NUMTHREADS>>>(theta, npix, pixeles_d, exposicion_d, nObj, obj_pos, obj_flujo_aten, s_por_pix_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 

        thrust::host_vector<double> s_por_pix_h = s_por_pix;
        ofstream archivoSenal(guardarEn[i]);
        double thetaAGuardar = theta;
        for(int j = 0; j < npix; j++) archivoSenal << s_por_pix_h[j] << endl;
        archivoSenal.close();
        cout << "Señal con theta=" << thetaAGuardar << " guardada en " << guardarEn[i] << endl;
    }
}

struct RCDet2{
    coordEsf posTierra;
    float E;
    int Z;
    double Xmax;
    string fuente;
};

const double xref = 742.0, l = 22.3;
double pseudoRigidez(double E, double Xmax19){
    return E*(2*exp((Xmax19-xref)/l));
}
const double D10 = 58.0;
double Xmax_a_Xmax19(double E, double Xmax){
    return Xmax - D10*log10(E/10.0);
}

int Lc = 1; //longitud de coherencia del campo intergalactico
void interaccionInterGalactica(RCDet2 &RC, mt19937 &gen, float delta = 2.3){
    uniform_real_distribution<float> dist(0.0, 1.0);
    float r1 = dist(gen);
    //sigma que tiene en cuenta la res angular del Auger + una mangitud por deflexion
    // float sigma = 2.3*40/(RC.E/RC.Z)*sqrt(Lc);
    float sigma = delta*40/(RC.E/RC.Z)*sqrt(Lc);
    // float sigma = 2.3*40/6;
    float err = sigma/1.51*sqrt(-2*log(r1)); //1.51 es el factor de correccion por la deflexion
    err *= M_PI/180; //lo paso a radianes
    float r2 = dist(gen);
    float erA = 2*M_PI*r2;
    //como estos errores estan en el plano tangente, los convierto a celestes
    err = M_PI/2 - err;
    float ang2 = RC.posTierra.ang2 , ang1 = RC.posTierra.ang1; //angulos originales
    float rdeb = asin(sin(ang2)*sin(err)-cos(ang2)*cos(err)*cos(erA));
    float cosra = (cos(ang2)*sin(err)+sin(ang2)*cos(err)*cos(erA))/cos(rdeb);
    float sinra = -cos(err)*sin(erA)/cos(rdeb);
    float ra = atan2(sinra,cosra);
    RC.posTierra.ang2 = rdeb , RC.posTierra.ang1 += ra; //angulos finales
    if(RC.posTierra.ang1 < 0) RC.posTierra.ang1 += 2*M_PI;
    if(RC.posTierra.ang1 > 2*M_PI) RC.posTierra.ang1 -= 2*M_PI;
}

float anguloEntreDosPuntos(coordEsf &p1, coordEsf &p2){
    float cos_d = sin(p1.ang2) * sin(p2.ang2) + cos(p1.ang2) * cos(p2.ang2) * cos(p1.ang1 - p2.ang1);
    if(cos_d > 1) cos_d = 1;
    else if(cos_d < -1) cos_d = -1;
    return acos(cos_d);
}

// DEFINITIVO

const vector<string> escenarios = {"CF2023", "sc1", "sc2"};
const vector<double> deltas = {4.5, 7.0, 12.0};

void probandoDistintasResol(string modelo, int idxEscenario_, int X_, int X_res_){
    clock_t start;
    start = clock();

    unsigned long seed = 30; //0 para aleatorio

    int idxEscenario = idxEscenario_; // 0: CF2023 | 1: sc1 | 2: sc2

    string escenario = escenarios[idxEscenario];

    string parametros = "scLiviano"; // para la atenuacion

    float delta = deltas[idxEscenario]; // magnitud de la deflexion | CF2023: 4.5, sc1: 7.0, sc2: 12.0

    //Cargo las abundancias para la parte ISO
    Abundancias abundanciasISO;
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasISO);
    
    //Cargo la parte del catalogo
    Abundancias abundanciasCatalogo;
    // cargarAbundancias("Escenarios/Abundancias/" + modelo + "/" + escenario + ".dat", abundanciasCatalogo);
    if(idxEscenario == 0) cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasCatalogo);
    else cargarAbundancias("Escenarios/Abundancias/CenA/" + escenario + ".dat", abundanciasCatalogo);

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

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/distintaResol_scLiviano/" + subCarpeta + "/";
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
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

void incluyendoSinInfo(string modelo, int idxEscenario_, int X_){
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

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/incluyendoSinInfo/" + subCarpeta + "/";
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
    double *n_H0_evDesc = new double[NPIX];
    double *n_H0_evNoDesc = new double[NPIX];
    double normaH0;
    double *n_H0_d_evDesc;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d_evDesc, NPIX*sizeof(double)));;
    double *n_H0_d_evNoDesc;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d_evNoDesc, NPIX*sizeof(double)));;

    float fDesc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = nAugerConXmax*(1.0-fDesc);

        for(int pix = 0; pix < NPIX; pix++){
            exposicion_evDesc[pix] = expoVert[pix]/expoVertTotal*(nVertSinXmax + nVertConXmax*fDesc) + expoInc[pix]/expoIncTotal*(nIncSinXmax + nIncConXmax*fDesc);
            exposicion_evNoDesc[pix] = expoVert[pix]/expoVertTotal*(nVertConXmax*(1.0-fDesc)) + expoInc[pix]/expoIncTotal*(nIncConXmax*(1.0-fDesc));
        }
        CUDA_CALL(cudaMemcpy(expo_evDesc, exposicion_evDesc.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(expo_evNoDesc, exposicion_evNoDesc.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
        // actualizo las hipotesis nulas
        normaH0 = sumar(exposicion_evDesc.data(), NPIX);
        for(int pix = 0; pix < NPIX; pix++) n_H0_evDesc[pix] = exposicion_evDesc[pix]/normaH0;
        normaH0 = sumar(exposicion_evNoDesc.data(), NPIX);
        for(int pix = 0; pix < NPIX; pix++) n_H0_evNoDesc[pix] = exposicion_evNoDesc[pix]/normaH0;
        CUDA_CALL(cudaMemcpy(n_H0_d_evDesc, n_H0_evDesc, NPIX*sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(n_H0_d_evNoDesc, n_H0_evNoDesc, NPIX*sizeof(double), cudaMemcpyHostToDevice));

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
            for(int i = 0; i < nAuger-nEv; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos_evDesc[pix]++;
                if(conteoEventos_evDesc[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            for(int i = nAuger-nEv; i < nAuger; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos_evNoDesc[pix]++;
                if(conteoEventos_evNoDesc[pix] + conteoEventos_evDesc[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            cudaMemcpy(conteoEventos_evDesc_d, conteoEventos_evDesc.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(conteoEventos_evNoDesc_d, conteoEventos_evNoDesc.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice);
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            thrust::fill(TSs.begin(), TSs.end(), 0.0);
            calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                n_H0_d_evDesc, n_H0_d_evNoDesc,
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

void incluyendoSinInfo2(string modelo, int idxEscenario_, int X_){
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

    // int nVertAuger = nVertConXmax + nVertSinXmax, nIncAuger = nIncConXmax + nIncSinXmax;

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
    vector<double> exposicion_conXmax(NPIX);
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
        thrust::fill(s_por_theta_y_pix.begin(), s_por_theta_y_pix.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos2<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_conXmax, expo_sinXmax, nObj, obj_pos, flujo_conXmax, flujo_sinXmax, s_por_theta_y_pix_ptr);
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

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/incluyendoSinInfo2_2/" + subCarpeta + "/";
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

    // int nVertAuger = nVertConXmax + nVertSinXmax, nIncAuger = nIncConXmax + nIncSinXmax;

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
    for(int pix = 0; pix < NPIX; pix++) exposicion[pix] = expoVert[pix] + expoInc[pix];
    double *expo;
    CUDA_CALL(cudaMalloc((void**)&expo, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expo, exposicion.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    vector<double> atenuacion(nObj);
    for(int i = 0; i < nObj; i++) atenuacion[i] = objetos.flujo_aten[i];
    double *flujo;
    CUDA_CALL(cudaMalloc((void**)&flujo, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo, atenuacion.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));

    thrust::fill(s_por_theta_y_pix.begin(), s_por_theta_y_pix.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo, nObj, obj_pos, flujo, s_por_theta_y_pix_ptr);
    CUDA_CALL(cudaDeviceSynchronize());
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix.begin(), thrust::make_discard_iterator(), normas.begin());

    double *n_H0 = new double[NPIX];
    for(int pix = 0; pix < NPIX; pix++) n_H0[pix] = exposicion[pix];
    double normaH0 = sumar(n_H0, NPIX);
    for(int pix = 0; pix < NPIX; pix++) n_H0[pix] /= normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    // primero para 0% descarte
    vector<double> thetas0(nMuestras), alphas0(nMuestras);

    cout << "Calculando para percentil 0.0 de la rigidez..." << endl;
    float fDesc = 0.0;
    int nEv = nAuger;

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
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
                                            TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
        resultadosMuestras << thetamax << " " << alphamax << " " << tsmax << endl;
        // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
        thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());

        thetas0[n] = thetamax;
        alphas0[n] = alphamax;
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

    s_por_theta_y_pix.clear();
    normas.clear();
    CUDA_CALL(cudaFree(expo));
    CUDA_CALL(cudaFree(flujo));

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    thrust::device_vector<double> s_por_theta_y_pix_sinXmax(nThetas*NPIX); // Vector para almacenar s por theta y pixel
    thrust::device_vector<double> s_por_theta_y_pix_conXmax(nThetas*NPIX); // Vector para almacenar s por theta y pixel
    thrust::device_vector<double> normas_sinXmax(nThetas); // Vector para almacenar las normas de s+
    thrust::device_vector<double> normas_conXmax(nThetas); // Vector para almacenar las normas de s+
    double *s_por_theta_y_pix_ptr_sinXmax = thrust::raw_pointer_cast(s_por_theta_y_pix_sinXmax.data());
    double *s_por_theta_y_pix_ptr_conXmax = thrust::raw_pointer_cast(s_por_theta_y_pix_conXmax.data());
    double *normas_ptr_sinXmax = thrust::raw_pointer_cast(normas_sinXmax.data());
    double *normas_ptr_conXmax = thrust::raw_pointer_cast(normas_conXmax.data());

    vector<double> exposicion_sinXmax(NPIX);
    vector<double> exposicion_conXmax(NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicion_sinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double *expo_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_sinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expo_sinXmax, exposicion_sinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    double *expo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_conXmax, NPIX*sizeof(double)));
    vector<double> atenuacion_sinXmax(nObj);
    vector<double> atenuacion_conXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacion_sinXmax[i] = objetos.flujo_aten[i]; // se fija
    double *flujo_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujo_sinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo_sinXmax, atenuacion_sinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    double *flujo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&flujo_conXmax, nObj*sizeof(double)));

    thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_sinXmax, nObj, obj_pos, flujo_sinXmax, s_por_theta_y_pix_ptr_sinXmax);
    CUDA_CALL(cudaDeviceSynchronize());
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), normas_sinXmax.begin());

    double fSinXmax, fConXmax;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = nAugerSinXmax + nAugerConXmax*(1.0-fDesc);
        fSinXmax = 1.0*nAugerSinXmax/nEv;
        fConXmax = 1.0*nAugerConXmax*(1.0-fDesc)/nEv;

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
        thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_conXmax, nObj, obj_pos, flujo_conXmax, s_por_theta_y_pix_ptr_conXmax);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), normas_conXmax.begin());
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
            calcularTSs2_2(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                normas_ptr_conXmax, normas_ptr_sinXmax,
                                                s_por_theta_y_pix_ptr_conXmax, s_por_theta_y_pix_ptr_sinXmax,
                                                n_H0_d, conteoEventos_d, pixelesDatos_d,
                                                thetas0[n],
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

void alrededorDeCenA(string modelo, int idxEscenario_, int X_, int X_res_){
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
    if(idxEscenario == 0) cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasCatalogo);
    else cargarAbundancias("Escenarios/Abundancias/CenA/" + escenario + ".dat", abundanciasCatalogo);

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

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/alrededorDeCenA/" + subCarpeta + "/";
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, false);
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
        vector<RCDet2> &muestra = muestras[n];
        pair<float,int> key;
        int idx_Xmax;
        for(int i = 0; i < nAuger; i++){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.posTierra = evsAuger[i].posTierra;
            double angulo = anguloEntreDosPuntos(muestra[i].posTierra, cenA_gal); 
            if(angulo < ang_a_rad(27.0)){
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
                rc.fuente = "Cen A";
                eventosPorPixel[ang2pix(rc.posTierra, true)]++;
                muestra[i] = rc;
            }
            else{
                rc.Z = calcularZ(rc.E, abundanciasISO, gen);
                if(X != 0 and evsAuger[i].Xmax == 0.0){
                    rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
                }else{
                    key = {rc.E,rc.Z};
                    // if(Xmaxs.find(key) == Xmaxs.end()) {
                    //     cerr << "Error: No se encontró Xmax para E=" << E << ", Z=" << Z << endl;
                    //     exit(1);
                    // }
                    idx_Xmax = rand01(gen)*nXmaxs;
                    rc.Xmax = Xmaxs[key][idx_Xmax];
                }
                eventosPorPixel[ang2pix(rc.posTierra, true)]++;
                rc.fuente = "iso";
                muestra[i] = rc;
            }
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

void incluyendoSinInfo2Pob(string modelo, int idxEscenario_, int X_){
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
    if(idxEscenario == 0) cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasCatalogo);
    else cargarAbundancias("Escenarios/Abundancias/CenA/" + escenario + ".dat", abundanciasCatalogo);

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

    string carpetaResultados = "Resultados/Definitivo/"+ modelo + "/incluyendoSinInfo2Pob/" + subCarpeta + "/";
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

    // Hasta aca comparten todo

    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    int *pixelesDatos_d;
    CUDA_CALL(cudaMalloc((void**)&pixelesDatos_d, nAuger*sizeof(int)));
    vector<int> pixelesDatos;
    pixelesDatos.reserve(nAuger);
    int npixDatos;

    // Declaraciones previas
    vector<int> conteoEventos_sinXmax(NPIX);
    vector<int> conteoEventos_conXmax(NPIX);
    int *conteoEventos_sinXmax_d;
    int *conteoEventos_conXmax_d;
    cudaMalloc((void**)&conteoEventos_sinXmax_d, NPIX*sizeof(int));
    cudaMalloc((void**)&conteoEventos_conXmax_d, NPIX*sizeof(int));

    thrust::device_vector<double> s_por_theta_y_pix_sinXmax(NPIX*nThetas);
    thrust::device_vector<double> s_por_theta_y_pix_conXmax(NPIX*nThetas);
    thrust::device_vector<double> normas_sinXmax(nThetas); // Vector para almacenar las normas de s+
    thrust::device_vector<double> normas_conXmax(nThetas); // Vector para almacenar las normas de s-
    double *s_por_theta_y_pix_sinXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_sinXmax.data());
    double *s_por_theta_y_pix_conXmax_ptr = thrust::raw_pointer_cast(s_por_theta_y_pix_conXmax.data());
    double *normas_sinXmax_ptr = thrust::raw_pointer_cast(normas_sinXmax.data());
    double *normas_conXmax_ptr = thrust::raw_pointer_cast(normas_conXmax.data());

    vector<float> percentiles = {0.0, 30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    //hipotesis nula
    vector<double> exposicion_sinXmax(NPIX);
    vector<double> exposicion_conXmax(NPIX);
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
    double *expo_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_sinXmax, NPIX*sizeof(double)));
    double *expo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_conXmax, NPIX*sizeof(double)));
    vector<double> atenuacion_sinXmax(nObj);
    vector<double> atenuacion_conXmax(nObj);
    for(int i = 0; i < nObj; i++) atenuacion_sinXmax[i] = objetos.flujo_aten[i]; // se fija
    double *flujo_sinXmax;
    double *flujo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&flujo_sinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMalloc((void**)&flujo_conXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo_sinXmax, atenuacion_sinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    double *n_H0_sinXmax = new double[NPIX], *n_H0_conXmax = new double[NPIX];
    double normaH0;
    double *n_H0_sinXmax_d, *n_H0_conXmax_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_sinXmax_d, NPIX*sizeof(double)));
    CUDA_CALL(cudaMalloc((void**)&n_H0_conXmax_d, NPIX*sizeof(double)));

    float fDesc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        fDesc = percentiles[p]/100.0;
        int nEv = nAugerConXmax*(1.0-fDesc);

        for(int pix = 0; pix < NPIX; pix++){
            exposicion_sinXmax[pix] = expoVert[pix]/expoVertTotal*(nVertSinXmax + fDesc*nVertConXmax)
                                    + expoInc[pix]/expoIncTotal*(nIncSinXmax + fDesc*nIncConXmax);
            exposicion_conXmax[pix] = expoVert[pix]/expoVertTotal*((1.0-fDesc)*nVertConXmax)
                                    + expoInc[pix]/expoIncTotal*((1.0-fDesc)*nIncConXmax);
        }
        CUDA_CALL(cudaMemcpy(expo_sinXmax, exposicion_sinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(expo_conXmax, exposicion_conXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));

        for(int pix = 0; pix < NPIX; pix++){
            n_H0_sinXmax[pix] = exposicion_sinXmax[pix];
            n_H0_conXmax[pix] = exposicion_conXmax[pix];
        }
        normaH0 = sumar(n_H0_sinXmax, NPIX);
        for(int pix = 0; pix < NPIX; pix++) n_H0_sinXmax[pix] = n_H0_sinXmax[pix]/normaH0;
        normaH0 = sumar(n_H0_conXmax, NPIX);
        for(int pix = 0; pix < NPIX; pix++) n_H0_conXmax[pix] = n_H0_conXmax[pix]/normaH0;
        CUDA_CALL(cudaMemcpy(n_H0_sinXmax_d, n_H0_sinXmax, NPIX*sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(n_H0_conXmax_d, n_H0_conXmax, NPIX*sizeof(double), cudaMemcpyHostToDevice));

        actualizarFlujos(objetos, archivosPorRigidez[p]);
        for(int i = 0; i < nObj; i++) atenuacion_conXmax[i] = objetos.flujo_aten[i];
        cudaMemcpy(flujo_conXmax, atenuacion_conXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice);

        // ofstream archivoNH0(carpetaResultados + to_string(percentiles[p]) + "pR_" + modelo + "_nH0.txt");
        // for(int i = 0; i < NPIX; i++) archivoNH0 << n_H0[i] << endl;
        // archivoNH0.close();

        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
        thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
        dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos2Pob<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, 
                                                NPIX, pixeles_d,
                                                nObj, obj_pos, 
                                                expo_sinXmax, expo_conXmax,
                                                flujo_sinXmax, flujo_conXmax,
                                                s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / NPIX;});
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), normas_sinXmax.begin());
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), normas_conXmax.begin());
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
            fill(conteoEventos_sinXmax.begin(), conteoEventos_sinXmax.end(), 0);
            fill(conteoEventos_conXmax.begin(), conteoEventos_conXmax.end(), 0);
            pixelesDatos.clear();
            for(int i = nAugerSinXmax + nAugerConXmax*fDesc; i < nAuger; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos_conXmax[pix]++;
                if(conteoEventos_conXmax[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            for(int i = 0; i < nAugerSinXmax; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos_sinXmax[pix]++;
                if(conteoEventos_conXmax[pix] + conteoEventos_sinXmax[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            cudaMemcpy(conteoEventos_sinXmax_d, conteoEventos_sinXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(conteoEventos_conXmax_d, conteoEventos_conXmax.data(), NPIX*sizeof(int), cudaMemcpyHostToDevice);
            CUDA_CALL(cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice));

            calcularTSs2Pob(NPIX, npixDatos, pixelesDatos_d, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                n_H0_sinXmax_d, n_H0_conXmax_d,
                                                s_por_theta_y_pix_sinXmax_ptr, s_por_theta_y_pix_conXmax_ptr,
                                                normas_sinXmax_ptr, normas_conXmax_ptr, 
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

void datosVSfdesc(string modelo, float Eth, int X_){
    clock_t start;
    start = clock();

    string parametros = "HECF2023"; // para la atenuacion

    // Precargo posiciones del modelo
    string archivoModelo = "Catalogos/" + modelo + ".dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    // discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int X = X_; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 1) subCarpeta = "Univ";
    if(X == 2) subCarpeta = "AixNet";
    if(X == 3) subCarpeta = "FD";

    ostringstream oss2;
    oss2 << fixed << setprecision(1) << Eth;
    string carpetaEth = oss2.str() + "EeV";
    vector<RayoCosmico> evsAuger;

    string carpetaResultados = "Resultados/"+ modelo + "/" + carpetaEth + "/" + subCarpeta + "/";
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    if(Eth < 38.0){
        cerr << "Error: Eth debe ser >= 38.0 EeV" << endl; //esto nomas porque los archivos estan arriba de 38, podria cambiarlo
        return;
    }
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", Eth, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", Eth, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", Eth, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", Eth, "eq", "gal", "deg", true, evsAuger, true);

    sort(evsAuger.begin(), evsAuger.end(), [](const RayoCosmico &a, const RayoCosmico &b){
        if (a.Xmax == 0.0 && b.Xmax != 0.0) return true;   // a primero
        if (a.Xmax != 0.0 && b.Xmax == 0.0) return false;  // b primero
        if (a.Xmax == 0.0 && b.Xmax == 0.0) return false;  // no reordenar entre ceros            
        return pseudoRigidez(a.E, Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E, Xmax_a_Xmax19(b.E,b.Xmax)); //ordeno por pseudo-rigidez
    });

    int nAuger = evsAuger.size();

    int nAugerConXmax = 0, nVertConXmax = 0, nIncConXmax = 0;
    int nAugerSinXmax = 0, nVertSinXmax = 0, nIncSinXmax = 0;
    for(const auto& ev : evsAuger){
        if(X != 0 && ev.Xmax == 0.0){
            nAugerSinXmax++;
            if(ev.th <= ang_a_rad(60.0)) nVertSinXmax++;
            else nIncSinXmax++;
            continue; //si no estoy generando Solo Gumbel y no tiene info de Xmax no la uso
        }
        nAugerConXmax++;
        if(ev.th <= ang_a_rad(60.0)) nVertConXmax++;
        else nIncConXmax++;
    }
    cout << "Eventos con Xmax: " << nAugerConXmax << " (Vert: " << nVertConXmax << ", Inc: " << nIncConXmax << ")" << endl;
    cout << "Eventos sin Xmax: " << nAugerSinXmax << " (Vert: " << nVertSinXmax << ", Inc: " << nIncSinXmax << ")" << endl;

    int nVertAuger = nVertConXmax + nVertSinXmax;
    int nIncAuger = nIncConXmax + nIncSinXmax;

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
    CUDA_CALL(cudaMemcpy(expo, exposicion.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    vector<double> atenuacion(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/" + carpetaEth + "/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacion[i] = objetos.flujo_aten[i];
    double *flujo;
    CUDA_CALL(cudaMalloc((void**)&flujo, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo, atenuacion.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));

    thrust::fill(s_por_theta_y_pix.begin(), s_por_theta_y_pix.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo, nObj, obj_pos, flujo, s_por_theta_y_pix_ptr);
    CUDA_CALL(cudaDeviceSynchronize());
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix.begin(), thrust::make_discard_iterator(), normas.begin());

    double *n_H0 = new double[NPIX];
    for(int pix = 0; pix < NPIX; pix++) n_H0[pix] = exposicion[pix];
    double normaH0 = sumar(n_H0, NPIX);
    for(int pix = 0; pix < NPIX; pix++) n_H0[pix] /= normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    // primero para 0% descarte
    double theta0;

    cout << "Calculando para percentil 0.0 de la rigidez..." << endl;
    float fDesc = 0.0;
    int nEv = nAuger;

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
    string nombreResultado = oss.str() + "pR";
    ofstream resultados(carpetaResultados + nombreResultado + ".dat"); // ios::app
    cout << "Usando los primeros " << nEv << " eventos." << endl;
    npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
    fill(conteoEventos.begin(), conteoEventos.end(), 0);
    pixelesDatos.clear();
    for(int i = 0; i < nEv; i++){
        coordEsf pos = evsAuger[i].posTierra; // estas coordenadas estan en galacticas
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
                                        TSs);
    auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
    int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
    double tsmax = *max_iter; // Valor del máximo en el bloque
    double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
    double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
    resultados << thetamax << " " << alphamax << " " << tsmax << endl;
    // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
    thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());

    theta0 = thetamax;

    resultados.close();

    ofstream archivoTSpromedio(carpetaResultados + nombreResultado + "_promedio.dat");
    thrust::host_vector<double> TSs_promedio_h = TSs_promedio;
    archivoTSpromedio << "theta alpha TS" << endl;
    for(int i = 0; i < nThetas; i++){
        double theta = limtheta1 + i*steptheta;
        for(int j = 0; j < nAlphas; j++){
            double alpha = limalpha1 + j*stepalpha;
            archivoTSpromedio << theta << " " << alpha << " " << TSs_promedio_h[j*nThetas + i] << endl;
        }
    }
    archivoTSpromedio.close();

    s_por_theta_y_pix.clear();
    normas.clear();
    CUDA_CALL(cudaFree(expo));
    CUDA_CALL(cudaFree(flujo));

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/" + carpetaEth + "/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/" + carpetaEth + "/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/" + carpetaEth + "/" + parametros + "_90.00R.dat"
    };

    thrust::device_vector<double> s_por_theta_y_pix_sinXmax(nThetas*NPIX); // Vector para almacenar s por theta y pixel
    thrust::device_vector<double> s_por_theta_y_pix_conXmax(nThetas*NPIX); // Vector para almacenar s por theta y pixel
    thrust::device_vector<double> normas_sinXmax(nThetas); // Vector para almacenar las normas de s+
    thrust::device_vector<double> normas_conXmax(nThetas); // Vector para almacenar las normas de s+
    double *s_por_theta_y_pix_ptr_sinXmax = thrust::raw_pointer_cast(s_por_theta_y_pix_sinXmax.data());
    double *s_por_theta_y_pix_ptr_conXmax = thrust::raw_pointer_cast(s_por_theta_y_pix_conXmax.data());
    double *normas_ptr_sinXmax = thrust::raw_pointer_cast(normas_sinXmax.data());
    double *normas_ptr_conXmax = thrust::raw_pointer_cast(normas_conXmax.data());

    vector<double> exposicion_sinXmax(NPIX);
    vector<double> exposicion_conXmax(NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicion_sinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double *expo_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_sinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expo_sinXmax, exposicion_sinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    double *expo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_conXmax, NPIX*sizeof(double)));
    vector<double> atenuacion_sinXmax(nObj);
    vector<double> atenuacion_conXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacion_sinXmax[i] = objetos.flujo_aten[i]; // se fija
    double *flujo_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujo_sinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo_sinXmax, atenuacion_sinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    double *flujo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&flujo_conXmax, nObj*sizeof(double)));

    thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_sinXmax, nObj, obj_pos, flujo_sinXmax, s_por_theta_y_pix_ptr_sinXmax);
    CUDA_CALL(cudaDeviceSynchronize());
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), normas_sinXmax.begin());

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
        thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_conXmax, nObj, obj_pos, flujo_conXmax, s_por_theta_y_pix_ptr_conXmax);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), normas_conXmax.begin());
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
        ofstream resultados(carpetaResultados + nombreResultado + ".dat"); // ios::app
        cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
        npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        fill(conteoEventos.begin(), conteoEventos.end(), 0);
        pixelesDatos.clear();
        for(int i = 0; i < nEv; i++){
            coordEsf pos = evsAuger[i].posTierra; // estas coordenadas estan en galacticas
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
        calcularTSs2_2(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                            normas_ptr_conXmax, normas_ptr_sinXmax,
                                            s_por_theta_y_pix_ptr_conXmax, s_por_theta_y_pix_ptr_sinXmax,
                                            n_H0_d, conteoEventos_d, pixelesDatos_d,
                                            theta0,
                                            TSs);
        auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
        int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
        double tsmax = *max_iter; // Valor del máximo en el bloque
        double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
        double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
        resultados << thetamax << " " << alphamax << " " << tsmax << endl;
        // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
        thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());
        resultados.close();
        ofstream archivoTSpromedio(carpetaResultados + nombreResultado + "_promedio.dat");
        thrust::host_vector<double> TSs_promedio_h = TSs_promedio;
        archivoTSpromedio << "theta alpha TS" << endl;
        for(int i = 0; i < nThetas; i++){
            double theta = limtheta1 + i*steptheta;
            for(int j = 0; j < nAlphas; j++){
                double alpha = limalpha1 + j*stepalpha;
                archivoTSpromedio << theta << " " << alpha << " " << TSs_promedio_h[j*nThetas + i] << endl;
            }
        }
        archivoTSpromedio.close();
    }
}
void datosVSfdesc_random(string modelo, int X_, int nRandom){
    clock_t start;
    start = clock();

    string parametros = "HECF2023"; // para la atenuacion

    // Precargo posiciones del modelo
    string archivoModelo = "Catalogos/" + modelo + ".dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    // discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    int X = X_; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 1) subCarpeta = "Univ";
    if(X == 2) subCarpeta = "AixNet";
    if(X == 3) subCarpeta = "FD";

    string carpetaResultados = "Resultados/"+ modelo + "/datos_random/" + subCarpeta + "/";
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);

    sort(evsAuger.begin(), evsAuger.end(), [](const RayoCosmico &a, const RayoCosmico &b){
        if (a.Xmax == 0.0 && b.Xmax != 0.0) return true;   // a primero
        if (a.Xmax != 0.0 && b.Xmax == 0.0) return false;  // b primero
        if (a.Xmax == 0.0 && b.Xmax == 0.0) return false;  // no reordenar entre ceros            
        return pseudoRigidez(a.E, Xmax_a_Xmax19(a.E,a.Xmax)) > pseudoRigidez(b.E, Xmax_a_Xmax19(b.E,b.Xmax)); //ordeno por pseudo-rigidez
    });

    int nAuger = evsAuger.size();

    int nAugerConXmax = 0, nVertConXmax = 0, nIncConXmax = 0;
    int nAugerSinXmax = 0, nVertSinXmax = 0, nIncSinXmax = 0;
    for(const auto& ev : evsAuger){
        if(X != 0 && ev.Xmax == 0.0){
            nAugerSinXmax++;
            if(ev.th <= ang_a_rad(60.0)) nVertSinXmax++;
            else nIncSinXmax++;
            continue; //si no estoy generando Solo Gumbel y no tiene info de Xmax no la uso
        }
        nAugerConXmax++;
        if(ev.th <= ang_a_rad(60.0)) nVertConXmax++;
        else nIncConXmax++;
    }
    cout << "Eventos con Xmax: " << nAugerConXmax << " (Vert: " << nVertConXmax << ", Inc: " << nIncConXmax << ")" << endl;
    cout << "Eventos sin Xmax: " << nAugerSinXmax << " (Vert: " << nVertSinXmax << ", Inc: " << nIncSinXmax << ")" << endl;

    int nVertAuger = nVertConXmax + nVertSinXmax;
    int nIncAuger = nIncConXmax + nIncSinXmax;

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
    CUDA_CALL(cudaMemcpy(expo, exposicion.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    vector<double> atenuacion(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacion[i] = objetos.flujo_aten[i];
    double *flujo;
    CUDA_CALL(cudaMalloc((void**)&flujo, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo, atenuacion.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));

    thrust::fill(s_por_theta_y_pix.begin(), s_por_theta_y_pix.end(), 0.0);
    dim3 gridSize((NPIX + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo, nObj, obj_pos, flujo, s_por_theta_y_pix_ptr);
    CUDA_CALL(cudaDeviceSynchronize());
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / NPIX;});
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix.begin(), thrust::make_discard_iterator(), normas.begin());

    double *n_H0 = new double[NPIX];
    for(int pix = 0; pix < NPIX; pix++) n_H0[pix] = exposicion[pix];
    double normaH0 = sumar(n_H0, NPIX);
    for(int pix = 0; pix < NPIX; pix++) n_H0[pix] /= normaH0;
    double *n_H0_d;
    CUDA_CALL(cudaMalloc((void**)&n_H0_d, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(n_H0_d, n_H0, NPIX*sizeof(double), cudaMemcpyHostToDevice));

    // primero para 0% descarte
    double theta0;

    cout << "Calculando para percentil 0.0 de la rigidez..." << endl;
    float fDesc = 0.0;
    int nEv = nAuger;

    thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
    ostringstream oss;
    oss << fixed << setprecision(1) << 0.0;
    string nombreResultado = oss.str() + "pR";
    ofstream resultados(carpetaResultados + nombreResultado + ".dat"); // ios::app
    cout << "Usando los primeros " << nEv << " eventos." << endl;
    npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
    fill(conteoEventos.begin(), conteoEventos.end(), 0);
    pixelesDatos.clear();
    for(int i = 0; i < nEv; i++){
        coordEsf pos = evsAuger[i].posTierra; // estas coordenadas estan en galacticas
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
                                        TSs);
    auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
    int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
    double tsmax = *max_iter; // Valor del máximo en el bloque
    double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
    double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
    resultados << thetamax << " " << alphamax << " " << tsmax << endl;
    // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
    thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());

    theta0 = thetamax;

    resultados.close();

    ofstream archivoTSpromedio(carpetaResultados + nombreResultado + "_promedio.dat");
    thrust::host_vector<double> TSs_promedio_h = TSs_promedio;
    archivoTSpromedio << "theta alpha TS" << endl;
    for(int i = 0; i < nThetas; i++){
        double theta = limtheta1 + i*steptheta;
        for(int j = 0; j < nAlphas; j++){
            double alpha = limalpha1 + j*stepalpha;
            archivoTSpromedio << theta << " " << alpha << " " << TSs_promedio_h[j*nThetas + i] << endl;
        }
    }
    archivoTSpromedio.close();

    s_por_theta_y_pix.clear();
    normas.clear();
    CUDA_CALL(cudaFree(expo));
    CUDA_CALL(cudaFree(flujo));

    vector<float> percentiles = {30.0, 60.0, 90.0};
    vector<string> archivosPorRigidez = {
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + "_90.00R.dat"
    };

    thrust::device_vector<double> s_por_theta_y_pix_sinXmax(nThetas*NPIX); // Vector para almacenar s por theta y pixel
    thrust::device_vector<double> s_por_theta_y_pix_conXmax(nThetas*NPIX); // Vector para almacenar s por theta y pixel
    thrust::device_vector<double> normas_sinXmax(nThetas); // Vector para almacenar las normas de s+
    thrust::device_vector<double> normas_conXmax(nThetas); // Vector para almacenar las normas de s+
    double *s_por_theta_y_pix_ptr_sinXmax = thrust::raw_pointer_cast(s_por_theta_y_pix_sinXmax.data());
    double *s_por_theta_y_pix_ptr_conXmax = thrust::raw_pointer_cast(s_por_theta_y_pix_conXmax.data());
    double *normas_ptr_sinXmax = thrust::raw_pointer_cast(normas_sinXmax.data());
    double *normas_ptr_conXmax = thrust::raw_pointer_cast(normas_conXmax.data());

    vector<double> exposicion_sinXmax(NPIX);
    vector<double> exposicion_conXmax(NPIX);
    for(int pix = 0; pix < NPIX; pix++) exposicion_sinXmax[pix] = expoVert[pix]/expoVertTotal*nVertSinXmax + expoInc[pix]/expoIncTotal*nIncSinXmax;
    double *expo_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_sinXmax, NPIX*sizeof(double)));
    CUDA_CALL(cudaMemcpy(expo_sinXmax, exposicion_sinXmax.data(), NPIX*sizeof(double), cudaMemcpyHostToDevice));
    double *expo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&expo_conXmax, NPIX*sizeof(double)));
    vector<double> atenuacion_sinXmax(nObj);
    vector<double> atenuacion_conXmax(nObj);
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/" + parametros + ".dat");
    for(int i = 0; i < nObj; i++) atenuacion_sinXmax[i] = objetos.flujo_aten[i]; // se fija
    double *flujo_sinXmax;
    CUDA_CALL(cudaMalloc((void**)&flujo_sinXmax, nObj*sizeof(double)));
    CUDA_CALL(cudaMemcpy(flujo_sinXmax, atenuacion_sinXmax.data(), nObj*sizeof(double), cudaMemcpyHostToDevice));
    double *flujo_conXmax;
    CUDA_CALL(cudaMalloc((void**)&flujo_conXmax, nObj*sizeof(double)));

    thrust::fill(s_por_theta_y_pix_sinXmax.begin(), s_por_theta_y_pix_sinXmax.end(), 0.0);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_sinXmax, nObj, obj_pos, flujo_sinXmax, s_por_theta_y_pix_ptr_sinXmax);
    CUDA_CALL(cudaDeviceSynchronize());
    thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_sinXmax.begin(), thrust::make_discard_iterator(), normas_sinXmax.begin());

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
        thrust::fill(s_por_theta_y_pix_conXmax.begin(), s_por_theta_y_pix_conXmax.end(), 0.0);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expo_conXmax, nObj, obj_pos, flujo_conXmax, s_por_theta_y_pix_ptr_conXmax);
        CUDA_CALL(cudaDeviceSynchronize()); 
        // Calculo la normalizacion de la señal
        thrust::reduce_by_key(keys_aux, keys_aux + NPIX*nThetas, s_por_theta_y_pix_conXmax.begin(), thrust::make_discard_iterator(), normas_conXmax.begin());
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
        ofstream resultados(carpetaResultados + nombreResultado + ".dat", ios::app); // ios::app
        cout << "Usando los primeros " << nEv << " eventos de cada muestra." << endl;
        for(int n = 0; n < nRandom; n++){
            if(n % (nRandom/5) == 0) barraProgreso(n, nRandom); 
            shuffle(evsAuger.begin() + nAugerSinXmax, evsAuger.end(), default_random_engine(42 + n)); // para que sea reproducible
            npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
            fill(conteoEventos.begin(), conteoEventos.end(), 0);
            pixelesDatos.clear();
            for(int i = 0; i < nEv; i++){
                coordEsf pos = evsAuger[i].posTierra; // estas coordenadas estan en galacticas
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
            calcularTSs2_2(NPIX, npixDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha,
                                                normas_ptr_conXmax, normas_ptr_sinXmax,
                                                s_por_theta_y_pix_ptr_conXmax, s_por_theta_y_pix_ptr_sinXmax,
                                                n_H0_d, conteoEventos_d, pixelesDatos_d,
                                                theta0,
                                                TSs);
            auto max_iter = thrust::max_element(TSs.begin(),TSs.end());
            int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
            double tsmax = *max_iter; // Valor del máximo en el bloque
            double thetamax = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
            double alphamax = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
            resultados << thetamax << " " << alphamax << " " << tsmax << endl;
            // cout << "Muestra " << n << ": TSmax = " << resultado.tsmax << ", theta = " << resultado.thetamax << ", alpha = " << resultado.alphamax << endl;
            thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());
        }
        resultados.close();
        ofstream archivoTSpromedio(carpetaResultados + nombreResultado + "_promedio.dat");
        thrust::host_vector<double> TSs_promedio_h = TSs_promedio;
        archivoTSpromedio << "theta alpha TS" << endl;
        for(int i = 0; i < nThetas; i++){
            double theta = limtheta1 + i*steptheta;
            for(int j = 0; j < nAlphas; j++){
                double alpha = limalpha1 + j*stepalpha;
                archivoTSpromedio << theta << " " << alpha << " " << TSs_promedio_h[j*nThetas + i] << endl;
            }
        }
        archivoTSpromedio.close();
    }
}

const vector<string> catalogos = {
    "2MASS_HyperLEDA",
    "Fermi3FHL_AGN",
    "Lunardini_SBG",
    "SwiftBAT105_AGN"
};
int main(int argc, char** argv){
    clock_t start, end;
    start = clock();

    int catIdx = atoi(argv[1]);
    string catalogo = catalogos[catIdx];
    cout << "Catalogo seleccionado: " << catalogo << endl;

    // datosVSfdesc(catalogo, atoi(argv[2]), atoi(argv[3]));
    // datosVSfdesc_random(catalogo, atoi(argv[2]), atoi(argv[3]));
    
    // string archivoAuger = "../../Datos/2022_38EeV.dat";
    // SCAN2DCompleto(38.0, catalogo, archivoAuger);

    // vector<double> energias;
    // for(double Eth = 32.0; Eth <= 80.0; Eth += 1.0) energias.push_back(Eth);
    // SCAN2DyEth(catalogo, energias);

    // probandoDistintasResol(catalogo, atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    // manteniendoEstadistica2Pob(catalogo, atoi(argv[2]), atoi(argv[3]));
    // incluyendoSinInfo(catalogo, atoi(argv[2]), atoi(argv[3]));
    // incluyendoSinInfo2(catalogo, atoi(argv[2]), atoi(argv[3]));
    incluyendoSinInfo2_2(catalogo, atoi(argv[2]), atoi(argv[3]));
    // alrededorDeCenA(catalogo, atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    // incluyendoSinInfo2Pob(catalogo, atoi(argv[2]), atoi(argv[3]));

    // estudiarEscenario();
    // SCAN2DCompleto_v2();
    // porRigidez();
    // porPseudoRigidez(catalogo);

    // test2Pob_4(catalogo);

    // vector<string> archivosModelo = {
    //     "Catalogos/" + catalogo + ".dat",
    // };
    // vector<string> guardarEn = {
    //     "Resultados/" + catalogo + "/senal_theta15_noexpo_noaten.dat",
    // };

    // vector<string> archivosModelo = {
    //     "Modelos/" + catalogo + "/HECF2023.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_10.00R.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_20.00R.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_30.00R.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_40.00R.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_50.00R.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_60.00R.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_70.00R.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_80.00R.dat",
    //     // "Modelos/" + catalogo + "/HECF2023_90.00R.dat",
    // };
 
    // vector<string> guardarEn = {
    //     "Resultados/" + catalogo + "/senal_theta15_noexpo_noaten.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_10.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_20.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_30.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_40.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_50.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_60.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_70.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_80.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + catalogo + "/senal_90.00R_theta15_noexpo.dat",
    // };

    // obtenerMapasDeSenal(archivosModelo, 15, guardarEn, false);

    end = clock();
    double tiempo = double(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo total de ejecucion: " << tiempo << " segundos." << endl;

    return 0;
}