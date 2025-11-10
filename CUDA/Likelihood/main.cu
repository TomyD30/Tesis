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

void obtenerMapasDeSenal(vector<string> nombresArchivoModelo, double theta, vector<string> guardarEn, bool conExposure, bool conAten){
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
        cout << "Cargando modelo de objetos: " << nombresArchivoModelo[i] << endl;
        Objetos objetos = cargarModelo(nombresArchivoModelo[i], "eq", "gal", "deg");

        int nObj = objetos.n;
        coordEsf *obj_pos;
        cudaMalloc((void**)&obj_pos, nObj*sizeof(coordEsf));
        cudaMemcpy(obj_pos, objetos.pos, nObj*sizeof(coordEsf), cudaMemcpyHostToDevice);
        delete[] objetos.pos;
        double *obj_flujo_aten;
        if(conAten){
            cout << "Usando flujo atenuado." << endl;
        }else{
            cout << "Usando flujo sin atenuar." << endl;
            for(int j = 0; j < nObj; j++) objetos.flujo_aten[j] = 1.0;
        }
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

// para generacion de escenarios
void porPseudoRigidez(){
    clock_t start, end;
    start = clock();

    string modelo = "SwiftBAT105_AGN"; // 2mass_hyperleda | Fermi3FHL_AGN | sbg | SwiftBAT105_AGN

    string escenario = "sc1";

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

    int X = 0; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)
    string subCarpeta;
    if(X == 0) subCarpeta = "Gumbel/";
    if(X == 1) subCarpeta = "Univ/";
    if(X == 2) subCarpeta = "AixNet/";

    string carpetaResultados = "Resultados/"+ modelo + "/tests3/" + subCarpeta;
    crearCarpeta(carpetaResultados);
    cout << "Guardando resultados en " << carpetaResultados << endl;

    vector<RayoCosmico> evsAuger;
    if(X == 0) cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);
    if(X == 1) cargarDatosAugerConXmax("../../Datos/Univ/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 2) cargarDatosAugerConXmax("../../Datos/AixNet/2018_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger, true);
    if(X == 3) cargarDatosAugerConXmax("../../Datos/FD/2022_38EeV_Xmax.dat", 38.0, "eq", "gal", "deg", true, evsAuger);

    int nAuger = evsAuger.size();
    float alpha = 0.06; //fije esta fraccion para que el numero de eventos en 27 grados alredor de CenA sea la misma que en los datos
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
            interaccionInterGalactica(rc, gen, 7.0); //4.5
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
        "Catalogos Atenuados/" + modelo + "/38.0EeV/HECF2023.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/HECF2023_30.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/HECF2023_60.00R.dat",
        "Catalogos Atenuados/" + modelo + "/38.0EeV/HECF2023_90.00R.dat"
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
    actualizarFlujos(objetos, "Catalogos Atenuados/" + modelo + "/38.0EeV/HECF2023.dat");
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
        precalcularSenalObjetos2<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, NPIX, pixeles_d, expoSinXmax, expoConXmax,
                                                            nObj, obj_pos, flujoSinXmax, flujoConXmax, s_por_pix_ptr);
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
        ofstream resultadosMuestras(carpetaResultados + to_string(percentiles[p]) + "R_" + escenario + "_CenA.dat"); // ios::app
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

    end = clock();
    double tiempo = double(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << tiempo << " segundos." << endl;
}

void test(){
    string modelo = "SwiftBAT105_AGN"; // 2mass_hyperleda | fermi_lat_agn | sbg | swift_bat_agn

    //Cargo las abundancias para la parte ISO
    Abundancias abundanciasISO;
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasISO);
    
    //Cargo la parte del catalogo
    Abundancias abundanciasCatalogo;
    cargarAbundancias("Escenarios/Abundancias/" + modelo + "/sc2.dat", abundanciasCatalogo);
    // cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasCatalogo);
    // cargarAbundancias("Escenarios/Abundancias/CenA/sc2.dat", abundanciasCatalogo);

    // Precargo posiciones del modelo
    string archivoModelo = "Catalogos/" + modelo + ".dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

    int nObj = objetos.n;
    cout << "Objetos en el modelo: " << nObj << endl;

    discrete_distribution<> objs_dist(objetos.flujo_aten, objetos.flujo_aten + objetos.n);

    vector<RayoCosmico> evsAuger;
    cargarDatosAuger("../../Datos/2022_38EeV.dat", 38.0, "eq", "gal", "deg", true, evsAuger);

    int nAuger = evsAuger.size();
    float alpha = 0.4; //fije esta fraccion para que el numero de eventos en 27 grados alredor de CenA sea la misma que en los datos
    int nCatalogo= (int)(nAuger*alpha);
    int nIso = nAuger - nCatalogo;
    cout << "nCatalogo: " << nCatalogo << ", nIso: " << nIso << endl;

    // genero las muestras
    int nMuestras = 1000;

    random_device rd;
    mt19937 gen(rd());

    vector<vector<RCDet2>> muestras(nMuestras, vector<RCDet2>(nAuger));
    vector<int> eventosPorPixel(NPIX, 0);    
    uniform_real_distribution<> rand01(0.0, 1.0);
    for(int n = 0; n < nMuestras; n++){
        shuffle(evsAuger.begin(), evsAuger.end(), gen);
        vector<RCDet2> &muestra = muestras[n];
        for (int i = 0; i < nIso; ++i){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.Z = calcularZ(rc.E, abundanciasISO, gen);
            rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
            rc.posTierra = cambioDeCoordenadas(angsIsotropicos(gen),"eq","gal");
            eventosPorPixel[ang2pix(rc.posTierra, true)]++;
            rc.fuente = "iso";
            muestra[i] = rc;
        }
        for (int i = nIso; i < nAuger; ++i){
            RCDet2 rc;
            rc.E = evsAuger[i].E;
            rc.Z = calcularZ(rc.E, abundanciasCatalogo, gen);
            rc.Xmax = 0.0; //si no estoy generando Solo Gumbel y no tiene info de Xmax lo dejo sin info
            int idx_obj = objs_dist(gen);
            // conteoPorObjeto[idx_obj]++;
            coordEsf posObj = objetos.pos[idx_obj]; // en galacticas
            rc.posTierra = posObj;
            do{
                float r1 = rand01(gen);
                //sigma que tiene en cuenta la res angular del Auger + una mangitud por deflexion
                float sigma = 6.0*40/(rc.E/rc.Z)*sqrt(Lc);
                // float sigma = 2.3*40/6;
                float err = sigma/1.51*sqrt(-2*log(r1)); //1.51 es el factor de correccion por la deflexion
                err *= M_PI/180; //lo paso a radianes
                float r2 = rand01(gen);
                float erA = 2*M_PI*r2;
                //como estos errores estan en el plano tangente, los convierto a celestes
                err = M_PI/2 - err;
                float ang2 = rc.posTierra.ang2 , ang1 = rc.posTierra.ang1; //angulos originales
                float rdeb = asin(sin(ang2)*sin(err)-cos(ang2)*cos(err)*cos(erA));
                float cosra = (cos(ang2)*sin(err)+sin(ang2)*cos(err)*cos(erA))/cos(rdeb);
                float sinra = -cos(err)*sin(erA)/cos(rdeb);
                float ra = atan2(sinra,cosra);
                rc.posTierra.ang2 = rdeb , rc.posTierra.ang1 += ra; //angulos finales
                if(rc.posTierra.ang1 < 0) rc.posTierra.ang1 += 2*M_PI;
                if(rc.posTierra.ang1 > 2*M_PI) rc.posTierra.ang1 -= 2*M_PI;
            }while(expoAuger(cambioDeCoordenadas(rc.posTierra,"gal","eq").ang2, theta_minV, theta_maxI) == 0.0);
            //chequeo que no se salga de rango
            // if(pos.ang2 > M_PI/2) pos.ang2 = M_PI - pos.ang2;
            // if(pos.ang2 < -M_PI/2) pos.ang2 = -M_PI - pos.ang2;
            // if(pos.ang1 > 2*M_PI) pos.ang1 -= 2*M_PI;
            // if(pos.ang1 < 0) pos.ang1 += 2*M_PI;
            eventosPorPixel[ang2pix(rc.posTierra, true)]++;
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
            ofstream archivoMuestra("Resultados/muestra_test.dat");
            for(const auto &rc : muestra){
                archivoMuestra << rc.E << " " << rc.Z << " " << rc.Xmax << " " << rc.posTierra.ang1 << " " << rc.posTierra.ang2 << " " << rc.fuente << endl;
            }
            archivoMuestra.close();
        }
    }
    ofstream archivoEventosPorPixel("Resultados/eventosPorPixel_sc2_catalogoCompleto.dat");
    for(int i = 0; i < NPIX; i++) archivoEventosPorPixel << 1.0*eventosPorPixel[i]/nMuestras << endl;
    archivoEventosPorPixel.close();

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
    // float Eth = 40.0;
    // int catIdx = atoi(argv[1]);
    // string catalogo = catalogos[catIdx];
    // cout << "Catalogo seleccionado: " << catalogo << endl;
    

    // // SCAN2DCompleto(Eth, catalogo);

    // vector<double> energias;
    // for(double Eth = 32.0; Eth <= 80.0; Eth += 1.0) energias.push_back(Eth);
    // SCAN2DyEth(catalogo, energias);

    // estudiarEscenario();
    // SCAN2DCompleto_v2();
    // porRigidez();
    porPseudoRigidez();

    // test();

    // string modelo = "2MASS_HyperLEDA";

    // vector<string> archivosModelo = {
    //     "Modelos/" + modelo + "/HECF2023.dat",
    //     // "Modelos/" + modelo + "/HECF2023_10.00R.dat",
    //     // "Modelos/" + modelo + "/HECF2023_20.00R.dat",
    //     // "Modelos/" + modelo + "/HECF2023_30.00R.dat",
    //     // "Modelos/" + modelo + "/HECF2023_40.00R.dat",
    //     // "Modelos/" + modelo + "/HECF2023_50.00R.dat",
    //     // "Modelos/" + modelo + "/HECF2023_60.00R.dat",
    //     // "Modelos/" + modelo + "/HECF2023_70.00R.dat",
    //     // "Modelos/" + modelo + "/HECF2023_80.00R.dat",
    //     // "Modelos/" + modelo + "/HECF2023_90.00R.dat",
    // };
 
    // vector<string> guardarEn = {
    //     "Resultados/" + modelo + "/senal_theta15_noexpo_noaten.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_10.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_20.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_30.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_40.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_50.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_60.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_70.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_80.00R_theta15_noexpo.dat",
    //     // "Resultados/porRigidez/" + modelo + "/senal_90.00R_theta15_noexpo.dat",
    // };

    // obtenerMapasDeSenal(archivosModelo, 15, guardarEn, false, false);

    end = clock();
    double tiempo = double(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo total de ejecucion: " << tiempo << " segundos." << endl;

    return 0;
}