#include "utils.cuh"

// Exposicion de Auger
double latPA = -35.23*M_PI/180;
double expoAuger(double dec, double theta_min, double theta_max){
    double arg1 = (cos(theta_min)-sin(latPA)*sin(dec))/(cos(latPA)*cos(dec));
    double arg2 = (cos(theta_max)-sin(latPA)*sin(dec))/(cos(latPA)*cos(dec));
    double hm1 = acos(fmax(-1.0, fmin(1.0, arg1)));
    double hm2 = acos(fmax(-1.0, fmin(1.0, arg2)));
    return cos(latPA)*cos(dec)*(sin(hm2)- sin(hm1)) + (hm2-hm1)*sin(latPA)*sin(dec);
}

Mapa obtenerMapa(int nside){
    int npix = 12*nside*nside; // Número total de píxeles
    coordEsf *pixeles = new coordEsf[npix];
    for(int i = 0; i < npix ; i++) pixeles[i] = pix2ang(i), pixeles[i].ang2 = M_PI/2 - pixeles[i].ang2; // Convierto a coordenadas celestes, despues si quiero eq o gal es por interpretacion
    double *valores = new double[npix]();
    return {npix,pixeles,valores};
}
__host__ __device__ double sumar(double *vec, int n){
    double suma = 0.0;
    for(int i = 0; i < n; i++) suma += vec[i];
    return suma;
}
__device__ float productoPunto(coordEsf p1, coordEsf p2){
    return sin(p1.ang2)*sin(p2.ang2) + cos(p1.ang2)*cos(p2.ang2)*cos(p1.ang1 - p2.ang1);
}

__global__ void precalcularSenalObjetos(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, double *w, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    int idxTheta = blockIdx.y; 
    if(idxTheta >= ntheta or pix >= npix) return; // Verificar límites
    double theta = limtheta1 + idxTheta * steptheta; 
    theta *= M_PI/180.0; // Convertir a radianes
    for(int i = 0; i < nObj; i++) s[pix + npix*idxTheta] += w[pix]*obj_flujo_aten[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta))));
}
__global__ void precalcularSenalObjetos2(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, double *w1, double *w2, int nObj, coordEsf *obj_pos, double *obj_flujo_aten1, double *obj_flujo_aten2, double *s){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    int idxTheta = blockIdx.y; 
    if(idxTheta >= ntheta or pix >= npix) return; // Verificar límites
    double theta = limtheta1 + idxTheta * steptheta; 
    theta *= M_PI/180.0; // Convertir a radianes
    for(int i = 0; i < nObj; i++) s[pix + npix*idxTheta] += (w1[pix]*obj_flujo_aten1[i] + w2[pix]*obj_flujo_aten2[i])*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta))));
}
__global__ void precalcularSenalObjetos3(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, double *w1, double *w2, double theta2, int nObj, coordEsf *obj_pos, double *obj_flujo_aten1, double *obj_flujo_aten2, double *s){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    int idxTheta = blockIdx.y; 
    if(idxTheta >= ntheta or pix >= npix) return; // Verificar límites
    double theta = limtheta1 + idxTheta * steptheta; 
    theta *= M_PI/180.0; // Convertir a radianes
    for(int i = 0; i < nObj; i++) s[pix + npix*idxTheta] += w1[pix]*obj_flujo_aten1[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta)))) + w2[pix]*obj_flujo_aten2[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta2))));
}

Objetos cargarModelo(string archivo, string coordA, string coordF, string unit){
    vector<Objeto> objetos_aux;
    ifstream datos(archivo);
    if(!datos.is_open()){
        cout << "No se pudo abrir el archivo del modelo: " << archivo << endl;
        exit(1);
    }
    else{
        cout << "Cargando modelo de objetos desde: " << archivo << endl;
    }
    string fuente;
    double ra, dec, flujo_at;
    coordEsf pos;
    while(datos >> fuente >> ra >> dec >> flujo_at){
        if(unit == "deg") ra *= M_PI/180.0, dec *= M_PI/180.0;
        pos = {ra,dec};
        if(coordA == "eq" and coordF == "gal") pos = cambioDeCoordenadas(pos,"eq","gal");
        objetos_aux.push_back({pos,flujo_at});
    }
    int nObj = objetos_aux.size();
    Objetos objetos;
    objetos.n = nObj;
    objetos.pos = new coordEsf[nObj];
    objetos.flujo_aten = new double[nObj];
    for(int i = 0; i < objetos.n; i++){
        objetos.pos[i] = objetos_aux[i].pos;
        objetos.flujo_aten[i] = objetos_aux[i].flujo_aten;
    }
    return objetos;
}
void actualizarFlujos(Objetos &objetos, const string nombreArchivo){
    vector<double> atenuacion(objetos.n);
    // Cargar atenuacion desde el archivo
    ifstream archivo(nombreArchivo);
    if (!archivo.is_open()) {
        cerr << "No se pudo abrir el archivo de atenuacion: " << nombreArchivo << endl;
        exit(1);
    }
    string fuente;
    double ra, dec, flujo_at;
    for(int i = 0; i < objetos.n; i++){
        archivo >> fuente >> ra >> dec >> flujo_at;
        objetos.flujo_aten[i] = flujo_at;
    }
    archivo.close();

}

//coordA: coordenadas en el archivo; coordF: coordenadas de interes; unit: unidad de las coordenadas en el archivo
RayosCosmicos cargarDatosAuger(string NarchivoAuger, float Emin, string coordA, string coordF, string unit, bool hor){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    unsigned long id = 1;
    float ra, dec, th, E;
    vector<RayoCosmico> aux;
    int nAuger = 0;
    while(archivoAuger >> ra >> dec >> th >> E){
        if(E < Emin) continue;
        if(!hor) if(unit == "deg") if(th > 60.0) continue;
        nAuger++;
        if(unit == "deg") ra *= M_PI/180.0, dec *= M_PI/180.0, th *= M_PI/180.0;
        coordEsf pos = {ra,dec};
        if(coordA == "eq" and coordF == "gal") pos = cambioDeCoordenadas(pos,"eq","gal");
        aux.push_back({id, pos, E, th, 0.0});
    }
    archivoAuger.close();
    RayosCosmicos evsAuger;
    evsAuger.n = nAuger;
    evsAuger.id = new unsigned long[nAuger];
    evsAuger.E = new float[nAuger];
    evsAuger.th = new float[nAuger];
    evsAuger.posTierra = new coordEsf[nAuger];
    for(int i = 0; i < nAuger; i++){
        evsAuger.id[i] = aux[i].id;
        evsAuger.E[i] = aux[i].E;
        evsAuger.th[i] = aux[i].th;
        evsAuger.posTierra[i] = aux[i].posTierra;
    }
    return evsAuger;
}
void cargarDatosAuger(string NarchivoAuger, float Emin, string coordA, string coordF, string unit, bool hor, vector<RayoCosmico> &evsAuger){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    else cout << "Cargando datos de Auger desde: " << NarchivoAuger << endl;
    unsigned long id = 1;
    float ra, dec, th, E;
    while(archivoAuger >> ra >> dec >> th >> E){
        if(E < Emin) continue;
        if(!hor) if(unit == "deg") if(th > 60.0) continue;
        if(unit == "deg") ra *= M_PI/180.0, dec *= M_PI/180.0, th *= M_PI/180.0;
        coordEsf pos = {ra,dec};
        if(coordA == "eq" and coordF == "gal") pos = cambioDeCoordenadas(pos,"eq","gal");
        evsAuger.push_back({id, pos, E, th, 0.0});
    }
    archivoAuger.close();
}
void cargarDatosAugerConXmax(string NarchivoAuger, float Emin, string coordA, string coordF, string unit, bool hor,vector<RayoCosmico> &evsAuger, bool incluirXmax0){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    else cout << "Cargando datos de Auger desde: " << NarchivoAuger << (incluirXmax0?" (incluyendo Xmax=0)":" (excluyendo Xmax=0)") << endl;
    unsigned long id;
    float ra, dec, th, E, Xmax;
    while(archivoAuger >> id >> th >> ra >> dec >> E >> Xmax){
        if(E < Emin) continue;
        if(!hor) if(unit == "deg") if(th > 60.0) continue;
        if(!incluirXmax0) if(Xmax == 0.0) continue;
        if(unit == "deg") ra *= M_PI/180.0, dec *= M_PI/180.0, th *= M_PI/180.0;
        coordEsf pos = {ra,dec};
        if(coordA == "eq" and coordF == "gal") pos = cambioDeCoordenadas(pos,"eq","gal");
        evsAuger.push_back({id, pos, E, th, Xmax});
    }
    archivoAuger.close();
}
RayosCosmicos cargarDatosAuger_porRigidez(string NarchivoAuger, float Rth, string coordA, string coordF, string unit, bool hor){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    unsigned long id = 1;
    int Z;
    float ra, dec, th, E;
    vector<RayoCosmico> aux;
    int nAuger = 0;
    while(archivoAuger >> id >> ra >> dec >> E >> th >> Z){
        if(E < Rth*Z) continue;
        if(!hor) if(unit == "deg") if(th > 60.0) continue;
        nAuger++;
        if(unit == "deg") ra *= M_PI/180.0, dec *= M_PI/180.0, th *= M_PI/180.0;
        coordEsf pos = {ra,dec};
        if(coordA == "eq" and coordF == "gal") pos = cambioDeCoordenadas(pos,"eq","gal");
        aux.push_back({id, pos, E, th});
    }
    archivoAuger.close();
    RayosCosmicos evsAuger;
    evsAuger.n = nAuger;
    evsAuger.id = new unsigned long[nAuger];
    evsAuger.E = new float[nAuger];
    evsAuger.th = new float[nAuger];
    evsAuger.posTierra = new coordEsf[nAuger];
    for(int i = 0; i < nAuger; i++){
        evsAuger.id[i] = aux[i].id;
        evsAuger.E[i] = aux[i].E;
        evsAuger.th[i] = aux[i].th;
        evsAuger.posTierra[i] = aux[i].posTierra;
    }
    return evsAuger;
}

RayosCosmicos agruparYTomarMuestra(RayosCosmicos &evsAuger) {
    // Agrupar eventos por id
    map<int, vector<int>> eventosPorId;
    for (int i = 0; i < evsAuger.n; i++) {
        eventosPorId[evsAuger.id[i]].push_back(i);
    }

    // Tomar una muestra aleatoria de un evento por id
    set<int> indicesSeleccionados;
    random_device rd;
    mt19937 gen(rd());
    for (auto it = eventosPorId.begin(); it != eventosPorId.end(); ++it) {
        int id = it->first;
        vector<int>& indices = it->second;
        uniform_int_distribution<> dis(0, indices.size() - 1);
        indicesSeleccionados.insert(indices[dis(gen)]);
    }

    // Crear la nueva estructura RayosCosmicos con la muestra seleccionada
    int nMuestra = indicesSeleccionados.size();
    RayosCosmicos muestra;
    muestra.n = nMuestra;
    muestra.id = new unsigned long[nMuestra];
    muestra.posTierra = new coordEsf[nMuestra];
    muestra.E = new float[nMuestra];

    int idx = 0;
    for (int i : indicesSeleccionados) {
        muestra.id[idx] = evsAuger.id[i];
        muestra.posTierra[idx] = evsAuger.posTierra[i];
        muestra.E[idx] = evsAuger.E[i];
        idx++;
    }

    return muestra;
}

float declinacion(float theta, float phi){
    float sen_delta = cos(theta) * sin(latPA) + sin(theta) * cos(latPA) * sin(phi);
    if(sen_delta > 1) sen_delta = 1;
    if(sen_delta < -1) sen_delta = -1;
    return asin(sen_delta);
}
coordEsf angsIsotropicos(mt19937 &gen, float f){
    float theta, phi; // Angulos de incidencia terrestres respecto a la pos del observatorio: theta = angulo cenital, phi = azimut
    float alpha , delta; // alpha= ascencion recta, delta= declinacion

    uniform_real_distribution<float> dist(0.0, 1.0);
    float r1 = dist(gen), r2 = dist(gen), r3 = dist(gen), r4 = dist(gen); // numeros aleatorios uniformes en [0,1]
    phi = 2 * M_PI * r1; //u uniforme en [0, 2pi]
    //eligo entre cascadas verticales o inclinadas
    if(r3 < f) theta = (sin(theta_maxV)*sin(theta_maxV)-sin(theta_minV)*sin(theta_minV))*r2 + sin(theta_minV)*sin(theta_minV);
    else theta = (sin(theta_maxI)*sin(theta_maxI)-sin(theta_minI)*sin(theta_minI))*r2 + sin(theta_minI)*sin(theta_minI);
    theta = asin(sqrt(theta));
    delta = declinacion(theta, phi);
    alpha = 2 * M_PI * r4; //dist uniforme en [0, 2pi]
    coordEsf posTierra = {alpha, delta};
    return posTierra;
}

struct idxPix{
    int nPix;
    idxPix(int nPix_): nPix(nPix_){}
    __device__ int operator()(int idx){return idx/nPix;}
};
struct iteradorTS{
    int nPixTot, nPixDatos;
    int *pixeles;
    int nThetas, nAlphas;
    double limalpha1, stepalpha;
    double *normas, *s_por_pix, *n_H0;
    int *conteoEventos;
    iteradorTS(int nPixTot_, int nPixDatos_, int *pixeles_, int nThetas_, int nAlphas_,
                    double limalpha1_, double stepalpha_, double *normas_, double *s_por_pix_, double *n_H0_, int *conteoEventos_):
        nPixTot(nPixTot_), nPixDatos(nPixDatos_), pixeles(pixeles_), nThetas(nThetas_), nAlphas(nAlphas_),
        limalpha1(limalpha1_), stepalpha(stepalpha_), normas(normas_), s_por_pix(s_por_pix_), n_H0(n_H0_), conteoEventos(conteoEventos_) {}
    __device__ double operator()(int idx){
        int idxPix = idx%nPixDatos;
        int idxTheta = (idx/nPixDatos)%nThetas;
        int idxAlpha = (idx/(nPixDatos*nThetas))%nAlphas;
        int pix = pixeles[idxPix];
        double alpha = limalpha1 + idxAlpha * stepalpha;
        double norma = normas[idxTheta];
        double nH0 = n_H0[pix];
        double s = s_por_pix[pix + idxTheta*nPixTot];
        int k = conteoEventos[pix];
        double ts;
        if(nH0 == 0.0) ts = 0.0; //creo que esto no hace falta porque los pixeles que paso son todos exposicion != 0
        else ts = 2.0*k*log(((1.0-alpha)*nH0 + alpha*s/norma)/nH0);
        // if(::isnan(ts) or ::isinf(ts)){
        //     printf("NaN o Inf en TS: k=%d, nH0=%f, s=%f, norma=%f, alpha=%f\n",k,nH0,s,norma,alpha);
        //     assert(0);
        // }
        return ts;
    }
};
resultTS calcularTSmax(int npix, int npixDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *normas_ptr, double *s_por_pix_ptr, double *n_H0_d, int *conteoEventos, int *pixelesDatos)
{
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS(npix, npixDatos, pixelesDatos, nThetas, nAlphas, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos)),
                        thrust::make_discard_iterator(),
                        TSs.begin());
    auto max_iter = thrust::max_element(TSs.begin(), TSs.end());
    int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
    double tsmax_b = *max_iter; // Valor del máximo en el bloque
    double thetamax_b = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
    double alphamax_b = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
    return {tsmax_b, thetamax_b, alphamax_b};
}

void calcularTSs(int npix, int npixDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *normas_ptr, double *s_por_pix_ptr, double *n_H0_d, int *conteoEventos, int *pixelesDatos, thrust::device_vector<double> &TSs)
{
    thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS(npix, npixDatos, pixelesDatos, nThetas, nAlphas, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos)),
                        thrust::make_discard_iterator(),
                        TSs.begin());
}

// sin info + con info
__global__ void calcularSenalObjetos(double theta, coordEsf *pixeles, double *w, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    if(pix >= NPIX) return; // Verificar límites
    for(int i = 0; i < nObj; i++) s[pix] += w[pix]*obj_flujo_aten[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta))));
}

struct iteradorTS2{
    int nPixTot, nPixDatos;
    int *pixeles;
    int nThetas, nAlphas;
    double limtheta1, steptheta;
    double limalpha1, stepalpha;
    double *n_H0;
    int *conteoEventos;
    double *s_por_theta_y_pix_1, *s_por_theta_y_pix_2;
    double *normas_1, *normas_2;
    double theta2, alpha2;
    double f1, f2;
    iteradorTS2(int nPixTot_, int nPixDatos_, int *pixeles_, int nThetas_, double limtheta1_, double steptheta_, int nAlphas_,
                    double limalpha1_, double stepalpha_, double *normas_1_, double *normas_2_, double *s_por_pix_1, double *s_por_pix_2, double *n_H0_, int *conteoEventos_, double theta2_, double alpha2_, double f1_, double f2_):
        nPixTot(nPixTot_), nPixDatos(nPixDatos_), pixeles(pixeles_), nThetas(nThetas_), limtheta1(limtheta1_), steptheta(steptheta_), nAlphas(nAlphas_), limalpha1(limalpha1_), stepalpha(stepalpha_), 
        n_H0(n_H0_), conteoEventos(conteoEventos_),
        s_por_theta_y_pix_1(s_por_pix_1), s_por_theta_y_pix_2(s_por_pix_2),
        normas_1(normas_1_), normas_2(normas_2_),
        theta2(theta2_), alpha2(alpha2_), f1(f1_), f2(f2_){}
    __device__ double operator()(int idx){
        int idxPix = idx%nPixDatos;
        int idxTheta = (idx/nPixDatos)%nThetas;
        int idxAlpha = (idx/(nPixDatos*nThetas))%nAlphas;
        int pix = pixeles[idxPix];
        double alpha = limalpha1 + idxAlpha*stepalpha;
        int idxTheta2 = static_cast<int>((theta2 - limtheta1)/steptheta);
        double norma1 = normas_1[idxTheta];
        double norma2 = normas_2[idxTheta2];
        double nH0 = n_H0[pix];
        double s1 = s_por_theta_y_pix_1[pix + idxTheta*nPixTot];
        double s2 = s_por_theta_y_pix_2[pix + idxTheta2*nPixTot];
        int k = conteoEventos[pix];
        double alphaCat = f1*alpha + f2*alpha2;
        double ts;
        if(nH0 == 0.0) ts = 0.0; //creo que esto no hace falta porque los pixeles que paso son todos exposicion != 0
        else ts = 2.0*k*log(((1.0-alphaCat)*nH0 + alpha*s1/norma1 + alpha2*s2/norma2)/nH0);
        return ts;
    }
};

void calcularTSs2(int npix, int npixDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *normas_1_ptr, double *normas_2_ptr, double *s_por_theta_y_pix_ptr_1, double *s_por_theta_y_pix_ptr_2, double *n_H0_d, int *conteoEventos, int *pixelesDatos, double theta2, double alpha2, double f1, double f2, thrust::device_vector<double> &TSs)
{
    thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS2(npix, npixDatos, pixelesDatos, nThetas, limtheta1, steptheta, nAlphas, limalpha1, stepalpha, normas_1_ptr, normas_2_ptr, s_por_theta_y_pix_ptr_1, s_por_theta_y_pix_ptr_2, n_H0_d, conteoEventos, theta2, alpha2, f1, f2)),
                        thrust::make_discard_iterator(),
                        TSs.begin());
}

struct iteradorTS2_2{
    int nPixTot, nPixDatos;
    int *pixeles;
    int nThetas, nAlphas;
    double limtheta1, steptheta;
    double limalpha1, stepalpha;
    double *n_H0;
    int *conteoEventos;
    double *s_por_theta_y_pix_1, *s_por_theta_y_pix_2;
    double *normas_1, *normas_2;
    double theta2;
    iteradorTS2_2(int nPixTot_, int nPixDatos_, int *pixeles_, int nThetas_, double limtheta1_, double steptheta_, int nAlphas_,
                    double limalpha1_, double stepalpha_, double *normas_1_, double *normas_2_, double *s_por_pix_1, double *s_por_pix_2, double *n_H0_, int *conteoEventos_, double theta2_):
        nPixTot(nPixTot_), nPixDatos(nPixDatos_), pixeles(pixeles_), nThetas(nThetas_), limtheta1(limtheta1_), steptheta(steptheta_), nAlphas(nAlphas_), limalpha1(limalpha1_), stepalpha(stepalpha_), 
        n_H0(n_H0_), conteoEventos(conteoEventos_),
        s_por_theta_y_pix_1(s_por_pix_1), s_por_theta_y_pix_2(s_por_pix_2),
        normas_1(normas_1_), normas_2(normas_2_),
        theta2(theta2_){}
    __device__ double operator()(int idx){
        int idxPix = idx%nPixDatos;
        int idxTheta = (idx/nPixDatos)%nThetas;
        int idxAlpha = (idx/(nPixDatos*nThetas))%nAlphas;
        int pix = pixeles[idxPix];
        double alpha = limalpha1 + idxAlpha*stepalpha;
        int idxTheta2 = static_cast<int>((theta2 - limtheta1)/steptheta);
        double norma1 = normas_1[idxTheta];
        double norma2 = normas_2[idxTheta2];
        double nH0 = n_H0[pix];
        double s1 = s_por_theta_y_pix_1[pix + idxTheta*nPixTot];
        double s2 = s_por_theta_y_pix_2[pix + idxTheta2*nPixTot];
        int k = conteoEventos[pix];
        double ts;
        if(nH0 == 0.0) ts = 0.0; //creo que esto no hace falta porque los pixeles que paso son todos exposicion != 0
        else ts = 2.0*k*log(((1.0-alpha)*nH0 + alpha*(s1+s2)/(norma1+norma2))/nH0);
        return ts;
    }
};

void calcularTSs2_2(int npix, int npixDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *normas_1_ptr, double *normas_2_ptr, double *s_por_theta_y_pix_ptr_1, double *s_por_theta_y_pix_ptr_2, double *n_H0_d, int *conteoEventos, int *pixelesDatos, double theta2,
                    thrust::device_vector<double> &TSs)
{
    thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS2_2(npix, npixDatos, pixelesDatos, nThetas, limtheta1, steptheta, nAlphas, limalpha1, stepalpha, normas_1_ptr, normas_2_ptr, s_por_theta_y_pix_ptr_1, s_por_theta_y_pix_ptr_2, n_H0_d, conteoEventos, theta2)),
                        thrust::make_discard_iterator(),
                        TSs.begin());
}

struct iteradorTS2Pob{
    int nPixTot, nPixDatos;
    int *pixeles;
    int nThetas, nAlphas;
    double limalpha1, stepalpha;
    double *nH0_1, *nH0_2;
    double *s_por_theta_y_pix_1, *s_por_theta_y_pix_2; //la señal de cada poblacion
    double *norm_por_theta_1, *norm_por_theta_2; //las normalizaciones de la parte de la señal
    int *conteoEventos1, *conteoEventos2; //conteo de eventos de cada poblacion
    iteradorTS2Pob(int nPixTot_, int nPixDatos_, int *pixeles_, int nThetas_, int nAlphas_, double limalpha1_, double stepalpha_, 
                    double *nH0_1_, double *nH0_2_,
                    double *s_por_theta_y_pix_1_, double *s_por_theta_y_pix_2_,
                    double *norm_por_theta_1_, double *norm_por_theta_2_,
                    int *conteoEventos1_, int *conteoEventos2_):
        nPixTot(nPixTot_), nPixDatos(nPixDatos_), pixeles(pixeles_), nThetas(nThetas_), nAlphas(nAlphas_),
        limalpha1(limalpha1_), stepalpha(stepalpha_), nH0_1(nH0_1_), nH0_2(nH0_2_),
        s_por_theta_y_pix_1(s_por_theta_y_pix_1_), s_por_theta_y_pix_2(s_por_theta_y_pix_2_),
        norm_por_theta_1(norm_por_theta_1_), norm_por_theta_2(norm_por_theta_2_),
        conteoEventos1(conteoEventos1_), conteoEventos2(conteoEventos2_) {}
    __device__ double operator()(int idx){
        int idxPix = idx%nPixDatos;
        int idxTheta = (idx/nPixDatos)%nThetas;
        int idxAlpha = (idx/(nPixDatos*nThetas))%nAlphas;
        int pix = pixeles[idxPix];
        double alpha = limalpha1 + idxAlpha*stepalpha;
        double nH01 = nH0_1[pix];
        double nH02 = nH0_2[pix];
        double s1 = s_por_theta_y_pix_1[pix + idxTheta*nPixTot], s2 = s_por_theta_y_pix_2[pix + idxTheta*nPixTot];
        double norm_s1 = norm_por_theta_1[idxTheta], norm_s2 = norm_por_theta_2[idxTheta];
        int k1 = conteoEventos1[pix], k2 = conteoEventos2[pix];
        double ts = 0.0;
        if(nH01 != 0.0) ts += k1*log(((1.0 - alpha)*nH01 + alpha*s1/norm_s1)/nH01);
        if(nH02 != 0.0) ts += k2*log(((1.0 - alpha)*nH02 + alpha*s2/norm_s2)/nH02);
        return 2.0*ts;
    }
};

__global__ void precalcularSenalObjetos2Pob(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, int nObj, coordEsf *obj_pos, double *w1, double *w2, double *obj_flujo_aten1, double *obj_flujo_aten2, double *s1, double *s2){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    int idxTheta = blockIdx.y; 
    if(idxTheta >= ntheta or pix >= npix) return; // Verificar límites
    double theta = limtheta1 + idxTheta * steptheta; 
    theta *= M_PI/180.0; // Convertir a radianes
    double expFactor;
    for(int i = 0; i < nObj; i++){
        expFactor = exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1.0-cos(theta))));
        s1[pix + npix*idxTheta] += w1[pix]*obj_flujo_aten1[i]*expFactor;
        s2[pix + npix*idxTheta] += w2[pix]*obj_flujo_aten2[i]*expFactor;
    }
}

void calcularTSs2Pob(int npix, int npixDatos, int *pixelesDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *nH0_1, double *nH0_2,
                    double *s_por_por_theta_y_pix_1, double *s_por_por_theta_y_pix_2,
                    double *norm_por_theta_1, double *norm_por_theta_2,
                    int *conteoEventos1, int *conteoEventos2,
                    thrust::device_vector<double> &TSs)
{
    thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS2Pob(npix, npixDatos, pixelesDatos, nThetas, nAlphas, limalpha1, stepalpha, nH0_1, nH0_2, s_por_por_theta_y_pix_1, s_por_por_theta_y_pix_2, norm_por_theta_1, norm_por_theta_2, conteoEventos1, conteoEventos2)),
                        thrust::make_discard_iterator(),
                        TSs.begin());
}

struct iteradorTS2Pob_2{
    int nPixTot, nPixDatos;
    int *pixeles;
    int nThetas, nAlphas;
    double limtheta1, steptheta;
    double limalpha1, stepalpha;
    double *nH0_1, *nH0_2;
    double *s_por_theta_y_pix_1, *s_por_theta_y_pix_2; //la señal de cada poblacion
    double *norm_por_theta_1, *norm_por_theta_2; //las normalizaciones de la parte de la señal
    int *conteoEventos1, *conteoEventos2; //conteo de eventos de cada poblacion
    double theta1, alpha1; //angulo fijo de la primera poblacion
    iteradorTS2Pob_2(int nPixTot_, int nPixDatos_, int *pixeles_, int nThetas_, int nAlphas_, double limtheta1_, double steptheta_, double limalpha1_, double stepalpha_, 
                    double *nH0_1_, double *nH0_2_,
                    double *s_por_theta_y_pix_1_, double *s_por_theta_y_pix_2_,
                    double *norm_por_theta_1_, double *norm_por_theta_2_,
                    int *conteoEventos1_, int *conteoEventos2_, double theta1_, double alpha1_):
        nPixTot(nPixTot_), nPixDatos(nPixDatos_), pixeles(pixeles_), nThetas(nThetas_), nAlphas(nAlphas_),
        limtheta1(limtheta1_), steptheta(steptheta_), limalpha1(limalpha1_), stepalpha(stepalpha_), nH0_1(nH0_1_), nH0_2(nH0_2_),
        s_por_theta_y_pix_1(s_por_theta_y_pix_1_), s_por_theta_y_pix_2(s_por_theta_y_pix_2_),
        norm_por_theta_1(norm_por_theta_1_), norm_por_theta_2(norm_por_theta_2_),
        conteoEventos1(conteoEventos1_), conteoEventos2(conteoEventos2_), theta1(theta1_), alpha1(alpha1_) {};
    __device__ double operator()(int idx){
        int idxPix = idx%nPixDatos;
        int idxTheta = (idx/nPixDatos)%nThetas;
        int idxAlpha = (idx/(nPixDatos*nThetas))%nAlphas;
        int pix = pixeles[idxPix];
        double alpha = limalpha1 + idxAlpha*stepalpha;
        double nH01 = nH0_1[pix];
        double nH02 = nH0_2[pix];
        int idxTheta1 = static_cast<int>((theta1 - limtheta1)/steptheta);
        double s1 = s_por_theta_y_pix_1[pix + idxTheta1*nPixTot], s2 = s_por_theta_y_pix_2[pix + idxTheta*nPixTot];
        double norm_s1 = norm_por_theta_1[idxTheta1], norm_s2 = norm_por_theta_2[idxTheta];
        int k1 = conteoEventos1[pix], k2 = conteoEventos2[pix];
        double ts = 0.0;
        if(nH01 != 0.0) ts += 2.0*(k1*log(((1.0 - alpha1)*nH01 + alpha1*s1/norm_s1)/nH01));
        if(nH02 != 0.0) ts += 2.0*(k2*log(((1.0 - alpha)*nH02 + alpha*s2/norm_s2)/nH02));
        return ts;
    }
};

void calcularTSs2Pob_2(int npix, int npixDatos, int *pixelesDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *nH0_1, double *nH0_2,
                    double *s_por_por_theta_y_pix_1, double *s_por_por_theta_y_pix_2,
                    double *norm_por_theta_1, double *norm_por_theta_2,
                    int *conteoEventos1, int *conteoEventos2,
                    double theta1, double alpha1,
                    thrust::device_vector<double> &TSs)
{
    thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix(npixDatos)),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS2Pob_2(npix, npixDatos, pixelesDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, nH0_1, nH0_2, s_por_por_theta_y_pix_1, s_por_por_theta_y_pix_2, norm_por_theta_1, norm_por_theta_2, conteoEventos1, conteoEventos2, theta1, alpha1)),
                        thrust::make_discard_iterator(),
                        TSs.begin());
}

// struct iteradorTS2Pob_3{
//     int nPixTot, nPixDatos;
//     int *pixeles;
//     int nThetas, nAlphas;
//     double limtheta1, steptheta;
//     double limalpha1, stepalpha;
//     double *nH0_1, *nH0_2;
//     double *s_por_theta_y_pix_1, *s_por_theta_y_pix_2; //la señal de cada poblacion
//     double *norm_por_theta_1, *norm_por_theta_2; //las normalizaciones de la parte de la señal
//     int *conteoEventos1, *conteoEventos2; //conteo de eventos de cada poblacion
//     double theta1, alpha1; //angulo fijo de la primera poblacion
//     iteradorTS2Pob_3(int nPixTot_, int nPixDatos_, int *pixeles_, int nThetas_, int nAlphas_, double limtheta1_, double steptheta_, double limalpha1_, double stepalpha_, 
//                     double *nH0_1_, double *nH0_2_,
//                     double *s_por_theta_y_pix_1_, double *s_por_theta_y_pix_2_,
//                     double *norm_por_theta_1_, double *norm_por_theta_2_,
//                     int *conteoEventos1_, int *conteoEventos2_, double theta1_, double alpha1_):
//         nPixTot(nPixTot_), nPixDatos(nPixDatos_), pixeles(pixeles_), nThetas(nThetas_), nAlphas(nAlphas_),
//         limtheta1(limtheta1_), steptheta(steptheta_), limalpha1(limalpha1_), stepalpha(stepalpha_), nH0_1(nH0_1_), nH0_2(nH0_2_),
//         s_por_theta_y_pix_1(s_por_theta_y_pix_1_), s_por_theta_y_pix_2(s_por_theta_y_pix_2_),
//         norm_por_theta_1(norm_por_theta_1_), norm_por_theta_2(norm_por_theta_2_),
//         conteoEventos1(conteoEventos1_), conteoEventos2(conteoEventos2_), theta1(theta1_), alpha1(alpha1_) {};
//     __device__ double operator()(int idx){
//         int idxPix = idx%nPixDatos;
//         int idxTheta = (idx/nPixDatos)%nThetas;
//         int idxAlpha = (idx/(nPixDatos*nThetas))%nAlphas;
//         int pix = pixeles[idxPix];
//         double alpha = limalpha1 + idxAlpha*stepalpha;
//         double nH01 = nH0_1[pix];
//         double nH02 = nH0_2[pix];
//         double s1 = s_por_theta_y_pix_1[pix + idxTheta1*nPixTot], s2 = s_por_theta_y_pix_2[pix + idxTheta*nPixTot];
//         double norm_s1 = norm_por_theta_1[idxTheta], norm_s2 = norm_por_theta_2[idxTheta];
//         int k1 = conteoEventos1[pix], k2 = conteoEventos2[pix];
//         double ts = 0.0;
//         if(nH01 != 0.0) ts += 2.0*(k1*log(((1.0 - alpha)*nH01 + alpha*s1/norm_s1)/nH01));
//         if(nH02 != 0.0) ts += 2.0*(k2*log(((1.0 - alpha)*nH02 + alpha*s2/norm_s2)/nH02));
//         return ts;
//     }
// };

// void calcularTSs2Pob_3(int npix, int npixDatos, int *pixelesDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
//                     double *nH0_1, double *nH0_2,
//                     double *s_por_por_theta_y_pix_1, double *s_por_por_theta_y_pix_2,
//                     double *norm_por_theta_1, double *norm_por_theta_2,
//                     int *conteoEventos1, int *conteoEventos2,
//                     double theta1, double alpha1,
//                     thrust::device_vector<double> &TSs)
// {
//     thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix(npixDatos)),
//                         thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix(npixDatos)),
//                         thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS2Pob_2(npix, npixDatos, pixelesDatos, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, nH0_1, nH0_2, s_por_por_theta_y_pix_1, s_por_por_theta_y_pix_2, norm_por_theta_1, norm_por_theta_2, conteoEventos1, conteoEventos2, theta1, alpha1)),
//                         thrust::make_discard_iterator(),
//                         TSs.begin());
// }

__global__ void precalcularSenalObjetos2Pob_4(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, int nObj, coordEsf *obj_pos, double *w1, double *w2, double *obj_flujo_aten1, double *obj_flujo_aten2, double *s1, double *s2, double p){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    int idxTheta = blockIdx.y; 
    if(idxTheta >= ntheta or pix >= npix) return; // Verificar límites
    double theta = limtheta1 + idxTheta * steptheta; 
    theta *= M_PI/180.0; // Convertir a radianes
    for(int i = 0; i < nObj; i++){
        s1[pix + npix*idxTheta] += w1[pix]*obj_flujo_aten1[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta))));;
        s2[pix + npix*idxTheta] += w2[pix]*obj_flujo_aten2[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta*p))));;
    }
}