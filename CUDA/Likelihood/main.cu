#include <iostream>
#include <fstream>
#include <vector>
#include <sstream>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/transform_reduce.h>
#include <thrust/extrema.h>

#include "../Utilidades/healpix.hpp"
#include "../Utilidades/cuda.cuh"

using namespace std;

coordEsf esf_a_gal(coordEsf &pos){
    return {M_PI/2 - pos.ang1, pos.ang2};
}
coordEsf esf_a_ec(coordEsf &pos){
    //! hay que proyectar l+pi a [0,2pi]
    return {M_PI/2 - pos.ang1, pos.ang2};
}

// Exposicion de Auger
double latPA = -35.23*M_PI/180;
double expoAuger(double dec, double theta_max = 60.0*M_PI/180){
    double arg = (cos(theta_max)-sin(latPA)*sin(dec))/(cos(latPA)*cos(dec));
    double hm = acos(fmax(-1.0, fmin(1.0, arg))); //? diferencia entre fmax y max
    return cos(latPA)*cos(dec)*sin(hm) + hm*sin(latPA)*sin(dec);
}

Mapa obtenerMapa(int nside){
    int npix = 12*nside*nside; // Número total de píxeles
    coordEsf *pixeles = new coordEsf[npix];
    for(int i = 0; i < npix ; i++) pixeles[i] = pix2ang(i,nside);
    double *valores = new double[npix]();
    return {npix,pixeles,valores};
}

void convertirCoordenadas(Mapa &mapa, string coord = "G"){
    for(int i = 0; i < mapa.npix ; i++){
        if(coord == "G") mapa.pixeles[i] = esf_a_gal(mapa.pixeles[i]);
        else if(coord == "eq") mapa.pixeles[i] = esf_a_ec(mapa.pixeles[i]);
    }
}
coordEsf cambioDeCoordenadas(coordEsf &pos, string coordI = "G", string coordF = "eq"){
    double ang1, ang2;
    if(coordI == "G" and coordF == "eq"){
        double b = pos.ang1, l = pos.ang2;
        double x = cos(l) * cos(b);
        double y = sin(l) * cos(b);
        double z = sin(b);
        
        // Matriz de transformación galácticas -> ecuatoriales
        double x_eq = -0.05487556 * x + 0.49410943 * y - 0.86766615 * z;
        double y_eq = -0.87343709 * x - 0.44482963 * y - 0.19807637 * z;
        double z_eq = -0.48383502 * x + 0.74698225 * y + 0.45598378 * z;
        
        double dec = asin(z_eq);
        double ra = atan2(y_eq, x_eq);
        if (ra < 0) ra += 2 * M_PI; // Ajuste al rango [0, 2π]
        
        ang1 = dec, ang2 = ra;
    }
    else if(coordI == "eq" and coordF == "G"){
        double dec = pos.ang1, ra = pos.ang2;
        double x = cos(dec) * cos(ra);
        double y = sin(ra) * cos(dec);
        double z = sin(dec);
        
        // Matriz de transformación galácticas -> ecuatoriales
        double x_gal = -0.05487556 * x - 0.87343709 * y - 0.48383501 * z;
        double y_gal =  0.49410942 * x - 0.44482963 * y + 0.74698224 * z;
        double z_gal = -0.86766614 * x - 0.19807637 * y + 0.45598378 * z;
        
        double b = asin(z_gal);
        double l = atan2(y_gal, x_gal);
        if (l < 0) l += 2 * M_PI; // Ajuste al rango [0, 2π]
        ang1 = b, ang2 = l;
    }
    return {ang1, ang2};
}

// Funciones de likelihood
struct Objeto{
    coordEsf pos;
    double flujo_aten; //flujo atenuado
};
struct Objetos{
    int n;
    coordEsf *pos;
    double *flujo_aten;
};
__host__ __device__ double sumar(double *vec, int n){
    double suma = 0.0;
    for(int i = 0; i < n; i++) suma += vec[i];
    return suma;
}
__device__ float productoPunto(coordEsf p1, coordEsf p2){
    return sin(p1.ang1) * sin(p2.ang1) + cos(p1.ang1) * cos(p2.ang1) * cos(p1.ang2 - p2.ang2);
}

__global__ void precalcularSenalObjetos(int ntheta,double *thetas, int npix, coordEsf *pixeles, double *w, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    int idxTheta = blockIdx.y; 
    if(idxTheta >= ntheta or pix >= npix) return; // Verificar límites
    double theta = thetas[idxTheta] * M_PI / 180.0; // Convertir a radianes
    s[pix + npix*idxTheta] = 0.0;
    for(int i = 0; i < nObj; i++) s[pix + npix*idxTheta] += w[pix]*obj_flujo_aten[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta))));
}

__device__ double TS(int idxTheta, double alpha, int npix, coordEsf *pixeles, double *w, double *n_H0, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s, int *k){
    // double *n_H1 = new double[npix];
    double norm = sumar(s + idxTheta*npix,npix);
    // for(int pix = 0; pix < npix; pix++) n_H1[pix] = (1.0-alpha)*n_H0[pix] + alpha*s[pix]/norm;
    double ts = 0.0;
    for(int pix = 0; pix < npix; pix++){ //esto tambien deberia hacerlo kernel
        double n_H1 = (1.0-alpha)*n_H0[pix] + alpha*s[pix + idxTheta*npix]/norm;
        if(w[pix] != 0) ts += k[pix]*log(n_H1/n_H0[pix]);
    }
    return 2*ts;
}
__global__ void evaluarTSs(double limtheta1, double limtheta2, double steptheta, int ntheta,
                           double limalpha1, double limalpha2, double stepalpha, int nalpha,
                           int npix, coordEsf *pixeles, double *expo, double *n_H0,
                           int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s,
                           int *k, double *TSs){
    int idxTheta = blockIdx.x * blockDim.x + threadIdx.x;
    int idxAlpha = blockIdx.y;
    double theta = limtheta1 + idxTheta * steptheta;
    double alpha = limalpha1 + idxAlpha * stepalpha;
    if(idxTheta >= ntheta or idxAlpha >= nalpha) return;
    double ts = TS(idxTheta, alpha, npix, pixeles, expo, n_H0, nObj, obj_pos, obj_flujo_aten,s, k);
    TSs[idxTheta*ntheta + idxAlpha] = ts;
}

Objetos cargarModelo(string archivo, string coord = "G", string unit = "deg"){
    vector<Objeto> objetos_aux;
    ifstream datos(archivo);
    if(!datos.is_open()){
        cout << "No se pudo abrir el archivo del modelo: " << archivo << endl;
        exit(1);
    }
    string fuente;
    double ra, dec, flujo_at;
    coordEsf pos;
    while(datos >> fuente >> ra >> dec >> flujo_at){
        if(unit == "deg") ra *= M_PI/180.0, dec *= M_PI/180.0;
        pos = {dec,ra};
        if(coord == "G") pos = cambioDeCoordenadas(pos,"eq","G");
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

struct RayoCosmico{
    int id;
    coordEsf pos;
    double E;
    int Z;
    double Xmax;
};
struct RayosCosmicos{
    int n;
    int *id;
    coordEsf *pos;
    double *E;
    int *Z;
    double *Xmax;
};
//coordA: coordenadas en el archivo; coordF: coordenadas de interes; unit: unidad de las coordenadas en el archivo
RayosCosmicos cargarEventosAuger(string archivo, string coordA = "eq", string coordF = "G", string unit = "deg"){
    ifstream datos(archivo);
    if(!datos.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << archivo << endl;
        exit(1);
    }
    vector<RayoCosmico> evsAuger_aux;
    while(datos.good()){ //! chequear cual es la mejor forma de hacer esto en general
        string linea;
        getline(datos,linea);
		stringstream ss(linea);
        int id, Z;
        double ang1, ang2, E, Xmax;
        ss >> id >> ang1 >> ang2 >> E >> Z >> Xmax;
        if(unit == "deg") ang1 *= M_PI/180.0, ang2 *= M_PI/180.0;
        coordEsf pos = {ang2,ang1};
        if(coordA == "eq" and coordF == "G") pos = cambioDeCoordenadas(pos,"eq","G");
        evsAuger_aux.push_back({id,pos,E,Z,Xmax});
    }
    int nEv = evsAuger_aux.size();
    RayosCosmicos evsAuger;
    evsAuger.n = nEv;
    evsAuger.id = new int[nEv];
    evsAuger.pos = new coordEsf[nEv];
    evsAuger.E = new double[nEv];
    evsAuger.Z = new int[nEv];
    evsAuger.Xmax = new double[nEv];
    for(int i = 0; i < nEv; i++){
        evsAuger.id[i] = evsAuger_aux[i].id;
        evsAuger.pos[i] = evsAuger_aux[i].pos;
        evsAuger.E[i] = evsAuger_aux[i].E;
        evsAuger.Z[i] = evsAuger_aux[i].Z;
        evsAuger.Xmax[i] = evsAuger_aux[i].Xmax;
    }
    return evsAuger;
}

#include <map>
#include <random>
#include <set>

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
    muestra.id = new int[nMuestra];
    muestra.pos = new coordEsf[nMuestra];
    muestra.E = new double[nMuestra];
    muestra.Z = new int[nMuestra];
    muestra.Xmax = new double[nMuestra];

    int idx = 0;
    for (int i : indicesSeleccionados) {
        muestra.id[idx] = evsAuger.id[i];
        muestra.pos[idx] = evsAuger.pos[i];
        muestra.E[idx] = evsAuger.E[i];
        muestra.Z[idx] = evsAuger.Z[i];
        muestra.Xmax[idx] = evsAuger.Xmax[i];
        idx++;
    }

    return muestra;
}

int main(){
    Mapa exposicion = obtenerMapa(NSIDE);
    convertirCoordenadas(exposicion);
    for(int i = 0; i < exposicion.npix; i++){
        coordEsf pixPos = exposicion.pixeles[i];
        exposicion.valores[i] = expoAuger(cambioDeCoordenadas(pixPos).ang1);
    }
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;
    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    Objetos objetos = cargarModelo("Modelos/swift_bat_agn/swift_bat_agn_threshold38");
    RayosCosmicos evsAuger = cargarEventosAuger("Datos/Xmax_iso_LH.txt");

    // Llamar a la función para agrupar y tomar la muestra
    RayosCosmicos muestraEventos = agruparYTomarMuestra(evsAuger);
    cout << "Eventos Auger: " << muestraEventos.n << endl;

    int *k = new int[npix](); // Contador de eventos por píxel
    for(int i = 0; i < muestraEventos.n; i++){
        coordEsf pos = muestraEventos.pos[i];
        pos = cambioDeCoordenadas(pos,"eq","G");
        pos.ang1 = M_PI/2 - pos.ang1; // cambio a esfericas
        int pix = ang2pix(pos, NSIDE);
        k[pix]++;
    }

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
    int *k_d;
    cudaMalloc((void**)&k_d, npix*sizeof(int));
    cudaMemcpy(k_d, k, npix*sizeof(int), cudaMemcpyHostToDevice);
    delete[] k;
    coordEsf *obj_pos;
    cudaMalloc((void**)&obj_pos, objetos.n*sizeof(coordEsf));
    cudaMemcpy(obj_pos, objetos.pos, objetos.n*sizeof(coordEsf), cudaMemcpyHostToDevice);
    delete[] objetos.pos;
    double *obj_flujo_aten;
    cudaMalloc((void**)&obj_flujo_aten, objetos.n*sizeof(double));
    cudaMemcpy(obj_flujo_aten, objetos.flujo_aten, objetos.n*sizeof(double), cudaMemcpyHostToDevice);
    delete[] objetos.flujo_aten;
    int nObj = objetos.n;

    double limtheta1 = 5.0, limtheta2 = 45.0, steptheta = 0.01;
    double limalpha1 = 0.0, limalpha2 = 1.0, stepalpha = 0.01;
    int ntheta = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nalpha = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    int num_elements = ntheta * nalpha; // Número total de elementos en TSs

    // Didivo en bloques de 10 thetas por vez
    double *TSs;
    cudaMalloc((void**)&TSs, num_elements*sizeof(double));
    int NBLOQUES = 10;
    int bloquesTheta = (ntheta + NBLOQUES-1) / NBLOQUES;
    for(int bloque = 0; bloque < bloquesTheta; bloque++){
        int nThetas = min(NBLOQUES, ntheta - bloque * NBLOQUES); // Número de thetas en el bloque actual
        double *thetas = new double[nThetas];
        for(int i = 0; i < nThetas; i++) thetas[i] = limtheta1 + (bloque*nThetas + i) * steptheta;
        for(int i = 0; i < nThetas; i++) cout << thetas[i] << " ";
        cout << endl;
        double *thetas_d;
        CUDA_CALL(cudaMalloc((void**)&thetas_d, nThetas*sizeof(double)));
        CUDA_CALL(cudaMemcpy(thetas_d, thetas, nThetas*sizeof(double), cudaMemcpyHostToDevice));
        double *s;
        CUDA_CALL(cudaMalloc((void**)&s, npix * nThetas * sizeof(double)));
        CUDA_CALL(cudaMemset(s, 0, npix * nThetas * sizeof(double))); // Inicializar s a cero
        dim3 numBlocks((npix + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<numBlocks, NUMTHREADS>>>(nThetas, thetas_d, npix, pixeles_d, exposicion_d,
                                                           nObj, obj_pos, obj_flujo_aten, s);
        CUDA_CALL(cudaDeviceSynchronize());
        cudaFree(thetas_d);
        double* TSs_bloque;
        CUDA_CALL(cudaMalloc(&TSs_bloque, num_elements*sizeof(double)));
        dim3 numBlocks2((ntheta + NUMTHREADS - 1) / NUMTHREADS, nalpha);
        evaluarTSs<<<numBlocks2, NUMTHREADS>>>(thetas[0], thetas[nThetas-1], steptheta, nThetas,
                                    limalpha1, limalpha2, stepalpha, nalpha,
                                    npix, pixeles_d, exposicion_d, n_H0_d,
                                    nObj, obj_pos, obj_flujo_aten, s, 
                                    k_d, TSs_bloque);
        CUDA_CALL(cudaDeviceSynchronize());
        cudaFree(s);
        delete[] thetas;
        // Copiar los resultados del bloque a TSs
        CUDA_CALL(cudaMemcpy(TSs + bloque * nThetas * nalpha, TSs_bloque, nThetas * nalpha * sizeof(double), cudaMemcpyDeviceToDevice));
        cudaFree(TSs_bloque);
    }
    // Buscar el máximo en TSs con thrust
    auto max_iter = thrust::max_element(thrust::device,TSs, TSs + num_elements);
    int max_index = max_iter - TSs; // Índice del máximo
    double tsmax;
    cudaMemcpy(&tsmax, thrust::raw_pointer_cast(max_iter), sizeof(double), cudaMemcpyDeviceToHost);

    // Calcular los valores correspondientes de theta y alpha
    double thetamax = limtheta1 + (max_index / ntheta) * steptheta;
    double alphamax = limalpha1 + (max_index % nalpha) * stepalpha;
    
    cout << tsmax << " " << thetamax << " " << alphamax << endl;

    return 0;
}


