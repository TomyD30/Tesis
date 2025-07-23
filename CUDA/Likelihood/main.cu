#include <iostream>
#include <fstream>
#include <vector>
#include <sstream>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/transform_reduce.h>
#include <thrust/extrema.h>
#include <thrust/reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>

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
    double hm = acos(fmax(-1.0, fmin(1.0, arg))); 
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

__global__ void precalcularSenalObjetos(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, double *w, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    int idxTheta = blockIdx.y; 
    if(idxTheta >= ntheta or pix >= npix) return; // Verificar límites
    double theta = limtheta1 + idxTheta * steptheta; 
    theta *= M_PI/180.0; // Convertir a radianes
    for(int i = 0; i < nObj; i++) s[pix + npix*idxTheta] += w[pix]*obj_flujo_aten[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta))));
}

// __device__ double TS(int idxTheta, double alpha, int npix, coordEsf *pixeles, double *w, double *n_H0, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s, int *k){
//     // double *n_H1 = new double[npix];
//     double norm = sumar(s + idxTheta*npix,npix);
//     // for(int pix = 0; pix < npix; pix++) n_H1[pix] = (1.0-alpha)*n_H0[pix] + alpha*s[pix]/norm;
//     double ts = 0.0;
//     for(int pix = 0; pix < npix; pix++){ //esto tambien deberia hacerlo kernel
//         double n_H1 = (1.0-alpha)*n_H0[pix] + alpha*s[pix + idxTheta*npix]/norm;
//         if(w[pix] != 0) ts += k[pix]*log(n_H1/n_H0[pix]);
//     }
//     return 2*ts;
// }
// __global__ void evaluarTSs(double limtheta1, double limtheta2, double steptheta, int ntheta,
//                            double limalpha1, double limalpha2, double stepalpha, int nalpha,
//                            int npix, coordEsf *pixeles, double *expo, double *n_H0,
//                            int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s,
//                            int *k, double *TSs){
//     int idxTheta = blockIdx.x * blockDim.x + threadIdx.x;
//     int idxAlpha = blockIdx.y;
//     double theta = limtheta1 + idxTheta * steptheta;
//     double alpha = limalpha1 + idxAlpha * stepalpha;
//     if(idxTheta >= ntheta or idxAlpha >= nalpha) return;
//     double ts = TS(idxTheta, alpha, npix, pixeles, expo, n_H0, nObj, obj_pos, obj_flujo_aten,s, k);
//     TSs[idxTheta*ntheta + idxAlpha] = ts;
// }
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
float theta_minV = 0.0 , theta_maxV = 1.0/3.0 * M_PI; //angulo cenital minimo y maximo para cascadas verticales
float declinacion(float theta, float phi){
    float sen_delta = cos(theta) * sin(latPA) + sin(theta) * cos(latPA) * sin(phi);
    if(sen_delta > 1) sen_delta = 1;
    if(sen_delta < -1) sen_delta = -1;
    return asin(sen_delta);
}
coordEsf angsIsotropicos(){
    float theta, phi; // Angulos de incidencia terrestres respecto a la pos del observatorio: theta = angulo cenital, phi = azimut
    float alpha , delta; // alpha= ascencion recta, delta= declinacion
    
    float r1 = 1.0*rand()/RAND_MAX, r2 = 1.0*rand()/RAND_MAX, r3 = 1.0*rand()/RAND_MAX, r4 = 1.0*rand()/RAND_MAX; // numeros aleatorios uniformes en [0,1]
    phi = 2 * M_PI * r1; //dist uniforme en [0, 2pi]
    //eligo entre cascadas verticales o inclinadas
    // por ahora solo verticales
    theta = (sin(theta_maxV)*sin(theta_maxV)-sin(theta_minV)*sin(theta_minV))*r2 + sin(theta_minV)*sin(theta_minV);
    // if(r3 < f) theta = (sin(theta_maxV)*sin(theta_maxV)-sin(theta_minV)*sin(theta_minV))*r2 + sin(theta_minV)*sin(theta_minV);
    // else theta = (sin(theta_maxI)*sin(theta_maxI)-sin(theta_minI)*sin(theta_minI))*r2 + sin(theta_minI)*sin(theta_minI);
    theta = asin(sqrt(theta));
    delta = declinacion(theta, phi);
    alpha = 2 * M_PI * r4; //dist uniforme en [0, 2pi]
    coordEsf posTierra = {delta, alpha};
    return posTierra;
}

const double xref = 742.0, l = 22.3;
double pseudoRigidez(double E, double Xmax19){
    return E*(2*exp((Xmax19-xref)/l));
}
const double D10 = 58.0;
double Xmax_a_Xmax19(double E, double Xmax){
    return Xmax - D10*log10(E/10.0);
}

void SCAN2DCompleto(){
    clock_t start, end;
    start = clock();
    srand(time(NULL));
    Mapa exposicion = obtenerMapa(NSIDE);
    convertirCoordenadas(exposicion);
    for(int i = 0; i < exposicion.npix; i++){
        coordEsf pixPos = exposicion.pixeles[i];
        exposicion.valores[i] = expoAuger(cambioDeCoordenadas(pixPos).ang1);
    }
    int npix = exposicion.npix;
    // // Me quedo solo con los pixeles que tienen exposicion
    // for(int i = 0; i < npix; i++){
    //     if(exposicion.valores[i] == 0.0){
    //         exposicion.pixeles[i] = exposicion.pixeles[npix-1];
    //         exposicion.valores[i] = exposicion.valores[npix-1];
    //         npix--;
    //         i--; // Decrementar i para no saltar el siguiente pixel
    //     }
    // }
    cout << "Número de píxeles: " << npix << endl;

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    string archivoModelo = "Modelos/swift_bat_agn/swift_bat_agn";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo);  
    RayosCosmicos evsAuger = cargarEventosAuger("Datos/Xmax_iso_LH.txt");

    // creo una muestra cualquiera para sacar los datos
    RayosCosmicos muestraEventos1 = agruparYTomarMuestra(evsAuger);
    int nAuger = muestraEventos1.n;
    cout << "Eventos Auger: " << nAuger << endl;

    // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
    // creo que no se puede porque necesito todos los pixeles para calcular la señal y normalizarla bien
    // solo sirve para la parte del alpha
    int *conteoEventos_ = new int[npix]();
    for(int i = 0; i < nAuger; i++){
        coordEsf pos = muestraEventos1.pos[i]; // estas coordenadas estan en galacticas
        // pos = cambioDeCoordenadas(pos,"eq","G");
        pos.ang1 = M_PI/2 - pos.ang1; // cambio a esfericas
        int pix = ang2pix(pos, NSIDE);
        conteoEventos_[pix]++;
    }
    int npixDatos = 0; // numero de pixeles con datos != 0 (son los unicos que importan para el TS)
    vector<int> pixelesDatos; //guarda el numero de pixel que representa cada pixel con dato
    for(int i = 0; i < npix; i++){
        if(conteoEventos_[i] != 0){
            npixDatos++;
            pixelesDatos.push_back(i);
        }
    }
    // Esto es para cuando hago isotropico
    // int npixDatos = npix;
    // vector<int> pixelesDatos(npixDatos);
    // for(int i = 0; i < npixDatos; i++) pixelesDatos[i] = i; // los pixeles son los mismos que los de la exposicion
    cout << "Número de píxeles con datos: " << npixDatos << endl;
    int *pixelesDatos_d;
    cudaMalloc((void**)&pixelesDatos_d, npixDatos*sizeof(int));
    cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice);
    // delete[] conteoEventos_;

    // Paso a device
    coordEsf *pixeles_d;
    CUDA_CALL(cudaMalloc((void**)&pixeles_d, npix*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(pixeles_d, exposicion.pixeles, npix*sizeof(coordEsf), cudaMemcpyHostToDevice));
    double *exposicion_d;
    cudaMalloc((void**)&exposicion_d, npix*sizeof(double));
    cudaMemcpy(exposicion_d, exposicion.valores, npix*sizeof(double), cudaMemcpyHostToDevice);
    delete[] exposicion.pixeles; 
    delete[] exposicion.valores;
    // int *conteoEventos_d;
    // cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    // cudaMemcpy(conteoEventos_d, conteoEventos, npix*sizeof(int), cudaMemcpyHostToDevice);
    // delete[] conteoEventos;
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
    int nObj = objetos.n;

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 1;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.02;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    // Parametros de muestras
    // vector<vector<double>> rangos = {{0.0,100.0}};
    // vector<vector<double>> rangos = {{0.0,10.0},{10.0,20.0},{20.0,30.0},{30.0,40.0},{40.0,50.0},{50.0,60.0},{60.0,70.0},{70.0,80.0},{80.0,90.0},{90.0,100.0}};
    vector<vector<double>> rangos = {{0.0,20.0}, {20.0,40.0}, {40.0,60.0}, {60.0,80.0}, {80.0,100.0}};
    int nbins = rangos.size();
    int nMuestras = 10000;
    int kTot = nMuestras*nbins;
    vector<double> thetasmax(kTot), alphasmax(kTot), tssmax(kTot,-1e10);
    // Creo las muestras aleatorias
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, kTot*npix*sizeof(int));
    clock_t start2, end2;
    start2 = clock();
    for(int k = 0; k < nMuestras; k++){
        RayosCosmicos muestraEventos = agruparYTomarMuestra(evsAuger);
        // // Les asocio una posicion aleatoria
        // for(int i = 0; i < muestraEventos.n; i++){
        //     coordEsf posTierra = angsIsotropicos(); // coordenadas de incidencia terrestres
        //     muestraEventos.pos[i] = cambioDeCoordenadas(posTierra,"eq","G"); // cambio a galacticas
        // }
        double *pR = new double[muestraEventos.n];
        for(int i = 0; i < muestraEventos.n; i++){
            pR[i] = pseudoRigidez(muestraEventos.E[i], Xmax_a_Xmax19(muestraEventos.E[i], muestraEventos.Xmax[i]));
        }
        vector<pair<double, coordEsf>> eventosConRigidez;
        for (int i = 0; i < muestraEventos.n; i++) {
            eventosConRigidez.push_back({pR[i], muestraEventos.pos[i]});
        }
        sort(eventosConRigidez.begin(), eventosConRigidez.end(), [](const pair<double, coordEsf>& a, const pair<double, coordEsf>& b) {
            return a.first < b.first;
        });
        for(int r = 0; r < rangos.size(); r++){
            vector<double> rango = rangos[r];
            vector<coordEsf> eventosEnRango;
            int n1 = rango[0]*muestraEventos.n/100.0, n2 = rango[1]*muestraEventos.n/100.0;
            for (int i = n1; i < n2; i++) eventosEnRango.push_back(eventosConRigidez[i].second);
            int *conteoEventos = new int[npix]();
            for(int i = 0; i < eventosEnRango.size(); i++){
                coordEsf pos = eventosEnRango[i]; // estas coordenadas estan en galacticas
                // pos = cambioDeCoordenadas(pos,"eq","G");
                pos.ang1 = M_PI/2 - pos.ang1; // cambio a esfericas
                int pix = ang2pix(pos, NSIDE);
                conteoEventos[pix]++;
            }
            cudaMemcpy(conteoEventos_d + r*npix + k*npix*nbins, conteoEventos, npix*sizeof(int), cudaMemcpyHostToDevice);
        }
    }
    end2 = clock();
    double tiempo2 = double(end2 - start2) / CLOCKS_PER_SEC;
    // Divido el scan en theta en bloques y recorro todos los alphas posible (no es facil mandar todo de una ya que ocupa mucha memoria)
    // vector<double> TSs, thetas, alphas;
    int thetaPorBloque = 100;
    int nBloquesTheta = (nThetas + thetaPorBloque - 1)/thetaPorBloque;
    int alphaPorBloque = 100;
    int nBloquesAlpha = (nAlphas + alphaPorBloque - 1)/alphaPorBloque;
    int muestrasPorBloque = 1;
    int nBloquesMuestra = (kTot + muestrasPorBloque - 1)/muestrasPorBloque;
    // double thetamax, alphamax, tsmax = -1e10;
    clock_t start_s, end_s, start_a, end_a, start_k, end_k;
    double tiempo_s = 0.0, tiempo_a = 0.0, tiempo_k = 0.0;
    int numItTotal = nBloquesTheta * nBloquesAlpha * nBloquesMuestra;
    int num_it = 0;
    for(int bloqueT = 0; bloqueT < nBloquesTheta; bloqueT++){
        cout << "Progreso: " << (num_it*100)/numItTotal << "%" << endl;
        double limtheta1_b = limtheta1 + bloqueT * thetaPorBloque * steptheta;
        int nThetas_b = fmin(nThetas - bloqueT * thetaPorBloque, thetaPorBloque);
        // Primero calculo la señal por cada objeto por separado
        start_s = clock();
        // thrust::device_vector<double> s_por_pix_por_obj(nObj*npix*nThetas_b,0.0);
        // thrust::transform(thrust::make_counting_iterator(0),thrust::make_counting_iterator(nObj*npix*nThetas_b), s_por_pix_por_obj.begin(),
        //                 [=] __device__ (int idx) -> double{
        //                     int idxObj = idx%nObj; // Índice del objeto
        //                     int pix = (idx/nObj) % npix; // Índice del píxel
        //                     int idxTheta = idx/(nObj*npix); // Índice de theta en el bloque
        //                     double theta = limtheta1_b + idxTheta * steptheta;
        //                     theta *= M_PI/180.0;
        //                     double s = exposicion_d[pix]*obj_flujo_aten[idxObj]*exp(productoPunto(pixeles_d[pix],obj_pos[idxObj])/(2*(1-cos(theta))));
        //                     return s;
        //                 }
        // );
        // Sumo las señales de los objetos en cada pixel y theta
        thrust::device_vector<double> s_por_pix(npix*nThetas_b, 0.0);
        dim3 gridSize((npix + NUMTHREADS - 1) / NUMTHREADS, nThetas_b);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas_b, limtheta1_b, steptheta, npix, pixeles_d, exposicion_d, nObj, obj_pos, obj_flujo_aten, thrust::raw_pointer_cast(s_por_pix.data()));
        cudaDeviceSynchronize(); // Asegurar que el kernel se complete antes de continuar
        // auto keys_obj = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {return idx / nObj;});
        // thrust::reduce_by_key(keys_obj, keys_obj + nObj*npix*nThetas_b, s_por_pix_por_obj.begin(), thrust::make_discard_iterator(), s_por_pix.begin());
        // s_por_pix_por_obj.clear(), s_por_pix_por_obj.shrink_to_fit(); // Liberar memoria del vector auxiliar
        // Calculo la normalizacion de la señal
        thrust::device_vector<double> normas(nThetas_b); // Vector para almacenar las normas de s
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {return idx / npix;});
        thrust::reduce_by_key(keys_aux, keys_aux + npix*nThetas_b, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
        end_s = clock();
        tiempo_s += double(end_s - start_s) / CLOCKS_PER_SEC;

        // Calculo la hipotesis n_H1 a testear
        double *normas_ptr = thrust::raw_pointer_cast(normas.data());
        double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());
        start_a = clock();
        for(double bloqueA = 0; bloqueA < nBloquesAlpha; bloqueA++){
            double limalpha1_b = limalpha1 + bloqueA * alphaPorBloque * stepalpha;
            int nAlphas_b = fmin(nAlphas - bloqueA * alphaPorBloque, alphaPorBloque);
            thrust::device_vector<double> TS_por_pix(npixDatos*nThetas_b*nAlphas_b, 0.0); //a partir de aca este npix podria ser npixDatos
            thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(npixDatos*nThetas_b*nAlphas_b),
                            TS_por_pix.begin(),
                            [=] __device__ (int idx) -> double{
                                int idxpix = idx%npixDatos; // Índice del píxel
                                int pix = pixelesDatos_d[idxpix]; // Obtener el índice del píxel real
                                int idxTheta = (idx/npixDatos)%nThetas_b; // Índice de theta
                                int idxAlpha = idx/(npixDatos*nThetas_b); // Índice de alpha
                                double alpha = limalpha1_b + idxAlpha * stepalpha;
                                double norm = normas_ptr[idxTheta]; // Normalizar la señal
                                return (1.0-alpha)*n_H0_d[pix] + alpha*s_por_pix_ptr[pix + idxTheta*npix]/norm;
            });
            // Recorro las muestras
            double *TS_por_pix_ptr = thrust::raw_pointer_cast(TS_por_pix.data());
            start_k = clock();
            for(int bloqueM = 0; bloqueM < nBloquesMuestra; bloqueM++){
                num_it++;
                int nMuestras_b = fmin(kTot - bloqueM * muestrasPorBloque, muestrasPorBloque);
                // Calculo el TS para cada bloque de thetas en cada pixel
                thrust::device_vector<double> TS_por_pix_k(npixDatos*nThetas_b*nAlphas_b*nMuestras_b);
                thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(npixDatos*nThetas_b*nAlphas_b*nMuestras_b),
                                TS_por_pix_k.begin(),
                                [=] __device__ (int idx){
                                    int idxpix = idx % npixDatos; // Índice del píxel
                                    int pix = pixelesDatos_d[idxpix]; // Obtener el índice del píxel real
                                    int idxTheta = (idx/npixDatos)%nThetas_b; // Índice de theta
                                    int idxAlpha = (idx/(npixDatos*nThetas_b))%nAlphas_b; // Índice de alpha
                                    int idxMuestra = idx/(npixDatos*nThetas_b*nAlphas_b) + bloqueM*muestrasPorBloque; // Índice de muestra
                                    double ts;
                                    if(exposicion_d[pix] == 0.0) ts = 0.0;
                                    else ts = 2.0*conteoEventos_d[pix + idxMuestra*npix]*log(TS_por_pix_ptr[idxpix + idxTheta*npixDatos + idxAlpha*npixDatos*nThetas_b]/n_H0_d[pix]);
                                    return ts;
                });
                thrust::device_vector<double> TSs_bloque(nThetas_b*nAlphas_b*nMuestras_b); // Vector para almacenar los resultados del bloque
                auto keys_bloque = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
                    return idx / npixDatos;
                });
                thrust::reduce_by_key(keys_bloque, keys_bloque + npixDatos*nThetas_b*nAlphas_b*nMuestras_b,
                                    TS_por_pix_k.begin(),
                                    thrust::make_discard_iterator(),
                                    TSs_bloque.begin()
                );
                // Busco el maximo en este bloque
                for(int k = 0; k < nMuestras_b; k++){
                    if(k >= kTot) break;                    
                    auto max_iter = thrust::max_element(TSs_bloque.begin() + k*nThetas_b*nAlphas_b, TSs_bloque.begin() + (k+1)*nThetas_b*nAlphas_b);
                    int max_index = max_iter - (TSs_bloque.begin() + k*nThetas_b*nAlphas_b); // Índice del máximo en el bloque
                    double tsmax_b = *max_iter; // Valor del máximo en el bloque
                    double thetamax_b = limtheta1_b + (max_index%nThetas_b)*steptheta; // Calcular theta correspondiente al máximo
                    double alphamax_b = limalpha1_b + (max_index/nThetas_b)*stepalpha; // Calcular alpha correspondiente al máximo
                    int k_muestra = bloqueM * muestrasPorBloque + k; // Índice de la muestra actual
                    if(tsmax_b > tssmax[k_muestra]){ // Si es mayor que el máximo de la muestra, actualizo
                        tssmax[k_muestra] = tsmax_b;
                        thetasmax[k_muestra] = thetamax_b;
                        alphasmax[k_muestra] = alphamax_b;
                    }
                }
                // if(tsmax_b > tsmax){ // Si es mayor que el máximo global, actualizo
                //     tsmax = tsmax_b;
                //     thetamax = thetamax_b;
                //     alphamax = alphamax_b;
                // }
                // // Guardo los ts, thetas y alpha para crear un mapa
                // thrust::host_vector<double> TSs_bloque_h = TSs_bloque;
                // for(int i = 0; i < nThetas_b; i++){
                //     thetas.push_back(limtheta1_b + i * steptheta); // Guardar los thetas del bloque
                //     alphas.push_back(alpha); // Guardar el alpha actual
                //     TSs.push_back(TSs_bloque_h[i]);
                // }
            }
            end_k = clock();
            tiempo_k += double(end_k - start_k) / CLOCKS_PER_SEC;
        }
        end_a = clock();
        tiempo_a += double(end_a - start_a) / CLOCKS_PER_SEC;
    }

    ofstream archivoTSs("Resultados/TSs_5bins.txt");
    archivoTSs << "muestra rango0 rango1 theta alpha TS" << endl;
    for(int k = 0; k < kTot; k++){
        // cout << "Rango: " << rangos[k%nbins][0] << " a " << rangos[k%nbins][1] << "%" << endl;
        // cout << "Muestra " << k/nbins + 1 << ": TS máximo = " << tssmax[k] << ", Theta máximo = " << thetasmax[k] << " grados, Alpha máximo = " << alphasmax[k] << endl;
        archivoTSs << k/nbins + 1 << " " << rangos[k%nbins][0] << " " << rangos[k%nbins][1] << " " << thetasmax[k] << " " << alphasmax[k] << " " << tssmax[k] << endl;
    }
    archivoTSs.close();
    cout << "Resultados guardados en Resultados/TSs_5bins.txt" << endl;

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
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
    cout << "Tiempo en alpha: " << tiempo_a << " segundos." << endl;
    cout << "Tiempo en muestras: " << tiempo_k << " segundos." << endl;
}

struct idxPix{
    int nPix;
    __device__ int operator()(int idx){return idx/nPix;}
};
struct iteradorTS{
    int nPixTot, nPixDatos;
    int *pixeles;
    int nThetas, nAlphas;
    double limalpha1, stepalpha;
    double *normas, *s_por_pix, *n_H0;
    int *conteoEventos;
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
        if(n_H0[pix] == 0.0) ts = 0.0; //creo que esto no hace falta porque los pixeles que paso son todos exposicion != 0
        else ts = 2.0*k*log(((1.0-alpha)*nH0 + alpha*s/norma)/nH0);
        return ts;
    }
};

void SCAN2DCompleto_v2(){
    clock_t start, end;
    start = clock();
    srand(time(NULL));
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

    string archivoModelo = "Modelos/swift_bat_agn/swift_bat_agn";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo);  
    RayosCosmicos evsAuger = cargarEventosAuger("Datos/Xmax_CenA_LH_33He67N.txt");

    // creo una muestra cualquiera para sacar los datos
    RayosCosmicos muestraEventos1 = agruparYTomarMuestra(evsAuger);
    int nAuger = muestraEventos1.n;
    cout << "Eventos Auger: " << nAuger << endl;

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
    int nObj = objetos.n;

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    // Parametros de muestras
    // vector<vector<double>> rangos = {{0.0,100.0}};
    // vector<vector<double>> rangos = {{0.0,100.0/3.0}, {100.0/3.0,200.0/3.0}, {200.0/3.0,100.0}};
    vector<vector<double>> rangos = {{0.0,20.0}, {20.0,40.0}, {40.0,60.0}, {60.0,80.0}, {80.0,100.0}};
    // vector<vector<double>> rangos = {{0.0,10.0},{10.0,20.0},{20.0,30.0},{30.0,40.0},{40.0,50.0},{50.0,60.0},{60.0,70.0},{70.0,80.0},{80.0,90.0},{90.0,100.0}};
    int nbins = rangos.size();
    int nMuestras = 1000;
    int kTot = nMuestras*nbins;
    vector<double> thetasmax(kTot), alphasmax(kTot), tssmax(kTot,-1e10);

    // Calculo la señal de los objetos para todos los thetas y luego recorro alpha (no es facil mandar todo de una ya que ocupa mucha memoria)
    // vector<double> TSs, thetas, alphas;
    clock_t start_s, end_s, start_k, end_k;
    double tiempo_s = 0.0, tiempo_k = 0.0;
    // Sumo las señales de los objetos en cada pixel y theta
    start_s = clock();
    thrust::device_vector<double> s_por_pix(npix*nThetas, 0.0);
    dim3 gridSize((npix + NUMTHREADS - 1) / NUMTHREADS, nThetas);
    precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, npix, pixeles_d, exposicion_d, nObj, obj_pos, obj_flujo_aten, thrust::raw_pointer_cast(s_por_pix.data()));
    cudaDeviceSynchronize(); // Asegurar que el kernel se complete antes de continuar
    // Calculo la normalizacion de la señal
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s
    auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
        return idx / npix;});
    thrust::reduce_by_key(keys_aux, keys_aux + npix*nThetas, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
    end_s = clock();
    tiempo_s = double(end_s - start_s) / CLOCKS_PER_SEC;
    // Recorro las muestras
    start_k = clock();
    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());
    for(int n = 0; n < nMuestras; n++){
        // Creo la muestra
        RayosCosmicos muestraEventos = agruparYTomarMuestra(evsAuger);
        // Les asocio una posicion aleatoria
        // for(int i = 0; i < muestraEventos.n; i++){
        //     coordEsf posTierra = angsIsotropicos(); // coordenadas de incidencia terrestres
        //     muestraEventos.pos[i] = cambioDeCoordenadas(posTierra,"eq","G"); // cambio a galacticas
        // }
        double *pR = new double[muestraEventos.n];
        for(int i = 0; i < muestraEventos.n; i++){
            pR[i] = pseudoRigidez(muestraEventos.E[i], Xmax_a_Xmax19(muestraEventos.E[i], muestraEventos.Xmax[i]));
        }
        vector<pair<double, coordEsf>> eventosConRigidez;
        for (int i = 0; i < muestraEventos.n; i++) {
            eventosConRigidez.push_back({pR[i], muestraEventos.pos[i]});
        }
        sort(eventosConRigidez.begin(), eventosConRigidez.end(), [](const pair<double, coordEsf>& a, const pair<double, coordEsf>& b) {
            return a.first < b.first;
        });
        for(int r = 0; r < rangos.size(); r++){
            int k = n*nbins + r; // Índice de la muestra y rango
            if(k%(kTot/10) == 0) cout << "Progreso: " << (k*100)/kTot << "%" << endl;
            vector<double> rango = rangos[r];
            vector<coordEsf> eventosEnRango;
            int n1 = rango[0]*muestraEventos.n/100.0, n2 = rango[1]*muestraEventos.n/100.0;
            for (int i = n1; i < n2; i++) eventosEnRango.push_back(eventosConRigidez[i].second);
            int *conteoEventos = new int[npix]();
            int npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
            vector<int> pixelesDatos; // Vector para almacenar los pixeles con datos
            for(int i = 0; i < eventosEnRango.size(); i++){
                coordEsf pos = eventosEnRango[i]; // estas coordenadas estan en galacticas
                pos.ang1 = M_PI/2 - pos.ang1; // cambio a esfericas
                int pix = ang2pix(pos, NSIDE);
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
            start_k = clock();
            thrust::device_vector<double> TSs(nThetas*nAlphas);
            thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix{npixDatos}),
                                thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix{npixDatos}),
                                thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS{npix, npixDatos, pixelesDatos_d, nThetas, nAlphas, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos_d}),
                                thrust::make_discard_iterator(),
                                TSs.begin());
            auto max_iter = thrust::max_element(TSs.begin(), TSs.end());
            int max_index = max_iter - TSs.begin(); // Índice del máximo en el bloque
            double tsmax_b = *max_iter; // Valor del máximo en el bloque
            double thetamax_b = limtheta1 + (max_index%nThetas)*steptheta; // Calcular theta correspondiente al máximo
            double alphamax_b = limalpha1 + (max_index/nThetas)*stepalpha; // Calcular alpha correspondiente al máximo
            if(tsmax_b > tssmax[k]){ // Si es mayor que el máximo de la muestra, actualizo
                tssmax[k] = tsmax_b;
                thetasmax[k] = thetamax_b;
                alphasmax[k] = alphamax_b;
            }
            // // Guardo los ts, thetas y alpha para crear un mapa
            // thrust::host_vector<double> TSs_bloque_h = TSs_bloque;
            // for(int i = 0; i < nThetas_b; i++){
            //     thetas.push_back(limtheta1_b + i * steptheta); // Guardar los thetas del bloque
            //     alphas.push_back(alpha); // Guardar el alpha actual
            //     TSs.push_back(TSs_bloque_h[i]);
            // }
            cudaFree(conteoEventos_d);
            cudaFree(pixelesDatos_d);
        }
    }
    end_k = clock();
    tiempo_k = double(end_k - start_k) / CLOCKS_PER_SEC;

    string guardarEn = "Resultados/TSs_5bins_CenA_33He67N.txt";
    ofstream archivoTSs(guardarEn);
    archivoTSs << "muestra rango0 rango1 theta alpha TS" << endl;
    for(int k = 0; k < kTot; k++){
        // cout << "Rango: " << rangos[k%nbins][0] << " a " << rangos[k%nbins][1] << "%" << endl;
        // cout << "Muestra " << k/nbins + 1 << ": TS máximo = " << tssmax[k] << ", Theta máximo = " << thetasmax[k] << " grados, Alpha máximo = " << alphasmax[k] << endl;
        archivoTSs << k/nbins + 1 << " " << rangos[k%nbins][0] << " " << rangos[k%nbins][1] << " " << thetasmax[k] << " " << alphasmax[k] << " " << tssmax[k] << endl;
    }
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
    cout << "Tiempo en senal: " << tiempo_s << " segundos." << endl;
    cout << "Tiempo en muestras: " << tiempo_k << " segundos." << endl;
}

// // Funcion para calcular el mapa suavizado de los objetos del catalogo
// void mapasSuavizadosCatalogo(int nThetas, double *thetas, int npix, int nObj, coordEsf *obj_pos, double *obj_w){
//     // Calculo el mapa del peso total de los objetos del catalogo
//     thrust::device_vector<int> objPix(nObj); //guarda el pixel en el que esta ubicado cada objeto
//     thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nObj),
//                       objPix.begin(),
//                       [=] __device__ (int idx) -> int {
//                           coordEsf pos = obj_pos[idx];
//                           pos = cambioDeCoordenadas(pos,"eq","G");
//                           pos.ang1 = M_PI/2 - pos.ang1; // cambio a esfericas
//                           return ang2pix(pos, NSIDE);
//                       });
//     thrust::sort(objPix.begin(), objPix.end()); // Ordeno para usar un reduce_by_key
//     thrust::sort(obj_w, obj_w + nObj); // Ordeno tambien los pesos de los objetos
//     thrust::device_vector<double> mapaObjetos(npix);
//     thrust::reduce_by_key(objPix.begin(), objPix.end(), obj_w, thrust::make_discard_iterator(), mapaObjetos.begin());
//     // objPix.clear(), objPix.shrink_to_fit(); // Liberar memoria del vector auxiliar
//     // Por cada valor de theta, calculo el suavizado
//     double limtheta1_s = 0.0, limtheta2_s = 180.0, steptheta_s = 0.2; // angulos del suavizado
//     int nThetas_s = (int)((limtheta2_s - limtheta1_s) / steptheta_s) + 1; // +1 para incluir el límite superior
//     thrust::device_vector<double> suavizado(nThetas*nThetas_s, 0.0); // Vector para almacenar el suavizado
//     thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nThetas*nThetas_s),
//                       suavizado.begin(),
//                       [=] __device__ (int idx){
//                         int idxTheta_s = idx%nThetas_s; // Índice del theta suavizado (angulo entre pixeles)
//                         int idxTheta = idx/nThetas_s; // Índice del theta original (angulo de la Fisher-Von Mises)
//                         double theta = thetas[idxTheta]*M_PI/180.0; // Convertir a radianes
//                         double theta_s = (limtheta1_s + idxTheta_s * steptheta_s)*M_PI/180.0; // Angulo de suavizado
//                         return exp(0.5*cos(theta_s)/(1.0-cos(theta)));
//                       }
//     );
// }

using Vec = std::vector<double>;

struct Point {
    Vec x;
    double f;
};

double distance(const Vec& a, const Vec& b) {
    double sum = 0;
    for (size_t i = 0; i < a.size(); i++)
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(sum);
}

Vec operator+(const Vec& a, const Vec& b) {
    Vec result(a.size());
    for (size_t i = 0; i < a.size(); i++) result[i] = a[i] + b[i];
    return result;
}

Vec operator-(const Vec& a, const Vec& b) {
    Vec result(a.size());
    for (size_t i = 0; i < a.size(); i++) result[i] = a[i] - b[i];
    return result;
}

Vec operator*(double s, const Vec& a) {
    Vec result(a.size());
    for (size_t i = 0; i < a.size(); i++) result[i] = s * a[i];
    return result;
}

Vec centroid(const std::vector<Point>& simplex, size_t ignore) {
    Vec c(simplex[0].x.size(), 0.0);
    for (size_t i = 0; i < simplex.size(); ++i) {
        if (i == ignore) continue;
        for (size_t j = 0; j < c.size(); j++)
            c[j] += simplex[i].x[j];
    }
    for (double& val : c) val /= (simplex.size() - 1);
    return c;
}

Point nelder_mead(std::function<double(const Vec&)> f, const Vec& start,
                  double step = 1.0, double tol = 1e-6, int max_iter = 1000,
                  const Vec& lower_bounds = {}, const Vec& upper_bounds = {}) {
    auto clip = [](const Vec& x, const Vec& lb, const Vec& ub) -> Vec {
        Vec res = x;
        for (size_t i = 0; i < x.size(); ++i) {
            if (!lb.empty()) res[i] = std::max(res[i], lb[i]);
            if (!ub.empty()) res[i] = std::min(res[i], ub[i]);
        }
        return res;
    };

    cout << "Iniciando Nelder-Mead con punto inicial: ";
    for (const auto& val : start) cout << val << " ";
    cout << endl;

    size_t n = start.size();
    std::vector<Point> simplex(n + 1);

    // Inicializa el simplex
    simplex[0] = {start, f(start)};
    for (size_t i = 0; i < n; ++i) {
        Vec x = start;
        x[i] += step;
        x = clip(x, lower_bounds, upper_bounds);
        simplex[i + 1] = {x, f(x)};
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        if (iter % (max_iter / 10) == 0)
            cout << "Iteración " << iter + 1 << endl;

        std::sort(simplex.begin(), simplex.end(), [](const Point& a, const Point& b) {
            return a.f < b.f;
        });

        Vec c = centroid(simplex, n);
        Vec xr = clip(c + (c - simplex[n].x), lower_bounds, upper_bounds); // reflexión
        double fr = f(xr);

        if (fr < simplex[0].f) {
            Vec xe = clip(c + 2.0 * (xr - c), lower_bounds, upper_bounds); // expansión
            double fe = f(xe);
            simplex[n] = (fe < fr) ? Point{xe, fe} : Point{xr, fr};
        } else if (fr < simplex[n - 1].f) {
            simplex[n] = {xr, fr};
        } else {
            Vec xc = clip(1.0/2.0*(simplex[n].x + c), lower_bounds, upper_bounds); // contracción
            double fc = f(xc);
            if (fc < simplex[n].f)
                simplex[n] = {xc, fc};
            else {
                // Reducción
                for (size_t i = 1; i < n + 1; ++i) {
                    Vec reduced = clip(simplex[0].x + 0.5 * (simplex[i].x - simplex[0].x), lower_bounds, upper_bounds);
                    simplex[i] = {reduced, f(reduced)};
                }
            }
        }

        if (distance(simplex[0].x, simplex[n].x) < tol)
            break;
    }

    return simplex[0];
}
__global__ void calcularSenalObjetos(double theta, int npix, coordEsf *pixeles, double *w, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s){
    // Calculo la señal de los objetos
    int pix = blockIdx.x * blockDim.x + threadIdx.x; // Índice del píxel
    if(pix >= npix) return; // Verificar límites
    for(int i = 0; i < nObj; i++) s[pix] += w[pix]*obj_flujo_aten[i]*exp(productoPunto(pixeles[pix],obj_pos[i])/(2*(1-cos(theta))));
}
double calcularTS(double theta, double alpha, int npix, coordEsf *pixeles, double *expo, double *n_H0, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, int* conteoEventos){
    thrust::device_vector<double> TS_por_pix(npix, 0.0);
    int numBlocks = (npix + NUMTHREADS - 1) / NUMTHREADS;
    calcularSenalObjetos<<<numBlocks, NUMTHREADS>>>(theta, npix, pixeles, expo, nObj, obj_pos, obj_flujo_aten, thrust::raw_pointer_cast(TS_por_pix.data()));
    cudaDeviceSynchronize();
    double norma = thrust::reduce(TS_por_pix.begin(), TS_por_pix.end(), 0.0);
    double *TS_por_pix_ptr = thrust::raw_pointer_cast(TS_por_pix.data());
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(npix),
                    TS_por_pix.begin(),
                    [=] __device__ (int idx) -> double{
                        int pix = idx%npix; // Índice del píxel
                        return (1.0-alpha)*n_H0[pix] + alpha*TS_por_pix_ptr[pix]/norma;
    });
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(npix),
                    TS_por_pix.begin(),
                    [=] __device__ (int idx){
                        int pix = idx%npix; // Índice del píxel
                        double ts;
                        if(expo[pix] == 0.0) ts = 0.0;
                        else ts = 2.0*conteoEventos[pix]*log(TS_por_pix_ptr[pix]/n_H0[pix]);
                        return ts;
    });
    return thrust::reduce(TS_por_pix.begin(), TS_por_pix.end(), 0.0);
}

void SCAN2D_2(){
    clock_t start, end;
    start = clock();
    srand(time(NULL));
    Mapa exposicion = obtenerMapa(NSIDE);
    convertirCoordenadas(exposicion);
    for(int i = 0; i < exposicion.npix; i++){
        coordEsf pixPos = exposicion.pixeles[i];
        exposicion.valores[i] = expoAuger(cambioDeCoordenadas(pixPos).ang1);
    }
    int npix = exposicion.npix;
    // // Me quedo solo con los pixeles que tienen exposicion
    // for(int i = 0; i < npix; i++){
    //     if(exposicion.valores[i] == 0.0){
    //         exposicion.pixeles[i] = exposicion.pixeles[npix-1];
    //         exposicion.valores[i] = exposicion.valores[npix-1];
    //         npix--;
    //         i--; // Decrementar i para no saltar el siguiente pixel
    //     }
    // }
    cout << "Número de píxeles: " << npix << endl;

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    string archivoModelo = "Modelos/swift_bat_agn/swift_bat_agn";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo);  
    RayosCosmicos evsAuger = cargarEventosAuger("Datos/Xmax_iso_LH.txt");

    // creo una muestra cualquiera para sacar los datos
    RayosCosmicos muestraEventos1 = agruparYTomarMuestra(evsAuger);
    int nAuger = muestraEventos1.n;
    cout << "Eventos Auger: " << nAuger << endl;

    // Paso a device
    coordEsf *pixeles_d;
    CUDA_CALL(cudaMalloc((void**)&pixeles_d, npix*sizeof(coordEsf)));
    CUDA_CALL(cudaMemcpy(pixeles_d, exposicion.pixeles, npix*sizeof(coordEsf), cudaMemcpyHostToDevice));
    double *exposicion_d;
    cudaMalloc((void**)&exposicion_d, npix*sizeof(double));
    cudaMemcpy(exposicion_d, exposicion.valores, npix*sizeof(double), cudaMemcpyHostToDevice);
    delete[] exposicion.pixeles; 
    delete[] exposicion.valores;
    // int *conteoEventos_d;
    // cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    // cudaMemcpy(conteoEventos_d, conteoEventos, npix*sizeof(int), cudaMemcpyHostToDevice);
    // delete[] conteoEventos;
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
    int nObj = objetos.n;

    // Parametros de muestras
    // vector<vector<double>> rangos = {{0.0,100.0}};
    vector<vector<double>> rangos = {{0.0,10.0},{10.0,20.0},{20.0,30.0},{30.0,40.0},{40.0,50.0},{50.0,60.0},{60.0,70.0},{70.0,80.0},{80.0,90.0},{90.0,100.0}};
    int nbins = rangos.size();
    int nMuestras = 1;
    int kTot = nMuestras*nbins;
    vector<double> thetasmax(kTot), alphasmax(kTot), tssmax(kTot,-1e10);

    for(int m = 0; m < nMuestras; m++){
        RayosCosmicos muestraEventos = agruparYTomarMuestra(evsAuger);
        // Les asocio una posicion aleatoria
        for(int i = 0; i < muestraEventos.n; i++){
            coordEsf posTierra = angsIsotropicos(); // coordenadas de incidencia terrestres
            muestraEventos.pos[i] = cambioDeCoordenadas(posTierra,"eq","G"); // cambio a galacticas
        }
        double *pR = new double[muestraEventos.n];
        for(int i = 0; i < muestraEventos.n; i++){
            pR[i] = pseudoRigidez(muestraEventos.E[i], Xmax_a_Xmax19(muestraEventos.E[i], muestraEventos.Xmax[i]));
        }
        vector<pair<double, coordEsf>> eventosConRigidez;
        for (int i = 0; i < muestraEventos.n; i++) {
            eventosConRigidez.push_back({pR[i], muestraEventos.pos[i]});
        }
        sort(eventosConRigidez.begin(), eventosConRigidez.end(), [](const pair<double, coordEsf>& a, const pair<double, coordEsf>& b) {
            return a.first < b.first;
        });
        for(int r = 0; r < rangos.size(); r++){
            cout << "Muestra " << m + 1 << ", Rango " << rangos[r][0] << "-" << rangos[r][1] << "%: Procesando..." << endl;
            int k = m*nbins + r; // indice de la muestra total
            vector<double> rango = rangos[r];
            vector<coordEsf> eventosEnRango;
            int n1 = rango[0]*muestraEventos.n/100.0, n2 = rango[1]*muestraEventos.n/100.0;
            for (int i = n1; i < n2; i++) eventosEnRango.push_back(eventosConRigidez[i].second);
            int *conteoEventos = new int[npix]();
            for(int i = 0; i < eventosEnRango.size(); i++){
                coordEsf pos = eventosEnRango[i]; // estas coordenadas estan en galacticas
                // pos = cambioDeCoordenadas(pos,"eq","G");
                pos.ang1 = M_PI/2 - pos.ang1; // cambio a esfericas
                int pix = ang2pix(pos, NSIDE);
                conteoEventos[pix]++;
            }
            int *conteoEventos_d;
            cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
            cudaMemcpy(conteoEventos_d, conteoEventos, npix*sizeof(int), cudaMemcpyHostToDevice);
            delete[] conteoEventos;
            auto f = [&](const Vec& params) -> double {
                double theta = params[0];
                double alpha = params[1];
                return calcularTS(theta, alpha, npix, pixeles_d, exposicion_d, n_H0_d, nObj, obj_pos, obj_flujo_aten, conteoEventos_d);
            };
            cout << "Muestra " << m + 1 << ", Rango " << rango[0] << "-" << rango[1] << "%: Ejecutando Nelder-Mead..." << endl;
            Vec params = {ang_a_rad(10.0), 0.5}; // Valores iniciales de theta y alpha
            Point result = nelder_mead(f, params, 1.0, 1e-2, 1000,
                                       {ang_a_rad(3.0), ang_a_rad(90.0)}, {0.0, 1.0}); // Límite superior de alpha ajustado a 1.0
            cout << "Muestra " << m + 1 << ", Rango " << rango[0] << "-" << rango[1] << "%: Nelder-Mead finalizado." << endl;
            double theta_max = result.x[0];
            double alpha_max = result.x[1];
            double ts_max = result.f; // Valor máximo de TS encontrado
            thetasmax[k] = theta_max;
            alphasmax[k] = alpha_max;
            tssmax[k] = ts_max; // Almaceno el TS máximo encontrado
            cout << "Muestra " << m + 1 << ", Rango " << rango[0] << "-" << rango[1] << "%: TS máximo = " << ts_max 
                 << ", Theta máximo = " << theta_max << " grados, Alpha máximo = " << alpha_max << endl;
        } 
    }

    // ofstream archivoTSs("Resultados/TSs2.txt");
    // archivoTSs << "muestra rango0 rango1 theta alpha TS" << endl;
    // for(int k = 0; k < kTot; k++){
    //     // cout << "Rango: " << rangos[k%nbins][0] << " a " << rangos[k%nbins][1] << "%" << endl;
    //     // cout << "Muestra " << k/nbins + 1 << ": TS máximo = " << tssmax[k] << ", Theta máximo = " << thetasmax[k] << " grados, Alpha máximo = " << alphasmax[k] << endl;
    //     archivoTSs << k/nbins + 1 << " " << rangos[k%nbins][0] << " " << rangos[k%nbins][1] << " " << thetasmax[k] << " " << alphasmax[k] << " " << tssmax[k] << endl;
    // }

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

int main(){
    SCAN2DCompleto_v2();

    return 0;
}