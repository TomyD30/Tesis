#include <iostream>
#include <fstream>
#include <vector>
#include <sstream>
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

int main(){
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

    Objetos objetos = cargarModelo("Modelos/swift_bat_agn/swift_bat_agn_threshold38");
    RayosCosmicos evsAuger = cargarEventosAuger("Datos/Xmax_iso_LH.txt");

    // creo una muestra cualquiera para sacar los datos
    RayosCosmicos muestraEventos = agruparYTomarMuestra(evsAuger);
    int nAuger = muestraEventos.n;
    cout << "Eventos Auger: " << nAuger << endl;
    // Asocio las posiciones a un pixel
    int *conteoEventos = new int[npix]();
    for(int i = 0; i < nAuger; i++){
        coordEsf pos = muestraEventos.pos[i];
        pos = cambioDeCoordenadas(pos,"eq","G");
        pos.ang1 = M_PI/2 - pos.ang1; // cambio a esfericas
        int pix = ang2pix(pos, NSIDE);
        conteoEventos[pix]++;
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
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    cudaMemcpy(conteoEventos_d, conteoEventos, npix*sizeof(int), cudaMemcpyHostToDevice);
    delete[] conteoEventos;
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

    double limtheta1 = 3.0, limtheta2 = 30.0, steptheta = 0.02;
    double limalpha1 = 0.0, limalpha2 = 0.5, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    // Didivo en bloques de 10 thetas por vez
    // double *TSs;
    // cudaMalloc((void**)&TSs, num_elements*sizeof(double));
    // thrust::device_vector<double> TSs(numElements); // Vector para almacenar los resultados de TSs
    // Divido el scan en theta en bloques y recorro todos los alphas posible (no es facil mandar todo de una ya que ocupa mucha memoria)
    vector<double> TSs, thetas, alphas;
    int thetaPorBloque = 10;
    int nBloques = (nThetas + thetaPorBloque-1) / thetaPorBloque;
    double thetamax, alphamax, tsmax = -1e10;
    clock_t start1, end1;
    double tiempo1 = 0.0;
    for(int bloque = 0; bloque < nBloques; bloque++){
        double limtheta1_b = limtheta1 + bloque * thetaPorBloque * steptheta;
        double limtheta2_b = fmin(limtheta1 + (bloque + 1) * thetaPorBloque * steptheta, limtheta2);
        int nThetas_b = fmin(nThetas - bloque * thetaPorBloque, thetaPorBloque);
        // thrust::device_vector<double> TS_por_pix(npix*nThetas_b,0.0);
        thrust::device_vector<double> s_por_pix_por_obj(nObj*npix*nThetas_b,0.0);
        // Primero calculo la señal por cada objeto por separado
        start1 = clock();
        thrust::transform(thrust::make_counting_iterator(0),thrust::make_counting_iterator(nObj*npix*nThetas_b), s_por_pix_por_obj.begin(),
                        [=] __device__ (int idx) -> double{
                            int idxObj = idx%nObj; // Índice del objeto
                            int pix = (idx/nObj) % npix; // Índice del píxel
                            int idxTheta = idx/(nObj*npix); // Índice de theta en el bloque
                            double theta = limtheta1_b + idxTheta * steptheta;
                            theta *= M_PI/180.0;
                            double s = exposicion_d[pix]*obj_flujo_aten[idxObj]*exp(productoPunto(pixeles_d[pix],obj_pos[idxObj])/(2*(1-cos(theta))));
                            return s;
                        }
        );
        // Sumo las señales de los objetos en cada pixel y theta
        auto keys_obj = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / nObj;
        });
        thrust::device_vector<double> s_por_pix(npix*nThetas_b,0.0);
        thrust::reduce_by_key(keys_obj, keys_obj + nObj*npix*nThetas_b, s_por_pix_por_obj.begin(), thrust::make_discard_iterator(), s_por_pix.begin());
        s_por_pix_por_obj.clear(), s_por_pix_por_obj.shrink_to_fit(); // Liberar memoria del vector auxiliar
        end1 = clock();
        tiempo1 += double(end1 - start1) / CLOCKS_PER_SEC;
        thrust::device_vector<double> normas(nThetas_b); // Vector para almacenar las normas de s
        // auto it = thrust::make_counting_iterator(0);
        auto keys_aux = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
            return idx / npix; // Clave para reduce_by_key
        });
        // thrust::device_vector<int> keys_aux(npix*nThetas_b); // Claves para reduce_by_key
        // thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(npix*nThetas_b),
                        //   keys_aux.begin(), [=] __device__ (int idx) -> int {
                            // return idx / npix; // Clave para reduce_by_key
        // });
        thrust::reduce_by_key(keys_aux, keys_aux + npix*nThetas_b, s_por_pix.begin(), thrust::make_discard_iterator(), normas.begin());
        // keys_aux.clear(), keys_aux.shrink_to_fit();
        // Calculo la hipotesis n_H1 a testear
        double *normas_ptr = thrust::raw_pointer_cast(normas.data());
        double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());
        for(double alpha = limalpha1; alpha <= limalpha2; alpha += stepalpha){
            thrust::device_vector<double> TS_por_pix(npix*nThetas_b, 0.0);
            thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(npix*nThetas_b),
                            TS_por_pix.begin(),
                            [=] __device__ (int idx) -> double{
                                int pix = idx%npix; // Índice del píxel
                                int idxTheta = idx/npix; // Índice de theta
                                double norm = normas_ptr[idxTheta]; // Normalizar la señal
                                return (1.0-alpha)*n_H0_d[pix] + alpha*s_por_pix_ptr[pix + idxTheta*npix]/norm;
            });
            // Creo muestras aleatorias
            // Calculo el TS para cada bloque de thetas en cada pixel
            double *TS_por_pix_ptr = thrust::raw_pointer_cast(TS_por_pix.data());
            thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(npix*nThetas_b),
                            TS_por_pix.begin(),
                            [=] __device__ (int idx){
                                int pix = idx % npix; // Índice del píxel
                                int idxTheta = idx / npix; // Índice de theta
                                double ts;
                                if(exposicion_d[pix] == 0.0) ts = 0.0;
                                else ts = 2.0*conteoEventos_d[pix]*log(TS_por_pix_ptr[pix + idxTheta*npix]/n_H0_d[pix]);
                                return ts;
            });
            thrust::device_vector<double> TSs_bloque(nThetas_b); // Vector para almacenar los resultados del bloque
            auto keys_bloque = thrust::make_transform_iterator(thrust::make_counting_iterator(0), [=] __device__ (int idx) -> int {
                return idx / npix; // Clave para reduce_by_key
            });
            thrust::reduce_by_key(keys_bloque, keys_bloque + nThetas_b * npix,
                                TS_por_pix.begin(),
                                thrust::make_discard_iterator(),
                                TSs_bloque.begin()
            ); 
            // Busco el maximo en este bloque
            auto max_iter = thrust::max_element(TSs_bloque.begin(), TSs_bloque.end());
            int max_index = max_iter - TSs_bloque.begin(); // Índice del máximo en el bloque
            double tsmax_b = *max_iter; // Valor del máximo en el bloque
            double thetamax_b = limtheta1_b + (max_index / nThetas_b) * steptheta; // Calcular theta correspondiente al máximo
            //! creo que siempre me tira el theta mas chico del bloque revisar
            double alphamax_b = alpha; // El alpha es el mismo para todos los thetas en el bloque
            if(tsmax_b > tsmax){ // Si es mayor que el máximo global, actualizo
                tsmax = tsmax_b;
                thetamax = thetamax_b;
                alphamax = alphamax_b;
            }
            // Guardo los ts, thetas y alpha para crear un mapa
            thrust::host_vector<double> TSs_bloque_h = TSs_bloque;
            for(int i = 0; i < nThetas_b; i++){
                thetas.push_back(limtheta1_b + i * steptheta); // Guardar los thetas del bloque
                alphas.push_back(alpha); // Guardar el alpha actual
                TSs.push_back(TSs_bloque_h[i]);
            }
        }
    }

    cout << "Máximo TS encontrado: " << tsmax << endl;
    cout << "Theta máximo: " << thetamax << " grados" << endl;    
    cout << "Alpha máximo: " << alphamax << endl;

    // Copio el mapa en un archivo
    // ofstream salida("Resultados/TSs.txt");
    // salida << "theta alpha TS" << endl;
    // for(size_t i = 0; i < TSs.size(); i++){
    //     salida << thetas[i] << " " << alphas[i] << " " << TSs[i] << endl;
    // }

    end = clock();
    double tiempo = double(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << tiempo << " segundos." << endl;
    cout << "Tiempo en senal: " << tiempo1 << " segundos." << endl;

    return 0;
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


