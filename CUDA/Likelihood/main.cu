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

// Exposicion de Auger
double latPA = -35.23*M_PI/180;
double expoAuger(double dec, double theta_max = 60.0*M_PI/180){
    double arg = (cos(theta_max)-sin(latPA)*sin(dec))/(cos(latPA)*cos(dec));
    double hm = acos(fmax(-1.0, fmin(1.0, arg))); 
    return cos(latPA)*cos(dec)*sin(hm) + hm*sin(latPA)*sin(dec);
}

struct Mapa{
    int npix;
    coordEsf *pixeles;
    double *valores;
};

Mapa obtenerMapa(int nside){
    int npix = 12*nside*nside; // Número total de píxeles
    coordEsf *pixeles = new coordEsf[npix];
    for(int i = 0; i < npix ; i++) pixeles[i] = pix2ang(i,nside), pixeles[i].ang1 = M_PI/2 - pixeles[i].ang1; // Convierto a coordenadas celestes, despues si quiero eq o gal es por interpretacion
    double *valores = new double[npix]();
    return {npix,pixeles,valores};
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

Objetos cargarModelo(string archivo, string coordA, string coordF, string unit){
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

struct RayoCosmico{
    unsigned long id;
    coordEsf posTierra;
    float E;
    float th;
};
struct RayosCosmicos{
    int n;
    unsigned long *id;
    coordEsf *posTierra;
    float *E;
    float *th;
};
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
        coordEsf pos = {dec,ra};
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
RayosCosmicos cargarDatosAuger_porRigidez(string NarchivoAuger, float Rth, string coordA, string coordF, string unit, bool hor){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    unsigned long id = 1;
    int Z;
    float ra, dec, th, E, Xmax;
    vector<RayoCosmico> aux;
    int nAuger = 0;
    while(archivoAuger >> id >> ra >> dec >> E >> th >> Z >> Xmax){
        if(E < Rth*Z) continue;
        if(!hor) if(unit == "deg") if(th > 60.0) continue;
        nAuger++;
        if(unit == "deg") ra *= M_PI/180.0, dec *= M_PI/180.0, th *= M_PI/180.0;
        coordEsf pos = {dec,ra};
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

struct resultTS{
    double tsmax;
    double thetamax;
    double alphamax;
};

resultTS calcularTSmax(int npix, int npixDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *normas_ptr, double *s_por_pix_ptr, double *n_H0_d, int *conteoEventos, int *pixelesDatos)
{
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix{npixDatos}),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix{npixDatos}),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS{npix, npixDatos, pixelesDatos, nThetas, nAlphas, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos}),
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
    thrust::reduce_by_key(thrust::make_transform_iterator(thrust::make_counting_iterator(0), idxPix{npixDatos}),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(nThetas*nAlphas*npixDatos), idxPix{npixDatos}),
                        thrust::make_transform_iterator(thrust::make_counting_iterator(0), iteradorTS{npix, npixDatos, pixelesDatos, nThetas, nAlphas, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d, conteoEventos}),
                        thrust::make_discard_iterator(),
                        TSs.begin());
}

void SCAN2DCompleto_v2(){
    clock_t start, end;
    start = clock();
    srand(time(NULL));
    Mapa exposicion = obtenerMapa(NSIDE);
    for(int i = 0; i < exposicion.npix; i++){
        coordEsf pixPos = exposicion.pixeles[i];
        exposicion.valores[i] = expoAuger(cambioDeCoordenadas(pixPos,"gal","eq").ang1, 80.0*M_PI/180.0);
    }
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    string modelo = "2mass_hyperleda";

    string archivoModelo = "Modelos/" + modelo + "/" + modelo + "_EPO1st_Rth6";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");
    RayosCosmicos evsAuger = cargarDatosAuger_porRigidez("Datos/2022_38EeV_Xmax.dat", 6.0, "eq", "gal", "deg", true);

    evsAuger = agruparYTomarMuestra(evsAuger);

    int nAuger = evsAuger.n;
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

    thrust::host_vector<double> s_por_pix_h = s_por_pix;
    ofstream archivoSenal("Resultados/Rth6/" + modelo + "_senal.txt");
    for(int i = npix*(10-1); i < npix*10; i++) archivoSenal << s_por_pix_h[i] << endl;
    archivoSenal.close();

    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());
    int *conteoEventos = new int[npix]();
    int npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
    vector<int> pixelesDatos; // Vector para almacenar los pixeles con datos
    for(int i = 0; i < evsAuger.n; i++){
        coordEsf pos = evsAuger.posTierra[i]; // estas coordenadas estan en galacticas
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
    ofstream salida("Resultados/Rth6/" + modelo + "_mapaTSs.txt");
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

    string guardarEn = "Resultados/Rth6/" + modelo + ".txt";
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

int main(){
    SCAN2DCompleto_v2();

    return 0;
}