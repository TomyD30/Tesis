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

#include "../Utilidades/healpix.cuh"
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
    for(int i = 0; i < npix ; i++) pixeles[i] = pix2ang(i), pixeles[i].ang2 = M_PI/2 - pixeles[i].ang2; // Convierto a coordenadas celestes, despues si quiero eq o gal es por interpretacion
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
    phi = 2 * M_PI * r1; //u uniforme en [0, 2pi]
    //eligo entre cascadas verticales o inclinadas
    // por ahora solo verticales
    theta = (sin(theta_maxV)*sin(theta_maxV)-sin(theta_minV)*sin(theta_minV))*r2 + sin(theta_minV)*sin(theta_minV);
    // if(r3 < f) theta = (sin(theta_maxV)*sin(theta_maxV)-sin(theta_minV)*sin(theta_minV))*r2 + sin(theta_minV)*sin(theta_minV);
    // else theta = (sin(theta_maxI)*sin(theta_maxI)-sin(theta_minI)*sin(theta_minI))*r2 + sin(theta_minI)*sin(theta_minI);
    theta = asin(sqrt(theta));
    delta = declinacion(theta, phi);
    alpha = 2 * M_PI * r4; //dist uniforme en [0, 2pi]
    coordEsf posTierra = {alpha, delta};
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
        exposicion.valores[i] = expoAuger(cambioDeCoordenadas(pixPos,"gal","eq").ang2, 80.0*M_PI/180.0);
    }
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    string modelo = "swift_bat_agn"; // 2mass_hyperleda | fermi_lat_agn | sbg | swift_bat_agn

    string archivoModelo = "Modelos/" + modelo + "/SwiftBAT105_R7.3.dat";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");
    // RayosCosmicos evsAuger = cargarDatosAuger_porRigidez("Datos/2022_38EeV_100He.dat", 20.0, "eq", "gal", "deg", true);
    RayosCosmicos evsAuger = cargarDatosAuger("../../Datos/datos2022_38EeV.dat", 38.0, "eq", "gal", "deg", true);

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

    thrust::host_vector<double> s_por_pix_h = s_por_pix;
    ofstream archivoSenal("Resultados/R7.3/" + modelo + "_senal.txt");
    double thetaAGuardar = 15.0;
    int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
    for(int i = npix*(idxThetaAGuardar-1); i < npix*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
    archivoSenal.close();
    cout << "Señal con theta=" << thetaAGuardar << " guardada en Resultados/R7.3/" + modelo + "_senal.txt" << endl;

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
    ofstream salida("Resultados/R7.3/" + modelo + "_mapaTSs.txt");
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

    string guardarEn = "Resultados/R7.3/" + modelo + ".txt";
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

// para generacion de escenarios
void estudiarEscenario(){
    clock_t start, end;
    start = clock();
    srand(time(NULL));
    //Cargo datos de energia y Z
    ifstream archivo("Escenarios/swift_bat_agn_CF2023.csv");
    if(!archivo.is_open()){
        cout << "No se pudo abrir el archivo del Auger con Z" << endl;
        exit(1);
    }
    float E;
    int Z;
    double p;
    vector<float> energias;
    vector<int> cargas;
    vector<double> probs;
    while(archivo >> E >> Z >> p){
        energias.push_back(E);
        cargas.push_back(Z);
        probs.push_back(p);
    }

    int nAuger = 1803;
    float alpha = 0.084;
    int nCenA = (int)(nAuger*alpha);
    coordEsf posCenA = {ang_a_rad(201.37), ang_a_rad(-43.02)}; //coords ecuatoriales
    int nIso = nAuger - nCenA;
    cout << "nCenA: " << nCenA << ", nIso: " << nIso << endl;

    random_device rd;
    mt19937 gen(rd());

    discrete_distribution<> dist(probs.begin(), probs.end());

    Mapa exposicion = obtenerMapa(NSIDE);
    for(int i = 0; i < exposicion.npix; i++){
        coordEsf pixPos = exposicion.pixeles[i];
        exposicion.valores[i] = expoAuger(cambioDeCoordenadas(pixPos,"gal","eq").ang2, 80.0*M_PI/180.0);
    }
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    string modelo = "swift_bat_agn"; // 2mass_hyperleda | fermi_lat_agn | sbg | swift_bat_agn

    string archivoModelo = "Modelos/" + modelo + "/swift_bat_agn_threshold38";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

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
    // ofstream archivoSenal("test_" + modelo + "_senal.txt");
    // double thetaAGuardar = 15.0;
    // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
    // for(int i = npix*(idxThetaAGuardar-1); i < npix*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
    // archivoSenal.close();
    // cout << "Señal con theta=" << thetaAGuardar << " guardada en test_" + modelo + "_senal.txt" << endl;

    double *normas_ptr = thrust::raw_pointer_cast(normas.data());
    double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

    ofstream resultadosMuestras("test2.dat");
    int nMuestras = 1000;
    RayosCosmicos2 muestra;
    muestra.n = nAuger;
    muestra.posTierra = new coordEsf[nAuger];
    muestra.E = new float[nAuger];
    muestra.Z = new int[nAuger];
    int *conteoEventos = new int[npix]();
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas, 0.0); //voy a ver si tiene sentido promediar los TSs
    for(int n = 0; n < nMuestras; n++){
        if(n % (nMuestras/10) == 0){
            cout << "Muestra " << n << " de " << nMuestras << endl;
            cout << "Tiempo hasta ahora: " << double(clock() - start) / CLOCKS_PER_SEC << " segundos." << endl;
        }
        for (int i = 0; i < nIso; ++i){
            int idx = dist(gen);
            muestra.posTierra[i] = cambioDeCoordenadas(angsIsotropicos(),"eq","gal");
            muestra.E[i] = energias[idx];
            muestra.Z[i] = cargas[idx];
        }
        for (int i = nIso; i < nAuger; ++i){
            int idx = dist(gen);
            // Posicion de Cen A en galacticas
            // Genero un angulo aleatorio con una gaussiana de sigma 10 grados alrededor de Cen A
            // normal_distribution<> d(0, 10.0*M_PI/180.0);
            // float dtheta = d(gen);
            muestra.E[i] = energias[idx];
            muestra.Z[i] = cargas[idx];
            // float dtheta = ang_a_rad(11.45)*33/(muestra.E[i]/muestra.Z[i]);
            float dtheta = ang_a_rad(16.2);
            float dphi = 2*M_PI*(1.0*rand()/RAND_MAX);
            coordEsf pos = {posCenA.ang1 + dtheta*cos(dphi), posCenA.ang2 + dtheta*sin(dphi)}; // me parece que es una aprox esta forma que funciona bien para angulos chicos, deberia chequear que no salga del rango tambien?
            muestra.posTierra[i] = cambioDeCoordenadas(pos,"eq","gal");
        }
        // resultTS resultado = calcularTS(muestra, npix, nThetas, nAlphas, limtheta1, steptheta, limalpha1, stepalpha, normas_ptr, s_por_pix_ptr, n_H0_d);
        fill(conteoEventos, conteoEventos + npix, 0);
        int npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
        vector<int> pixelesDatos; // Vector para almacenar los pixeles con datos
        for(int i = 0; i < muestra.n; i++){
            coordEsf pos = muestra.posTierra[i]; // estas coordenadas estan en galacticas
            int pix = ang2pix(pos, true);
            conteoEventos[pix]++;
            if(conteoEventos[pix] == 1){
                npixDatos++;
                pixelesDatos.push_back(pix);
            }
        }
        cudaMemcpy(conteoEventos_d, conteoEventos, npix*sizeof(int), cudaMemcpyHostToDevice);
        int *pixelesDatos_d;
        cudaMalloc((void**)&pixelesDatos_d, npixDatos*sizeof(int));
        cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice);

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
        cudaFree(pixelesDatos_d);
        thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());
    }
    resultadosMuestras.close();

    ofstream archivoTSpromedio("test2_promedio.dat");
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
    {"H", 1}, {"He", 2}, {"N", 11}, {"Si", 14}, {"Fe", 26}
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
void porRigidez(){
    clock_t start, end;
    start = clock();
    auto seedInicial = time(NULL);
    srand(seedInicial);

    string modelo = "swift_bat_agn"; // 2mass_hyperleda | fermi_lat_agn | sbg | swift_bat_agn

    //Cargo las abundancias para la parte ISO
    Abundancias abundanciasISO;
    cargarAbundancias("Escenarios/Abundancias/CF2023.dat", abundanciasISO);

    //Cargo la parte del catalogo
    Abundancias abundanciasCatalogo;
    cargarAbundancias("Escenarios/Abundancias/" + modelo + "_HECF2023.dat", abundanciasCatalogo);

    RayosCosmicos evsAuger = cargarDatosAuger("../../Datos/datos2022_38EeV.dat", 38.0, "eq", "gal", "deg", true);

    int nAuger = evsAuger.n;
    float alpha = 0.084;
    int nCenA = (int)(nAuger*alpha);
    coordEsf posCenA = {ang_a_rad(201.37), ang_a_rad(-43.02)}; //coords ecuatoriales
    int nIso = nAuger - nCenA;
    cout << "nCenA: " << nCenA << ", nIso: " << nIso << endl;

    vector<float> energiasAuger(nAuger);
    for(int i = 0; i < nAuger; i++) energiasAuger[i] = evsAuger.E[i];

    // genero las muestras
    int nMuestras = 1000;

    random_device rd;
    mt19937 gen(rd());

    clock_t start_m, end_m;
    start_m = clock();
    vector<vector<RCDet>> muestras(nMuestras, vector<RCDet>(nAuger));
    for(int n = 0; n < nMuestras; n++){
        shuffle(energiasAuger.begin(), energiasAuger.end(), gen);
        vector<RCDet> &muestra = muestras[n];
        float E;
        int Z;
        coordEsf pos;
        for (int i = 0; i < nIso; ++i){
            E = energiasAuger[i];
            Z = calcularZ(E, abundanciasISO, gen);
            pos = angsIsotropicos();
            muestra[i] = {cambioDeCoordenadas(pos,"eq","gal"), E, Z};
        }
        for (int i = nIso; i < nAuger; ++i){
            E = energiasAuger[i];
            Z = calcularZ(E, abundanciasCatalogo, gen);
            // Posicion de Cen A en galacticas
            // Genero un angulo aleatorio con una gaussiana de sigma 10 grados alrededor de Cen A
            // normal_distribution<> d(0, 10.0*M_PI/180.0);
            // float dtheta = d(gen);
            float dtheta = ang_a_rad(11.45)*33/(E/Z);
            // float dtheta = ang_a_rad(16.2);
            float dphi = 2*M_PI*(1.0*rand()/RAND_MAX);
            coordEsf pos = {posCenA.ang1 + dtheta*cos(dphi), posCenA.ang2 + dtheta*sin(dphi)}; // me parece que es una aprox esta forma que funciona bien para angulos chicos, deberia chequear que no salga del rango tambien?
            muestra[i] = {cambioDeCoordenadas(pos,"eq","gal"), E, Z};
        }
        sort(muestra.begin(), muestra.end(), [](const RCDet &a, const RCDet &b) {
            return a.E/a.Z > b.E/b.Z; //ordeno por rigidez
        });
    }
    end_m = clock();
    double tiempo_m = double(end_m - start_m) / CLOCKS_PER_SEC;
    cout << "Tiempo de creacion de muestras: " << tiempo_m << " segundos." << endl;

    Mapa exposicion = obtenerMapa(NSIDE);
    for(int i = 0; i < exposicion.npix; i++){
        coordEsf pixPos = exposicion.pixeles[i];
        exposicion.valores[i] = expoAuger(cambioDeCoordenadas(pixPos,"gal","eq").ang2, 80.0*M_PI/180.0);
    }
    int npix = exposicion.npix;
    cout << "Número de píxeles: " << npix << endl;

    // Con la exposicion, precalculo la hipotesis nula
    // Calculo de la hipotesis nula: distribucion isotropica del flujo de los RC
    double* n_H0 = new double[npix]; //! esto me convendria hacerlo en device de una
    double norm = sumar(exposicion.valores,npix);
    for(int i = 0; i < npix; i++) n_H0[i] = exposicion.valores[i]/norm;

    // Precargo posiciones del modelo
    string archivoModelo = "Modelos/" + modelo + "/swift_bat_agn";
    cout << "Cargando modelo de objetos: " << archivoModelo << endl;
    Objetos objetos = cargarModelo(archivoModelo, "eq", "gal", "deg");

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

    double limtheta1 = 3.0, limtheta2 = 90.0, steptheta = 0.2;
    double limalpha1 = 0.002, limalpha2 = 1.0, stepalpha = 0.002;
    int nThetas = (int)((limtheta2 - limtheta1) / steptheta) + 1; // +1 para incluir el límite superior
    int nAlphas = (int)((limalpha2 - limalpha1) / stepalpha) + 1; // +1 para incluir el límite superior
    // int numElements = nThetas * nAlphas; // Número total de elementos en TSs
    cout << "--- Scan 2D ---" << endl;
    cout << "Theta: " << limtheta1 << " a " << limtheta2 << " grados, paso: " << steptheta << " grados (n = " << nThetas << ")" << endl; 
    cout << "Alpha: " << limalpha1 << " a " << limalpha2 << ", paso: " << stepalpha << " (n = " << nAlphas << ")" << endl;

    // Declaraciones previas
    int *conteoEventos = new int[npix]();
    int *conteoEventos_d;
    cudaMalloc((void**)&conteoEventos_d, npix*sizeof(int));
    thrust::device_vector<double> TSs(nThetas*nAlphas);
    thrust::device_vector<double> TSs_promedio(nThetas*nAlphas); //voy a ver si tiene sentido promediar los TSs

    vector<float> percentiles = {0.0, 50.0};
    vector<string> archivosPorRigidez = {
        "Modelos/" + modelo + "/swift_bat_agn",
        // "Modelos/" + modelo + "/porRigidez/HECF2023_10.00R.dat",
        "Modelos/" + modelo + "/porRigidez/HECF2023_50.00R.dat"
        // "Modelos/" + modelo + "/porRigidez/HECF2023_90.00R.dat"
    };

    double *obj_flujo_aten;
    cudaMalloc((void**)&obj_flujo_aten, nObj*sizeof(double));
    thrust::device_vector<double> s_por_pix(npix*nThetas);
    thrust::device_vector<double> normas(nThetas); // Vector para almacenar las normas de s
    // vector<thrust::device_vector<double>> s_por_pix_por_perc;
    // vector<thrust::device_vector<double>> normas_por_perc;
    for(int p = 0; p < percentiles.size(); p++){
        cout << "Calculando para percentil " << percentiles[p] << " de la rigidez..." << endl;
        //Cargo el modelo correspondiente al percentil
        Objetos objetos2 = cargarModelo(archivosPorRigidez[p], "eq", "gal", "deg"); //podria aprovechar aca y solo cambiar el flujo y no cargar todo de nuevo

        cudaMemcpy(obj_flujo_aten, objetos2.flujo_aten, objetos2.n*sizeof(double), cudaMemcpyHostToDevice);
        delete[] objetos2.flujo_aten;
        clock_t start_s, end_s;
        // Sumo las señales de los objetos en cada pixel y theta
        start_s = clock();
        thrust::fill(s_por_pix.begin(), s_por_pix.end(), 0.0);
        dim3 gridSize((npix + NUMTHREADS - 1) / NUMTHREADS, nThetas);
        precalcularSenalObjetos<<<gridSize, NUMTHREADS>>>(nThetas, limtheta1, steptheta, npix, pixeles_d, exposicion_d, nObj, obj_pos, obj_flujo_aten, thrust::raw_pointer_cast(s_por_pix.data()));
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
        double *normas_ptr = thrust::raw_pointer_cast(normas.data());
        double *s_por_pix_ptr = thrust::raw_pointer_cast(s_por_pix.data());

        // thrust::host_vector<double> s_por_pix_h = s_por_pix;
        // ofstream archivoSenal("Resultados/porRigidez/" + to_string(percentiles[p]) + "R_test2_" + modelo + "_senal.txt");
        // double thetaAGuardar = 15.0;
        // int idxThetaAGuardar = (int)((thetaAGuardar - limtheta1) / steptheta);
        // for(int i = npix*(idxThetaAGuardar-1); i < npix*idxThetaAGuardar; i++) archivoSenal << s_por_pix_h[i] << endl;
        // archivoSenal.close();
        // cout << "Señal con theta=" << thetaAGuardar << " guardada en " << to_string(percentiles[p]) + "R_test2_" + modelo + "_senal.txt" << endl;

        thrust::fill(TSs_promedio.begin(), TSs_promedio.end(), 0.0); // reinicio el promedio
        ofstream resultadosMuestras("Resultados/porRigidez/" + to_string(percentiles[p]) + "R_test2.dat");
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
            fill(conteoEventos, conteoEventos + npix, 0);
            int npixDatos = 0; // Aca estoy viendo que se puede acortar bastante el uso de memoria si me quedo con los pixeles que tienen datos nomas
            vector<int> pixelesDatos; // Vector para almacenar los pixeles con datos
            for(int i = 0; i < nEv; i++){
                coordEsf pos = muestra[i].posTierra; // estas coordenadas estan en galacticas
                int pix = ang2pix(pos, true);
                conteoEventos[pix]++;
                if(conteoEventos[pix] == 1){
                    npixDatos++;
                    pixelesDatos.push_back(pix);
                }
            }
            cudaMemcpy(conteoEventos_d, conteoEventos, npix*sizeof(int), cudaMemcpyHostToDevice);
            int *pixelesDatos_d;
            cudaMalloc((void**)&pixelesDatos_d, npixDatos*sizeof(int));
            cudaMemcpy(pixelesDatos_d, pixelesDatos.data(), npixDatos*sizeof(int), cudaMemcpyHostToDevice);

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
            cudaFree(pixelesDatos_d);
            thrust::transform(TSs.begin(), TSs.end(), TSs_promedio.begin(), TSs_promedio.begin(), thrust::plus<double>());
        }
          resultadosMuestras.close();
        ofstream archivoTSpromedio("Resultados/porRigidez/" + to_string(percentiles[p]) + "R_test2_promedio.dat");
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

    end = clock();
    double tiempo = double(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << tiempo << " segundos." << endl;
}

int main(){
    porRigidez();

    return 0;
}