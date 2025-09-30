#pragma once

#include "simulacion.cuh"

#define ANGBINS 42
#define EBINS 49

struct RayosCosmicos{ //! Usar estructura de arrays en vez de arrays de estructuras
    int n;
    unsigned long* id;
    float *E;
    float *th; // en radianes
    coordEc *posTierra; // en radianes
    float *Xmax;
};
struct RayoCosmico2{
    unsigned long id;
    coordEc posTierra;
    float E;
    float th;
    float Xmax;
    int Z;
};

struct pvalueData{
    float pv, Eth, ang;
    int nObs;
    float nEsp;
    double postTrial;
};
struct resultAcum{
    double f, pv;
    int nRC, nObs;
    float nEsp;
    double postTrial;
};
struct resultNoAcum{
    vector<float> rango;
    double pv;
    int nRC, nObs;
};


class Analisis{
    private:
        // Definicion de parametros especificos del analisis Targeted
        coordEc obj; // objeto de interes
        string nombreObjeto;

        // GENERALES
        RayosCosmicos evsAuger; //informacion de los eventos observados en Auger 

        // Definicion de parametros de busqueda para el p-value
        float angBusq[ANGBINS] = {1.0,1.25,1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.25,3.5,3.75,4.0,4.25,4.5,4.75,
                                        5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0,17.0,18.0,19.0,20.0,21.0,22.0,23.0,24.0,25.0,26.0,27.0,28.0,29.0,30.0};
        float EBusq[EBINS] = {32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0, 58.0, 59.0, 60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0, 70.0, 71.0, 72.0, 73.0, 74.0, 75.0, 76.0, 77.0, 78.0, 79.0, 80.0};

        // Definicion de parametros para usar en device
        float *d_angBusq, *d_EBusq;

    public:
        Analisis(coordEc obj, string nombreObjeto);

        //Lee los datos del archivo para E>=Emin asumiendo formato ra | dec | th | E y guarda en estructura de RayosCosmicos
        void cargarDatosAuger(string archivo, float Emin);

        //Separa los eventos en bins de energia y angulo respecto a obj y lo guarda en nEvxEyA
        __host__ __device__ void separarEventos(coordEc obj, const RayosCosmicos &eventos, int *nEvxEyA);

        // Calcula p-value centrado en un objeto
        void pvalueAprox(int nSim, bool penalizar = false, int nSimPost = 0, string guardarEn = "Resultados/targeted.txt");
        // Hace la penalizacion en el estudio targeted
        double penalizacionAprox(int nSim, float pvalue, const float *nEsp, const RayosCosmicos &datosRC);

        void pvalue(int nSim);

        void preVSpost();

        pvalueData pvaluePuntual(RayosCosmicos &datosRC, coordEc obj, int nSim, const pvalueData &pv, bool penalizar = true);

        // Cuenta la cantidad de eventos por bin de energia
        void calcularnEvxE(int*, float*,int);
        vector<resultAcum> porPseudoRigidezAcumulado(int nBinsth, vector<vector<RayoCosmico>> &datosRC_bin, const coordEc &obj, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim);
        vector<resultNoAcum> porRigidezNoAcumulado(int nBinsth, vector<vector<RayoCosmico>> &datosRC_bin, const coordEc &obj, const pvalueData &pv, const vector<vector<float>> &rangos, const vector<int> &nSim);
        void porRigidez(string nArchivoXmax, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, string guardarEn);
        void porRigidezRandom(string nArchivoXmax, int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, string guardarEn);
        void porRigidezRandomNoAcumulado(string nArchivoXmax, int nSimRandom, const pvalueData &pv, const vector<vector<float>> &rangos, const vector<int> &nSim, int nBinsth = 5);
        void porPseudoRigidezEscenario(string nArchivoXmax, unsigned int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, string guardarEn);
        
        // Rigidez
        vector<resultAcum> porRigidezAcumulado(int nBinsth, vector<vector<RayoCosmico2>> &datosRC_bin, const coordEc &obj, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim);
        void porRigidezEscenario(string nArchivoXmax, unsigned int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth = 5);

        // Penalizaciones
        void SCANrandom(string nArchivoXmax, int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, string guardarEn);
        void penDirArribIso(string nArchivoXmax, int nSimRandom, const vector<float> &fracs, const vector<int> &nSim, int nBinsth);

        void histogramaRigidezRandom(string nArchivoXmax, int nSimRandom, const pvalueData &pv, const vector<float> &fracs, const vector<int> &nSim, int nBinsth, const vector<float> pvaluesHist, string guardarEn);
};

// Calcula un histograma nEvSim de eventos simulados siguiendo la distribucion de energias, teniendo en cuenta su angulo respecto a obj
__global__ void calcularHistograma(int nEv, float *energias, hist *nEvSim, float *EBusq, coordEc obj);
// Calcula nSim histogramas nEvSimArray de eventos simulados siguiendo la distribucion de energias, teniendo en cuenta su angulo respecto a obj
__global__ void calcularHistogramas(int **nEvSimArray, int nEv, float *energias, float *EBusq, coordEc obj, int nSim);
// Calcula la penalizacion a partir de los histogramas simulados nEvSimArray
__global__ void calcularPostTrial(float *postTrial, int **nEvSimArray, float pvalue, float *probs, int nSim);

// class Targeted{
//     private:
//         coordEc obj;
//         struct histTargeted{
//             float *energias;
//             __device__ int operator()(int idEv){
//                 float E = energias[idEv]; //! Ver de usar shared memory aca
//                 int e = min(energias[idEv] - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
//                 coordEc posTierra = angsIsotropicos(); //! se podra optimizar algo aca?
//                 float d = anguloEntreDosPuntos(obj, posTierra)*180/M_PI;
//                 int angbin = angBin(d);
//             }
//         }
//     public:
//         Targeted(coordEc obj);
//         void histogramaDat();
//         void histogramaSim();
//         void probs();
//         void pvalue();
//         void penalizacion(); 
// };