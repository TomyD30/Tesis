#pragma once

#include "simulacion.cuh"

#define ANGBINS 42
#define EBINS 49

struct RayosCosmicos{ //! Usar estructura de arrays en vez de arrays de estructuras
    int n;
    unsigned long* id;
    float *E;
    float *th; // en radianes
    coordEsf *posTierra; // en radianes
    float *Xmax;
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


class Targeted{
    private:
        // Definicion de parametros especificos del analisis Targeted
        coordEsf obj; // objeto de interes

        // Definicion de parametros de busqueda para el p-value
        float angBusq[ANGBINS] = {1.0,1.25,1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.25,3.5,3.75,4.0,4.25,4.5,4.75,
                                        5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0,17.0,18.0,19.0,20.0,21.0,22.0,23.0,24.0,25.0,26.0,27.0,28.0,29.0,30.0};
        float EBusq[EBINS] = {32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0, 58.0, 59.0, 60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0, 70.0, 71.0, 72.0, 73.0, 74.0, 75.0, 76.0, 77.0, 78.0, 79.0, 80.0};

    public:
        Targeted(coordEsf obj);

        //Lee los datos del archivo para E>=Emin asumiendo formato ra | dec | th | E y guarda en estructura de RayosCosmicos
        void cargarDatosAuger(string archivo, float Emin);

        //Separa los eventos en bins de energia y angulo respecto a obj y lo guarda en nEvxEyA
        __host__ __device__ void separarEventos(coordEsf obj, const RayosCosmicos &eventos, int *nEvxEyA);

        // Calcula p-value centrado en un objeto
        pvalueData pvalueAprox(int nSim, int nEv, const histG *nEvSim_pix_E, const hist *nEvAuger_pix_E, const hist *nEv_E);
};