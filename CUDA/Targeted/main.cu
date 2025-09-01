#include "analisis.cuh"
#include <time.h>

int main(int argc, char* argv[]){
    // int nSim = atoi(argv[1]);

    // int device;
    // cudaGetDevice(&device);
    // cudaDeviceProp deviceProp;
    // cudaGetDeviceProperties(&deviceProp, device);
    // if(nSim >= deviceProp.maxGridSize[0]) cout << "Maximo tamaño de grilla excedido: nSim muy grande", exit(0);

    cout << "------------ Programa iniciado ------------" << endl;
    // cout << "nSim = " << nSim << endl;

    // inicializarNumerosAleatorios(time(NULL));

    //Cuento tiempo
    clock_t start, end;
    // clock_t start_pv, end_pv;
    // clock_t start_pt, end_pt;
    start = clock();

    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0); // Cen A
    coordEc obj{alphaObj, deltaObj};

    Analisis analisis(obj);
    
    // Archivo de datos del Auger
    // string nArchivoAuger = "../../Datos/datos2022_32EeV.dat";
    // analisis.cargarDatosAuger(nArchivoAuger, 32.0);
    // analisis.pvalueAprox(1000000, true, 100000000);
    // Pre-trial vs Post-trial
    // analisis.preVSpost();

    // Pseudo-Rigidez
    string archivoAugerXmax = "../../Datos/Univ/2022_38EeV_Xmax.dat";
    // pvalueData pv = {2.1e-7, 38.0, 27.0};

    // vector<float> fracs = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0};
    // vector<int> nSim = {1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000};
    // analisis.porRigidez(archivoAugerXmax, pv, fracs, nSim, 5);

    // Random
    int nSimRandom = 1000000;

    // // Acumulado
    // // vector<float> fracs = {0.0};
    // // vector<int> nSim = {10000000};
    vector<float> fracs = {0.0,0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,1.0};
    vector<int> nSim = {1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000,1000000,1000000};
    // analisis.porRigidezRandom(archivoAugerXmax, nSimRandom, pv, fracs, nSim, 5);
    // analisis.SCANrandom(archivoAugerXmax, nSimRandom, pv, fracs, nSim, 5);
    analisis.penDirArribIso(archivoAugerXmax, nSimRandom, fracs, nSim, 5);

    // No acumulado
    // vector<vector<float>> rangos = {{0.0,0.2}, {0.2,0.4}, {0.4,0.6}, {0.6,0.8}, {0.8,1.0}};
    // vector<int> nSim = {10000, 10000, 10000, 10000, 10000};
    // analisis.porRigidezRandomNoAcumulado(archivoAugerXmax, nSimRandom, pv, rangos, nSim, 5);

    // Estudio de escenarios
    // int nSimRandom = 10000;
    // pvalueData pv = {2.1e-7, 38.0, 27.0};
    // string archivoXmax = "../../Datos/Escenarios/2022_38EeV_Xmax_CenA_scISO.txt";

    // vector<float> fracs = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9};
    // vector<int> nSim = {1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000,1000000};
    // analisis.porPseudoRigidezEscenario(archivoXmax, nSimRandom, pv, fracs, nSim, 5);
    // vector<float> fracs = {0.0,1.0};
    // vector<int> nSim = {1000000, 1000000};
    // analisis.porRigidezEscenario(archivoXmax, nSimRandom, pv, fracs, nSim, 5);
    
    end = clock();
    double time_taken = double(end - start) / double(CLOCKS_PER_SEC);
    // double time_taken_pv = double(end_pv - start_pv) / double(CLOCKS_PER_SEC);
    // double time_taken_pt = double(end_pt - start_pt) / double(CLOCKS_PER_SEC);
    cout << "Tiempo de ejecucion: " << time_taken << " segundos" << endl;
    // cout << "   --- p-value: " << time_taken_pv << " segundos" << endl;
    // cout << "   --- post-trial: " << time_taken_pt << " segundos" << endl;
}