#include "analisis.cuh"
#include <time.h>

int main(int argc, char* argv[]){
    int nSim = atoi(argv[1]);
    cout << "------------ Programa iniciado ------------" << endl;
    cout << "nSim = " << nSim << endl;

    int device;
    cudaGetDevice(&device);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);
    if(nSim >= deviceProp.maxGridSize[0]) cout << "Maximo tamaño de grilla excedido", exit(0);

    inicializarNumerosAleatorios(time(NULL));

    string NArchivoAuger = "../Datos/datos2022_32EeV.dat";

    //Cuento tiempo
    clock_t start, end;
    // clock_t start_pv, end_pv;
    // clock_t start_pt, end_pt;
    start = clock();

    Analisis analisis(nSim);
    // analisis.cargarDatosAuger(NArchivoAuger, 32.0);
    
    // start_pv = clock();
    // analisis.targetedPValue();
    // end_pv = clock();

    // start_pt = clock();
    // analisis.targetedPenalization();
    // end_pt = clock();

    analisis.porRigidez(false);
    
    end = clock();
    double time_taken = double(end - start) / double(CLOCKS_PER_SEC);
    // double time_taken_pv = double(end_pv - start_pv) / double(CLOCKS_PER_SEC);
    // double time_taken_pt = double(end_pt - start_pt) / double(CLOCKS_PER_SEC);
    cout << "Tiempo de ejecucion: " << time_taken << " segundos" << endl;
    // cout << "   --- p-value: " << time_taken_pv << " segundos" << endl;
    // cout << "   --- post-trial: " << time_taken_pt << " segundos" << endl;
}