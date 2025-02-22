#include "analisis.hpp"
#include <time.h>

int main(int argc, char* argv[]){
    int nSim = atoi(argv[1]);

    string NArchivoAuger = "../Datos/datosPaper2022";

    //Cuento tiempo
    clock_t start, end;
    start = clock();

    Analisis analisis(nSim);
    analisis.cargarDatosAuger(NArchivoAuger, 32.0);
    analisis.targetedPValue();
    analisis.targetedPenalization();
    
    end = clock();
    double time_taken = double(end - start) / double(CLOCKS_PER_SEC);
    cout << "Tiempo de ejecucion: " << time_taken << " segundos" << endl;

    //test
}