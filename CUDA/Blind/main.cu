#include "blind.cuh"

int main(){
    clock_t start = clock();

    inicializarNumerosAleatorios(time(NULL));

    Blind blind;
    string nArchivoAuger = "../../Datos/datos2022_32EeV.dat";
    blind.cargarDatosAuger(nArchivoAuger, 32.0);
    int nSim = 1000000;
    blind.busqueda(nSim);

    clock_t end = clock();
    double cpu_time_used = ((double) (end - start)) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << cpu_time_used << " segundos." << endl;

    return 0;
}