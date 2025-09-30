#include "funcsExtras.hpp"

void barraProgreso(int i, int N){
    int barWidth = 70;
    float progress = (float)i / (float)N;
    cout << "[";
    int pos = barWidth * progress;
    for (int j = 0; j < barWidth; ++j) {
        if (j < pos) cout << "=";
        else cout << " ";
    }
    cout << "] " << int(progress * 100.0) << " %\r";
    cout.flush();
}

void crearCarpeta(string ruta) {
    if (mkdir(ruta.c_str(), 0777) == -1) {
        // Si la carpeta ya existe, no hacer nada
        // Si hay otro error, puedes manejarlo aquí si lo deseas
    }
}