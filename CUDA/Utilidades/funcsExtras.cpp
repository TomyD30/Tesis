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

void crearCarpeta(const string& ruta) {
    stringstream ss(ruta);
    string carpeta;
    string rutaActual;

    while (getline(ss, carpeta, '/')) {
        if (!carpeta.empty()) {
            rutaActual += carpeta + "/";
            if (mkdir(rutaActual.c_str(), 0777) == -1) {
                // Si ya existe, no pasa nada
                // Pero podrías verificar con stat() si es otro error
            }
        }
    }
}