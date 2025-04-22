#include "utils.hpp"
#include "genXmax.hpp"

int main(int argc, char *argv[]){
    srand(time(NULL));

    // Cargo los datos del Auger
    double *energias;
    int nAuger;
    string NarchivoAuger = "../../Datos/datos2022_32EeV.dat";
    cargarEnergiasAuger(NarchivoAuger, nAuger, energias, 32.0);
    cout << "Eventos Auger: " << nAuger << endl;

    // Parametros del combined fit
    // float fH = 0.0, fHe = 0.673, fN = 0.281, fSi = 0.046, fFe = 0.0; //Combined fit isotropico (2017)
    cargarFracsvsE("Datos/fracsvsE/Scenario2/");
    float fracs[5];
    double A[5] = {1.00794, 4.002602, 14.00685, 28.0855, 55.845}; // A de los elementos

    // Modelo de XMAX
    int MODEL = 4; // EPOS-LHC
    int X = 3; // Error de FD

    ofstream out("Resultados/Xmax.txt");

    int N = atoi(argv[1]); // Numero de eventos a generar
    // Recorro las energias del Auger para generar el mismo espectro
    for(int i = 0; i < nAuger; i++){
        double E_EeV = energias[i]; 
        double E = E_EeV*1e18; // GenXmax recibe en eV
        double log10E = log10(E); // para elegir la frac
        fracsvsE(log10E, fracs);
        for(int e = 0; e < 5; e++){
            // Genero los Xmax siguiendo la distribucion de fracciones
            int N_ = N*fracs[e];
            if(N_ == 0) continue;
            double *Xmaxs = new double[1000];
            GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
            for(int j = 0; j < N_; j++) out << E_EeV << " " << A[e] << " " << Xmaxs[j] << endl;
            delete[] Xmaxs;
        }
    }
    out.close();
}