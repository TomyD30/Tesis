#include "utils.hpp"
#include "genXmax.hpp"
#include "fdfunciones.hpp"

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

// int main(int argc, char *argv[]){
//     inicializarNumerosAleatorios(); // inicio generador random para la parte de FD
//     inicializarGenerador(); // inicio generador random para la parte de Xmax

//     // Cargo los datos del Auger
//     vector<RayoCosmico> evsAuger;
//     string NarchivoAuger = "../../Datos/datos2022_32EeV.dat";
//     cargarDatosAuger(NarchivoAuger, evsAuger, 38.0, false);
//     int nAuger = evsAuger.size();
//     cout << "Eventos Auger: " << nAuger << endl;

//     // Parametros del combined fit
//     // float fH = 0.0, fHe = 0.673, fN = 0.281, fSi = 0.046, fFe = 0.0; //Combined fit isotropico (2017)
//     cargarFracsvsE("Datos/fracsvsE/Scenario2/");
//     float fracs[5];
//     double A[5] = {1.00794, 4.002602, 14.00685, 28.0855, 55.845}; // A de los elementos
//     double Z[5] = {1, 2, 7, 14, 26}; // Z de los elementos

//     // Modelo de XMAX
//     int MODEL = 4; // EPOS-LHC
//     int X = 3; // Error de FD

//     ofstream out("Resultados/Xmax.txt");

//     int N = atoi(argv[1]); // Numero de eventos a generar
//     // Recorro las energias del Auger para generar el mismo espectro
//     for(int i = 0; i < nAuger; i++){
//         if(i%100 == 0) barraProgreso(i,nAuger);
//         double E_EeV = evsAuger[i].E; 
//         double E = E_EeV*1e18; // GenXmax recibe en eV
//         double log10E = log10(E); // para elegir la frac
//         fracsvsE(log10E, fracs);
//         for(int e = 0; e < 5; e++){
//             // Genero los Xmax siguiendo la distribucion de fracciones
//             int N_ = N*fracs[e];
//             if(N_ == 0) continue;
//             double *Xmaxs = new double[N_];
//             GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
//             for(int j = 0; j < N_; j++) out << E_EeV << " " << Z[e] << " " << Xmaxs[j] << endl;
//             delete[] Xmaxs;
//         }
//     }
//     out.close();
// }

int main(int argc, char *argv[]){
    inicializarNumerosAleatorios(); // inicio generador random para la parte de FD
    inicializarGenerador(); // inicio generador random para la parte de Xmax

    // Cargo los datos del Auger
    vector<RayoCosmico> evsAuger;
    string NarchivoAuger = "../../Datos/datos2022_38EeV.dat";
    cargarDatosAuger(NarchivoAuger, evsAuger, 38.0, false);
    int nAuger = evsAuger.size();
    cout << "Eventos Auger: " << nAuger << endl;

    // Parametros del combined fit
    // float fH = 0.0, fHe = 0.673, fN = 0.281, fSi = 0.046, fFe = 0.0; //Combined fit isotropico (2017)
    cargarFracsvsE("Datos/fracsvsE/Scenario2/");
    float fracs[5];
    double A[5] = {1.00794, 4.002602, 14.00685, 28.0855, 55.845}; // A de los elementos
    int Z[5] = {1, 2, 7, 14, 26}; // Z de los elementos

    // Modelo de XMAX
    int MODEL = 4; // EPOS-LHC
    int X = 3; // 1: Univ | 2: AixNet | 3: FD

    // Informacion de Cen A
    // int nCenA = 236; // numero de eventos en una ventana de 27 grados alrededor de CenA para E>=38 EeV
    // float f = 1.0*nCenA/nAuger; // fraccion de eventos en CenA
    float fracsCenA[5] = {0.0, 0.67, 0.33, 0.0, 0.0};
    coordEc posCenA{ang_a_rad(201.4), ang_a_rad(-43.0)};

    ofstream out("Resultados/FD/Xmax_CenA_67He33N.txt");
    int N = atoi(argv[1]); // Numero de simulaciones
    // Recorro las energias del Auger para generar el mismo espectro
    for(int i = 0; i < nAuger; i++){
        if(i%100 == 0) barraProgreso(i,nAuger);
        double E_EeV = evsAuger[i].E; 
        double E = E_EeV*1e18; // GenXmax recibe en eV
        double log10E = log10(E); // para elegir la frac

        float ang = anguloEntreDosPuntos(posCenA, evsAuger[i].posTierra)*180.0/M_PI;
        if(ang > 27.0){
            fracsvsE(log10E, fracs);
            // generacion de eventos isotropicos 
            for(int e = 0; e < 5; e++){
                // Genero los Xmax siguiendo la distribucion de fracciones
                int N_ = N*fracs[e];
                if(N_ == 0) continue;
                double *Xmaxs = new double[N_];
                GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
                for(int j = 0; j < N_; j++) out << E_EeV << " " << Z[e] << " " << Xmaxs[j] << " " << 0 << endl;
                delete[] Xmaxs;
            }
        }
        else{
            // generacion de eventos en CenA
            for(int e = 0; e < 5; e++){
                int N_ = N*fracsCenA[e];
                if(N_ == 0) continue;
                double *Xmaxs = new double[N_];
                GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
                for(int j = 0; j < N_; j++) out << E_EeV << " " << Z[e] << " " << Xmaxs[j] << " " << 1 << endl;
                delete[] Xmaxs;
            }
        }
    }
    out.close();
}