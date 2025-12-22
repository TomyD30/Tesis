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

const string elementos[5] = {"H", "He", "N", "Si", "Fe"};

// int main(int argc, char *argv[]){
//     inicializarNumerosAleatorios(); // inicio generador random para la parte de FD
//     inicializarGenerador(); // inicio generador random para la parte de Xmax

//     // Cargo los datos del Auger
//     vector<RayoCosmico> evsAuger;
//     string NarchivoAuger = "../../Datos/datos2022_38EeV.dat";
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
//     int X = 3; // 1: Univ | 2: AixNet | 3: FD

//     ofstream out("Resultados/FD/Xmax_iso_th.txt");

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
//             for(int j = 0; j < N_; j++) out << E_EeV << " " << Z[e] << " " << Xmaxs[j] << " " << evsAuger[i].th << endl;
//             delete[] Xmaxs;
//         }
//     }
//     out.close();
// }

// int main(int argc, char *argv[]){
//     inicializarNumerosAleatorios(); // inicio generador random para la parte de FD
//     inicializarGenerador(); // inicio generador random para la parte de Xmax

//     // Cargo los datos del Auger
//     vector<RayoCosmico> evsAuger;
//     string NarchivoAuger = "../../Datos/FD_datos2022_38EeV.dat";
//     cargarDatosAuger(NarchivoAuger, evsAuger, 38.0, false);
//     int nAuger = evsAuger.size();
//     cout << "Eventos Auger: " << nAuger << endl;

//     // Parametros del combined fit
//     // float fH = 0.0, fHe = 0.673, fN = 0.281, fSi = 0.046, fFe = 0.0; //Combined fit isotropico (2017)
//     cargarFracsvsE("Datos/fracsvsE/Scenario2/");
//     float fracs[5];
//     double A[5] = {1.00794, 4.002602, 14.00685, 28.0855, 55.845}; // A de los elementos
//     int Z[5] = {1, 2, 7, 14, 26}; // Z de los elementos

//     // Modelo de XMAX
//     int MODEL = 4; // EPOS-LHC
//     int X = 3; // 1: Univ | 2: AixNet | 3: FD

//     // Informacion de Cen A
//     // int nCenA = 236; // numero de eventos en una ventana de 27 grados alrededor de CenA para E>=38 EeV
//     // float f = 1.0*nCenA/nAuger; // fraccion de eventos en CenA
//     float fracsCenA[5] = {0.0, 0.67, 0.33, 0.0, 0.0};
//     coordEc posCenA{ang_a_rad(201.4), ang_a_rad(-43.0)};

//     ofstream out("Resultados/FD/FD_evs_Xmax_CenA_33He70N.txt");
//     int N = atoi(argv[1]); // Numero de simulaciones
//     // Recorro las energias del Auger para generar el mismo espectro
//     for(int i = 0; i < nAuger; i++){
//         if(i%100 == 0) barraProgreso(i,nAuger);
//         double E_EeV = evsAuger[i].E; 
//         double E = E_EeV*1e18; // GenXmax recibe en eV
//         double log10E = log10(E); // para elegir la frac

//         float ang = anguloEntreDosPuntos(posCenA, evsAuger[i].posTierra)*180.0/M_PI;
//         if(ang > 27.0){
//             fracsvsE(log10E, fracs);
//             // generacion de eventos isotropicos 
//             for(int e = 0; e < 5; e++){
//                 // Genero los Xmax siguiendo la distribucion de fracciones
//                 int N_ = N*fracs[e];
//                 if(N_ == 0) continue;
//                 double *Xmaxs = new double[N_];
//                 GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
//                 for(int j = 0; j < N_; j++) out << i << " " << E_EeV << " " << Z[e] << " " << Xmaxs[j] << " " << 0 << endl;
//                 delete[] Xmaxs;
//             }
//         }
//         else{
//             // fracsvsE(log10E, fracs); //descomentar si quiero poner isotropico tambien en CenA
//             // generacion de eventos en CenA
//             for(int e = 0; e < 5; e++){
//                 int N_ = N*fracsCenA[e];
//                 // int N_ = N*fracs[e]; //descomentar si quiero poner isotropico tambien en CenA
//                 if(N_ == 0) continue;
//                 double *Xmaxs = new double[N_];
//                 GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
//                 for(int j = 0; j < N_; j++) out << i << " " << E_EeV << " " << Z[e] << " " << Xmaxs[j] << " " << 1 << endl;
//                 delete[] Xmaxs;
//             }
//         }
//     }
//     out.close();
// }

vector<string> modeloHadronico = {"EPOS-LHC", "QGSJETII-04", "SIBYLL2.3c", "SIBYLL2.3d"};
vector<string> modeloXmax = {"Solo Gumbel", "Univ", "AixNet", "FD"};
// Generacion de archivo para likelihood
// int main(int argc, char *argv[]){
//     inicializarNumerosAleatorios(); // inicio generador random para la parte de FD
//     inicializarGenerador(); // inicio generador random para la parte de Xmax

//     // Cargo los datos del Auger
//     // vector<RayoCosmico> evsAuger;
//     // string NarchivoAuger = "../../Datos/datos2022_38EeV.dat";
//     // cargarDatosAuger(NarchivoAuger, evsAuger, 38.0, true);
//     // int nAuger = evsAuger.size();
//     // cout << "Eventos Auger: " << nAuger << endl;

//     // Modelo de XMAX
//     int MODEL = 0; // {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"}
//     int X = 2; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)

//     string modeloH = modeloHadronico[MODEL];
//     cout << "Modelo hadronico: " << modeloH << endl;
//     string modeloX = modeloXmax[X];
//     cout << "Modelo Xmax: " << modeloX << endl;

//     // Cargo datos con Xmax
//     vector<RayoCosmicoXmax> evsAuger;
//     string NarchivoAuger;
//     if(X == 1) NarchivoAuger = "../../Datos/Univ/2022_38EeV_Xmax.dat";
//     if(X == 2) NarchivoAuger = "../../Datos/AixNet/2018_38EeV_Xmax.dat";
//     else if(X == 3) NarchivoAuger = "../../Datos/FD_datos2022_38EeV_Xmax.dat";
//     cargarDatosAugerconXmax(NarchivoAuger, evsAuger, 38.0, true);
//     int nAuger = evsAuger.size();
//     cout << "Eventos Auger: " << nAuger << endl;

//     // Parametros del combined fit
//     // float fH = 0.0, fHe = 0.673, fN = 0.281, fSi = 0.046, fFe = 0.0; //Combined fit isotropico (2017)
//     fracs_E fracs_E_ISO = cargarFracsvsE("Datos/fracsvsE/Scenario2/");
//     float fracsISO[5];
//     double A[5] = {1.00794, 4.002602, 14.00685, 28.0855, 55.845}; // A de los elementos
//     double Z[5] = {1, 2, 7, 14, 26}; // Z de los elementos

//     // Informacion de Cen A
//     // int nCenA = 236; // numero de eventos en una ventana de 27 grados alrededor de CenA para E>=38 EeV
//     // float f = 1.0*nCenA/nAuger; // fraccion de eventos en CenA
//     // float fracsCenA[5] = {0.0, 0.33, 0.67, 0.0, 0.0};
//     coordEc posCenA{ang_a_rad(201.4), ang_a_rad(-43.0)};
//     fracs_E_2 fracs_E_CenA = cargarFracsvsE_2("Datos/fracsvsE/CenA_CombinedFit2023.csv");
//     // fracs_E fracs_E_CenA = cargarFracsvsE("Datos/fracsvsE/Scenario2/");
//     float fracsCenA[5];

//     //deberia seguir los datos de Univ

//     string guardarEn = "Resultados/"+modeloH+"/"+modeloX+"/38EeV_Xmax_CenA_scCF.dat";
//     ofstream out(guardarEn);

//     int conteoISO[5] = {0};
//     int conteoCenA[5] = {0};

//     int N = atoi(argv[1]); // Numero de eventos a generar
//     int nCenA = 0;
//     int nXmax = 0;
//     // Recorro las energias del Auger para generar el mismo espectro
//     for(int i = 0; i < nAuger; i++){
//         if(i%100 == 0) barraProgreso(i,nAuger);
//         double E_EeV = evsAuger[i].E; 
//         double E = E_EeV*1e18; // GenXmax recibe en eV
//         double log10E = log10(E); // para elegir la frac

//         if(evsAuger[i].Xmax == 0.0){
//             out << i << " " << evsAuger[i].posTierra.ra*180/M_PI << " " << evsAuger[i].posTierra.dec*180/M_PI << " " << evsAuger[i].th << " " << E_EeV << " " << 0 << " " << 0.0 << endl;
//             continue;
//         }
//         nXmax++;

//         float ang = anguloEntreDosPuntos(posCenA, evsAuger[i].posTierra)*180.0/M_PI;
//         if(ang > 27.0){
//             fracsvsE(log10E, fracsISO, fracs_E_ISO);
//             // generacion de eventos isotropicos 
//             for(int e = 0; e < 5; e++){
//                 // Genero los Xmax siguiendo la distribucion de fracciones
//                 int N_ = N*fracsISO[e];
//                 if(N_ == 0) continue;
//                 else conteoISO[e] += N_;
//                 double *Xmaxs = new double[N_];
//                 GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
//                 for(int j = 0; j < N_; j++) out << i << " " << evsAuger[i].posTierra.ra*180/M_PI << " " << evsAuger[i].posTierra.dec*180/M_PI << " " << evsAuger[i].th << " " << E_EeV << " " << Z[e] << " " << Xmaxs[j] << endl;
//                 delete[] Xmaxs;
//             }
//         }
//         else{
//             fracsvsE_2(E_EeV, fracsCenA, fracs_E_CenA);
//             nCenA++;
//             // generacion de eventos en CenA
//             for(int e = 0; e < 5; e++){
//                 int N_ = N*fracsCenA[e];
//                 if(N_ == 0) continue;
//                 else conteoCenA[e] += N_;
//                 double *Xmaxs = new double[N_];
//                 GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
//                 for(int j = 0; j < N_; j++) out << i << " " << evsAuger[i].posTierra.ra*180/M_PI << " " << evsAuger[i].posTierra.dec*180/M_PI << " " << evsAuger[i].th << " " << E_EeV << " " << Z[e] << " " << Xmaxs[j] << endl;
//                 delete[] Xmaxs;
//             }
//         }
//     }
//     out.close();
//     barraProgreso(nAuger,nAuger);

//     cout << "Eventos en CenA: " << nCenA << endl;
//     cout << "Eventos con Xmax: " << nXmax << endl;
//     cout << "Fraccion de cada elemento: " << endl;
//     for(int e = 0; e < 5; e++){
//         cout << elementos[e] << ": " << 1.0*conteoISO[e]/(N*(nXmax - nCenA)) << " (ISO) , " << 1.0*conteoCenA[e]/(N*nCenA) << " (CenA)" << endl;
//     }
//     cout << "Resultados guardados en "<< guardarEn << endl;
// }

// Solo genero Xmaxs
// int main(int argc, char *argv[]){
//     inicializarNumerosAleatorios(); // inicio generador random para la parte de FD
//     inicializarGenerador(); // inicio generador random para la parte de Xmax

//     // Cargo los datos del Auger
//     vector<RayoCosmico> evsAuger;
//     string NarchivoAuger = "../../Datos/datos2022_38EeV.dat";
//     cargarDatosAuger(NarchivoAuger, evsAuger, 38.0, true);
//     int nAuger = evsAuger.size();
//     cout << "Eventos Auger: " << nAuger << endl;

//     // // Cargo datos con Xmax
//     // vector<RayoCosmicoXmax> evsAuger;
//     // string NarchivoAuger = "../../Datos/AixNet/2018_38EeV_Xmax.dat";
//     // cargarDatosAugerconXmax(NarchivoAuger, evsAuger, 38.0, true);
//     // int nAuger = evsAuger.size();
//     // cout << "Eventos Auger: " << nAuger << endl;

//     // Parametros del combined fit
//     // float fH = 0.0, fHe = 0.673, fN = 0.281, fSi = 0.046, fFe = 0.0; //Combined fit isotropico (2017)
//     fracs_E fracsISO = cargarFracsvsE("Datos/fracsvsE/Scenario2/");
//     float fracs[5];
//     double A[5] = {1.00794, 4.002602, 14.00685, 28.0855, 55.845}; // A de los elementos
//     double Z[5] = {1, 2, 7, 14, 26}; // Z de los elementos

//     // Modelo de XMAX
//     int MODEL = 0; // {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"}
//     int X = 1; // 1: Univ | 2: AixNet | 3: FD | -1: ningun modelo (solo Gumbel)

//     ofstream out("Resultados/EPOS-LHC/Xmax_scISO_hor+ver.txt");

//     int N = atoi(argv[1]); // Numero de eventos a generar
//     // Recorro las energias del Auger para generar el mismo espectro
//     int nXmax = 0;
//     for(int i = 0; i < nAuger; i++){
//         if(i%100 == 0) barraProgreso(i,nAuger);
//         double E_EeV = evsAuger[i].E; 
//         double E = E_EeV*1e18; // GenXmax recibe en eV
//         double log10E = log10(E); // para elegir la frac
//         // if(evsAuger[i].Xmax == 0.0) continue;
//         nXmax++;
//         fracsvsE(log10E, fracs, fracsISO);
//         for(int e = 0; e < 5; e++){
//             // Genero los Xmax siguiendo la distribucion de fracciones
//             int N_ = N*fracs[e];
//             if(N_ == 0) continue;
//             double *Xmaxs = new double[N_];
//             GenXmax(N_, E, A[e], MODEL, X, Xmaxs);   
//             for(int j = 0; j < N_; j++) out << i << " " << E_EeV << " " << Z[e] << " " << Xmaxs[j] << endl;
//             delete[] Xmaxs;
//         }
//     }
//     out.close();
//     barraProgreso(nAuger,nAuger);
//     cout << "Eventos con Xmax: " << nXmax << endl;
// }


int main(){
    inicializarNumerosAleatorios(); // inicio generador random para la parte de FD
    inicializarGenerador(); // inicio generador random para la parte de Xmax

    // Modelo de XMAX
    int MODEL = 0; // {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"}
    int X = 0; // 1: Univ | 2: AixNet | 3: FD | 0: ningun modelo (solo Gumbel)

    string modeloH = modeloHadronico[MODEL];
    cout << "Modelo hadronico: " << modeloH << endl;
    string modeloX = modeloXmax[X];
    cout << "Modelo Xmax: " << modeloX << endl;

    string guardarEn = "Resultados/"+modeloH+"/"+modeloX+"/Xmaxs.dat";
    ofstream out(guardarEn);

    long N = 100;
    int nCenA = 0;
    int nXmax = 0;
    int nTot = 26*(200 - 32 + 1); // numero total de eventos
    int n = 0;

    vector<double> energias;
    vector<double> numeroAtomicos;
    for(double E = 32.0; E <= 200.0; E += 1.0) energias.push_back(E);
    for(double Z = 1.0; Z <= 26.0; Z += 1.0) numeroAtomicos.push_back(Z);

    // Recorro las energias del Auger para generar el mismo espectro
    for(int idxE = 0; idxE < energias.size(); idxE++){
        for(int idxA = 0; idxA < numeroAtomicos.size(); idxA++){
            if(n%(nTot/50) == 0) barraProgreso(n,nTot);
            n++;
            double *Xmaxs = new double[N];
            double A = numeroAtomicos[idxA]*2;
            double E = energias[idxE]*1e18; // GenXmax recibe en eV
            GenXmax(N, E, A, MODEL, X, Xmaxs);
            for(long i = 0; i < N; i++) out << energias[idxE] << " " << numeroAtomicos[idxA] << " " << Xmaxs[i] << endl;
            delete[] Xmaxs;
        }
    }
    out.close();
}