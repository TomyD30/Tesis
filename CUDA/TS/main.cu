#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <thrust/binary_search.h>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <time.h>

#include "../Utilidades/funcsExtras.hpp"

using namespace std;

double ang_a_rad(double ang){
    return ang*M_PI/180.0;
}

// Función para calcular un percentil
double percentile(const std::vector<double>& data, double p) {
    if (data.empty()) return 0.0;

    vector<double> sorted_data = data;
    sort(sorted_data.begin(), sorted_data.end());

    double pos = (p / 100.0) * (sorted_data.size() - 1);
    int idx = static_cast<int>(pos);
    double frac = pos - idx;

    if (idx + 1 < sorted_data.size())
        return sorted_data[idx] * (1.0 - frac) + sorted_data[idx + 1] * frac;
    else
        return sorted_data[idx];
}
double mediana(const thrust::device_vector<double>& data) {
    if (data.empty()) return 0.0;

    thrust::device_vector<double> sorted_data = data;
    thrust::sort(sorted_data.begin(), sorted_data.end());

    size_t n = sorted_data.size();
    if (n % 2 == 0) {
        return (sorted_data[n / 2 - 1] + sorted_data[n / 2]) / 2.0;
    } else {
        return sorted_data[n / 2];
    }
}
double percentil(const thrust::device_vector<double>& data, double p) {
    if (data.empty()) return 0.0;

    thrust::device_vector<double> sorted_data = data;
    thrust::sort(sorted_data.begin(), sorted_data.end());

    double pos = (p / 100.0) * (sorted_data.size() - 1);
    int idx = static_cast<int>(pos);
    double frac = pos - idx;

    if (idx + 1 < sorted_data.size())
        return sorted_data[idx] * (1.0 - frac) + sorted_data[idx + 1] * frac;
    else
        return sorted_data[idx];
}

double anderson_darling_test(std::vector<thrust::device_vector<double>>& samples){
    thrust::device_vector<double> Z(samples[0].size() + samples[1].size());
    thrust::copy(samples[0].begin(), samples[0].end(), Z.begin());
    thrust::copy(samples[1].begin(), samples[1].end(), Z.begin() + samples[0].size());
    thrust::sort(Z.begin(), Z.end());
    thrust::device_vector<double> Zstar(Z.size());
    thrust::copy(Z.begin(), Z.end(), Zstar.begin());
    thrust::unique(Zstar.begin(), Zstar.end());
    thrust::sort(Zstar.begin(), Zstar.end());
    int N = Z.size();
    int k = samples.size();
    int n[k];
    for (int i = 0; i < k; ++i) {
        n[i] = samples[i].size();
    }
    double A2akN = 0.0;

    thrust::device_vector<int> Z_ssorted_left(Zstar.size());
    thrust::lower_bound(Z.begin(), Z.end(), Zstar.begin(), Zstar.end(), Z_ssorted_left.begin());

    thrust::device_vector<int> Z_ssorted_right(Zstar.size());
    thrust::upper_bound(Z.begin(), Z.end(), Zstar.begin(), Zstar.end(), Z_ssorted_right.begin());

    thrust::device_vector<int> lj(Zstar.size());
    if (N == Zstar.size()) {
        thrust::fill(lj.begin(), lj.end(), 1);
    } else {
        thrust::transform(
            Z_ssorted_right.begin(), Z_ssorted_right.end(),
            Z_ssorted_left.begin(),
            lj.begin(),
            thrust::minus<int>()
        );
    }

    // Bj = Z_ssorted_left + lj / 2.0
    thrust::device_vector<double> Bj(Zstar.size());
    thrust::transform(
        Z_ssorted_left.begin(), Z_ssorted_left.end(),
        lj.begin(),
        Bj.begin(),
        [] __host__ __device__ (int left, int lj_val) {
            return static_cast<double>(left) + lj_val / 2.0;
        }
    );

    for (int i = 0; i < k; ++i) {
        auto& s = samples[i];
        int ni = n[i];

        thrust::device_vector<double> s_sorted = s;
        thrust::sort(s_sorted.begin(), s_sorted.end());

        thrust::device_vector<int> s_ssorted_left(Zstar.size());
        thrust::device_vector<int> s_ssorted_right(Zstar.size());

        thrust::lower_bound(s_sorted.begin(), s_sorted.end(), Zstar.begin(), Zstar.end(), s_ssorted_left.begin());
        thrust::upper_bound(s_sorted.begin(), s_sorted.end(), Zstar.begin(), Zstar.end(), s_ssorted_right.begin());

        thrust::device_vector<int> fij(Zstar.size());
        thrust::transform(
            s_ssorted_right.begin(), s_ssorted_right.end(),
            s_ssorted_left.begin(),
            fij.begin(),
            thrust::minus<int>()
        );

        // Mij = s_ssorted_right - fij / 2.0
        thrust::device_vector<double> Mij(Zstar.size());
        thrust::transform(
            s_ssorted_right.begin(), s_ssorted_right.end(),
            fij.begin(),
            Mij.begin(),
            [] __host__ __device__ (int right, int fij_val) {
                return static_cast<double>(right) - fij_val / 2.0;
            }
        );

        thrust::device_vector<double> inner(Zstar.size());
        thrust::transform(
            thrust::make_zip_iterator(thrust::make_tuple(lj.begin(), Mij.begin(), Bj.begin())),
            thrust::make_zip_iterator(thrust::make_tuple(lj.end(), Mij.end(), Bj.end())),
            inner.begin(),
            [=] __host__ __device__ (thrust::tuple<int, double, double> tpl) {
                int lj_val = thrust::get<0>(tpl);
                double Mij_val = thrust::get<1>(tpl);
                double Bj_val = thrust::get<2>(tpl);
                double numerator = lj_val / static_cast<double>(N) * std::pow(N * Mij_val - Bj_val * ni, 2);
                double denominator = Bj_val * (N - Bj_val) - N * lj_val / 4.0;
                return numerator / denominator / ni;
            }
        );

        A2akN += thrust::reduce(inner.begin(), inner.end(), 0.0);
    }

    A2akN *= (N - 1.0) / N;
    return A2akN;
}
double D10 = 58.0;
double Xmax_a_Xmax19(double E, double Xmax){
    return Xmax - D10*log10(E/10);
}
double xref = 742.0, l = 22.3;
double pseudoRigidez(double E, double Xmax19){
    return 2*E*exp((Xmax19-xref)/l);
}

struct coordEc{
    double ra , dec; //alpha: ascencion recta , delta: declinacion EN RADIANES!
};

struct RayoCosmico2{
    unsigned long id;
    coordEc posTierra;
    float E;
    float th;
    float Xmax;
    int Z;
};

__host__ __device__ float anguloEntreDosPuntos(coordEc p1, coordEc p2){
    float cos_d = sin(p1.dec) * sin(p2.dec) + cos(p1.dec) * cos(p2.dec) * cos(p1.ra - p2.ra);
    if(cos_d > 1) cos_d = 1;
    else if(cos_d < -1) cos_d = -1;
    return acos(cos_d);
}

#include <map>
#include <random>
#include <set>
map<unsigned long, vector<RayoCosmico2>> agruparPorID(const vector<RayoCosmico2> &eventos){
    map<unsigned long, vector<RayoCosmico2>> eventosPorId;
    for (const auto& evento : eventos) {
        eventosPorId[evento.id].push_back(evento);
    }
    return eventosPorId;
}
vector<RayoCosmico2> tomarMuestra(const map<unsigned long, vector<RayoCosmico2>>& eventosPorId){
    vector<RayoCosmico2> muestra;
    random_device rd;
    mt19937 gen(rd());
    for (const auto& par : eventosPorId) {
        const auto& eventos = par.second;
        uniform_int_distribution<> dis(0, eventos.size() - 1);
        muestra.push_back(eventos[dis(gen)]);
    }
    return muestra;
}

// calculo de TS total
int main(int argc, char** argv){
    srand(time(NULL));
    clock_t start = clock();
    string nArchivoXmax = "../../Datos/Escenarios/Univ/38EeV_Xmax_CenA_sc2.dat";
    ifstream archivoXmax(nArchivoXmax);
    if(!archivoXmax.is_open()){
        cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
        exit(1);
    }
    else{
        cout << "Extrayendo datos de Xmax de: " << nArchivoXmax << endl;
    }

    coordEc posCenA = {ang_a_rad(202.0), ang_a_rad(-43.0)};
    float ventanaAngular = ang_a_rad(27.0);

    unsigned long id;
    float th, ra, dec, E, Xmax;
    int Z;
    vector<RayoCosmico2> datosAuger_dentro, datosAuger_fuera;
    int nAuger = 0;
    while(archivoXmax >> id >> ra >> dec >> th >> E >> Z >> Xmax){
        if(Xmax == 0.0) continue; // descarto los eventos sin Xmax para este analisis
        RayoCosmico2 rc;
        rc.id = id;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.th = ang_a_rad(th);
        rc.Xmax = Xmax;
        rc.Z = Z;
        if(anguloEntreDosPuntos(rc.posTierra, posCenA) <= ventanaAngular)
            datosAuger_dentro.push_back(rc);
        else
            datosAuger_fuera.push_back(rc);
        nAuger++;
    }
    archivoXmax.close();
    cout << "Numero de eventos total: " << nAuger << endl;

    map<unsigned long, vector<RayoCosmico2>> datosAuger_dentroAgrupados = agruparPorID(datosAuger_dentro);
    map<unsigned long, vector<RayoCosmico2>> datosAuger_fueraAgrupados = agruparPorID(datosAuger_fuera);
    cout << "Numero de eventos dentro: " << datosAuger_dentroAgrupados.size() << endl;
    cout << "Numero de eventos fuera: " << datosAuger_fueraAgrupados.size() << endl;

    ofstream archivoTS("Resultados/Univ/sc2_TS.dat", ios::app);
    // Escribo encabezado solo si el archivo está vacío
    if (archivoTS.tellp() == 0){
        archivoTS << "TS" << " pR_fuera" << " pR_dentro" << " R_fuera" << " R_dentro" << endl;
    } 
    int N = atoi(argv[1]); // Numero de realizaciones
    int FCmayor = 0, Fcmenor = 0; //factor de credibilidad
    double FCmayor_pes = 0, Fcmenor_pes = 0; //factor de credibilidad ponderado
    double TSsum = 0.0;
    for(int n = 0; n < N; n++){
        if(n%(N/10) == 0) barraProgreso(n, N);
        vector<RayoCosmico2> muestra_dentro = tomarMuestra(datosAuger_dentroAgrupados);
        vector<RayoCosmico2> muestra_fuera = tomarMuestra(datosAuger_fueraAgrupados);
        // Eligo una muestra cualquiera
        vector<double> R_in, pR_in , R_out, pR_out;
        for(int i = 0; i < muestra_dentro.size(); i++){
            R_in.push_back(muestra_dentro[i].E/muestra_dentro[i].Z);
            pR_in.push_back(pseudoRigidez(muestra_dentro[i].E,Xmax_a_Xmax19(muestra_dentro[i].E,muestra_dentro[i].Xmax)));
        }
        for(int i = 0; i < muestra_fuera.size(); i++){
            R_out.push_back(muestra_fuera[i].E/muestra_fuera[i].Z);
            pR_out.push_back(pseudoRigidez(muestra_fuera[i].E,Xmax_a_Xmax19(muestra_fuera[i].E,muestra_fuera[i].Xmax)));
        }

        thrust::device_vector<double> R_in_d(R_in.size());
        thrust::device_vector<double> pR_in_d(pR_in.size());
        thrust::device_vector<double> R_out_d(R_out.size());
        thrust::device_vector<double> pR_out_d(pR_out.size());
        thrust::copy(R_in.begin(), R_in.end(), R_in_d.begin());
        thrust::copy(pR_in.begin(), pR_in.end(), pR_in_d.begin());
        thrust::copy(R_out.begin(), R_out.end(), R_out_d.begin());
        thrust::copy(pR_out.begin(), pR_out.end(), pR_out_d.begin());
        double R_in_median = mediana(R_in_d);
        double pR_in_median = mediana(pR_in_d);
        double R_out_median = mediana(R_out_d);
        double pR_out_median = mediana(pR_out_d);
        // Aca aplico lo que hace Eric Mayotte para que el test sea sensible al orden
        // double Xmax_in_mean = thrust::reduce(Xmax_in_d.begin(), Xmax_in_d.end())/Xmax_in.size();
        // double Xmax_out_mean = thrust::reduce(Xmax_out_d.begin(), Xmax_out_d.end())/Xmax_out.size();
        vector<thrust::device_vector<double>> samples;
        samples.push_back(pR_in_d);
        samples.push_back(pR_out_d);
        double ts;
        ts = anderson_darling_test(samples)*(pR_in_median - pR_out_median)/abs(pR_in_median - pR_out_median); // le pongo signo al TS segun la mediana
        if(R_in_median > R_out_median and pR_in_median > pR_out_median) FCmayor++, FCmayor_pes += abs(ts);
        else if(R_in_median < R_out_median and pR_in_median < pR_out_median) Fcmenor++, Fcmenor_pes += abs(ts);
        archivoTS << ts << " " << pR_out_median << " " << pR_in_median << " " << R_out_median << " " << R_in_median << endl;
        TSsum += abs(ts);
    }
    barraProgreso(N, N);
    archivoTS.close();

    ofstream archivoFC("Resultados/Univ/sc2_FC.dat");
    archivoFC << "FC mayor: " << static_cast<double>(FCmayor)/N << " (" << FCmayor << " de " << N << ")" << endl;
    archivoFC << "FC menor: " << static_cast<double>(Fcmenor)/N << " (" << Fcmenor << " de " << N << ")" << endl;
    archivoFC << "FC mayor ponderado: " << FCmayor_pes/TSsum << endl;
    archivoFC << "FC menor ponderado: " << Fcmenor_pes/TSsum << endl;
    archivoFC.close();

    clock_t end = clock();
    double elapsed_time = static_cast<double>(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << elapsed_time << " segundos." << endl;

    return 0;
}

// // calculo de TS total descartando un porcentaje
// int main(int argc, char** argv){
//     srand(time(NULL));
//     clock_t start = clock();
//     string nArchivoXmax = "../../Datos/Escenarios/Univ/2022_38EeV_Xmax_CenA_scISO.txt";
//     ifstream archivoXmax(nArchivoXmax);
//     if(!archivoXmax.is_open()){
//         cout << "No se pudo abrir el archivo con la info de Xmax: " << nArchivoXmax << endl;
//         exit(1);
//     }
//     else{
//         cout << "Extrayendo datos de Xmax de: " << nArchivoXmax << endl;
//     }

//     coordEc posCenA = {ang_a_rad(202.0), ang_a_rad(-43.0)};
//     float ventanaAngular = ang_a_rad(27.0);

//     unsigned long id;
//     float th, ra, dec, E, Xmax;
//     int Z;
//     vector<RayoCosmico2> datosAuger_dentro, datosAuger_fuera;
//     int nAuger = 0;
//     while(archivoXmax >> id >> ra >> dec >> th >> E >> Z >> Xmax){
//         if(Xmax == 0.0) continue; // descarto los eventos sin Xmax para este analisis
//         RayoCosmico2 rc;
//         rc.id = id;
//         rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
//         rc.E = E;
//         rc.th = ang_a_rad(th);
//         rc.Xmax = Xmax;
//         rc.Z = Z;
//         if(anguloEntreDosPuntos(rc.posTierra, posCenA) <= ventanaAngular)
//             datosAuger_dentro.push_back(rc);
//         else
//             datosAuger_fuera.push_back(rc);
//         nAuger++;
//     }
//     archivoXmax.close();
//     cout << "Numero de eventos total: " << nAuger << endl;

//     map<unsigned long, vector<RayoCosmico2>> datosAuger_dentroAgrupados = agruparPorID(datosAuger_dentro);
//     map<unsigned long, vector<RayoCosmico2>> datosAuger_fueraAgrupados = agruparPorID(datosAuger_fuera);
//     cout << "Numero de eventos dentro: " << datosAuger_dentroAgrupados.size() << endl;
//     cout << "Numero de eventos fuera: " << datosAuger_fueraAgrupados.size() << endl;

//     float porcentaje_a_descartar = 90;

//     ofstream archivoTS("Resultados/Univ/TSs_scISO_p90.dat", ios::app);
//     // Escribo encabezado solo si el archivo está vacío
//     if (archivoTS.tellp() == 0){
//         archivoTS << "TS" << " sign(R)" << " sign(pR)" << endl;
//     } 
//     int N = atoi(argv[1]); // Numero de realizaciones
//     int FCmayor = 0, Fcmenor = 0; //factor de credibilidad
//     double FCmayor_pes = 0, Fcmenor_pes = 0; //factor de credibilidad ponderado
//     double TSsum = 0.0;
//     for(int n = 0; n < N; n++){
//         if(n%(N/10) == 0) barraProgreso(n, N);
//         vector<RayoCosmico2> muestra_dentro = tomarMuestra(datosAuger_dentroAgrupados);
//         vector<RayoCosmico2> muestra_fuera = tomarMuestra(datosAuger_fueraAgrupados);
//         // Eligo una muestra cualquiera
//         vector<double> R_in, pR_in , R_out, pR_out;
//         for(int i = 0; i < muestra_dentro.size(); i++){
//             R_in.push_back(muestra_dentro[i].E/muestra_dentro[i].Z);
//             pR_in.push_back(pseudoRigidez(muestra_dentro[i].E,Xmax_a_Xmax19(muestra_dentro[i].E,muestra_dentro[i].Xmax)));
//         }
//         for(int i = 0; i < muestra_fuera.size(); i++){
//             R_out.push_back(muestra_fuera[i].E/muestra_fuera[i].Z);
//             pR_out.push_back(pseudoRigidez(muestra_fuera[i].E,Xmax_a_Xmax19(muestra_fuera[i].E,muestra_fuera[i].Xmax)));
//         }

//         thrust::device_vector<double> R_in_d(R_in.size());
//         thrust::device_vector<double> pR_in_d(pR_in.size());
//         thrust::device_vector<double> R_out_d(R_out.size());
//         thrust::device_vector<double> pR_out_d(pR_out.size());
//         thrust::copy(R_in.begin(), R_in.end(), R_in_d.begin());
//         thrust::copy(pR_in.begin(), pR_in.end(), pR_in_d.begin());
//         thrust::copy(R_out.begin(), R_out.end(), R_out_d.begin());
//         thrust::copy(pR_out.begin(), pR_out.end(), pR_out_d.begin());
//         // Descarta el porcentaje indicado de datos en ambos conjuntos
//         //junto los datos
//         thrust::device_vector<double> R_all(R_in_d.size() + R_out_d.size());
//         thrust::copy(R_in_d.begin(), R_in_d.end(), R_all.begin());
//         thrust::copy(R_out_d.begin(), R_out_d.end(), R_all.begin() + R_in_d.size());
//         thrust::sort(R_all.begin(), R_all.end());
//         double percentil_a_descartar = percentil(R_all, porcentaje_a_descartar);
//         // descarto los datos
//         thrust::device_vector<double> R_in_d_filtered(R_in_d.size());
//         auto end_in = thrust::copy_if(R_in_d.begin(), R_in_d.end(),
//                                       R_in_d_filtered.begin(),
//                                       [=] __host__ __device__ (double val) {
//                                           return val >= percentil_a_descartar;
//                                       });
//         R_in_d_filtered.resize(end_in - R_in_d_filtered.begin());
//         thrust::device_vector<double> R_out_d_filtered(R_out_d.size());
//         auto end_out = thrust::copy_if(R_out_d.begin(), R_out_d.end(),
//                                        R_out_d_filtered.begin(),
//                                        [=] __host__ __device__ (double val) {
//                                            return val >= percentil_a_descartar;
//                                        });
//         R_out_d_filtered.resize(end_out - R_out_d_filtered.begin());
//         R_in_d = R_in_d_filtered;
//         R_out_d = R_out_d_filtered;

//         double R_in_median = mediana(R_in_d);
//         double pR_in_median = mediana(pR_in_d);
//         double R_out_median = mediana(R_out_d);
//         double pR_out_median = mediana(pR_out_d);
//         // Aca aplico lo que hace Eric Mayotte para que el test sea sensible al orden
//         // double Xmax_in_mean = thrust::reduce(Xmax_in_d.begin(), Xmax_in_d.end())/Xmax_in.size();
//         // double Xmax_out_mean = thrust::reduce(Xmax_out_d.begin(), Xmax_out_d.end())/Xmax_out.size();
//         vector<thrust::device_vector<double>> samples;
//         samples.push_back(pR_in_d);
//         samples.push_back(pR_out_d);
//         double ts;
//         ts = anderson_darling_test(samples)*(pR_in_median - pR_out_median)/abs(pR_in_median - pR_out_median); // le pongo signo al TS segun la mediana
//         if(R_in_median > R_out_median and pR_in_median > pR_out_median) FCmayor++, FCmayor_pes += abs(ts);
//         else if(R_in_median < R_out_median and pR_in_median < pR_out_median) Fcmenor++, Fcmenor_pes += abs(ts);
//         archivoTS << ts << " " << (R_in_median > R_out_median ? 1 : -1) << " " << (pR_in_median > pR_out_median ? 1 : -1) << endl;
//         TSsum += abs(ts);
//     }
//     barraProgreso(N, N);
//     archivoTS.close();

//     ofstream archivoFC("Resultados/Univ/FC_scISO_p90.dat");
//     archivoFC << "FC mayor: " << static_cast<double>(FCmayor)/N << " (" << FCmayor << " de " << N << ")" << endl;
//     archivoFC << "FC menor: " << static_cast<double>(Fcmenor)/N << " (" << Fcmenor << " de " << N << ")" << endl;
//     archivoFC << "FC mayor ponderado: " << FCmayor_pes/TSsum << endl;
//     archivoFC << "FC menor ponderado: " << Fcmenor_pes/TSsum << endl;
//     archivoFC.close();

//     clock_t end = clock();
//     double elapsed_time = static_cast<double>(end - start) / CLOCKS_PER_SEC;
//     cout << "Tiempo de ejecucion: " << elapsed_time << " segundos." << endl;

//     return 0;
// }

// // calculo de TS total en Histograma
// int main(int argc, char** argv){
//     clock_t start = clock();

//     srand(time(NULL));
//     int nAuger = 1393;
//     // Leo datos
//     ifstream archivoXmax("evs_Xmax_CenA_fondo2.txt");
//     if(!archivoXmax.is_open()){
//         cout << "Error al abrir el archivo de Xmax" << endl;
//         return 1;
//     }
//     int id, Z, CenA_;
//     double E, Xmax_;
//     vector<vector<double>> Xmax_por_ev(nAuger);
//     vector<vector<double>> CenA_por_ev(nAuger);
//     while(archivoXmax >> id >> E >> Z >> Xmax_ >> CenA_){
//         // Xmax_por_ev[id].push_back(Xmax_);
//         Xmax_por_ev[id].push_back(pseudoRigidez(E,Xmax_a_Xmax19(E,Xmax_)));
//         CenA_por_ev[id].push_back(CenA_);
//     }
//     archivoXmax.close();

//     // Parametros del histograma
//     int tsMin = 0, tsMax = 50, nBins = 1000;
//     double binWidth = static_cast<double>(tsMax - tsMin) / nBins;
//     vector<double> binEdges(nBins + 1);
//     for(int i = 0; i <= nBins; i++){
//         binEdges[i] = tsMin + i * binWidth;
//     }

//     vector<unsigned long> hist(nBins, 0);
//     fstream archivoTS("sc1_hist.dat");
//     if (archivoTS.peek() != std::ifstream::traits_type::eof()) {
//         cout << "Leyendo datos de histograma existente..." << endl;
//         double binStart, binEnd;
//         int count;
//         while (archivoTS >> binStart >> binEnd >> count) {
//             int binIndex = static_cast<int>((binStart - tsMin) / binWidth);
//             if (binIndex >= 0 && binIndex < nBins) {
//                 hist[binIndex] = count;
//             }
//         }
//         archivoTS.close();
//     }

//     int N = atoi(argv[1]); // Numero de realizaciones
//     for(int n = 0; n < N; n++){
//         // Eligo una muestra cualquiera
//         vector<double> Xmax_in , Xmax_out;
//         for(int i = 0; i < nAuger; i++){
//             int r = rand()%Xmax_por_ev[i].size();
//             if(CenA_por_ev[i][r]) Xmax_in.push_back(Xmax_por_ev[i][r]);
//             else Xmax_out.push_back(Xmax_por_ev[i][r]);
//         }
//         thrust::device_vector<double> Xmax_in_d(Xmax_in.size());
//         thrust::device_vector<double> Xmax_out_d(Xmax_out.size());
//         thrust::copy(Xmax_in.begin(), Xmax_in.end(), Xmax_in_d.begin());
//         thrust::copy(Xmax_out.begin(), Xmax_out.end(), Xmax_out_d.begin());
//         // Aca aplico lo que hace Eric Mayotte para que el test sea sensible al orden
//         // double Xmax_in_mean = thrust::reduce(Xmax_in_d.begin(), Xmax_in_d.end())/Xmax_in.size();
//         // double Xmax_out_mean = thrust::reduce(Xmax_out_d.begin(), Xmax_out_d.end())/Xmax_out.size();
//         vector<thrust::device_vector<double>> samples;
//         samples.push_back(Xmax_in_d);
//         samples.push_back(Xmax_out_d);
//         double ts;
//         ts = anderson_darling_test(samples);
//         // if(Xmax_in_mean < Xmax_out_mean) ts = -3; // esta bien?
//         // else ts = anderson_darling_test(samples);
//         // Encuentro el bin correspondiente al valor de ts
//         int binIndex = static_cast<int>((ts - tsMin) / binWidth);
//         if(binIndex >= 0 && binIndex < nBins) {
//             hist[binIndex]++;
//         }
//         else{
//             cout << "Warning: ts value out of bounds: " << ts << endl;
//         }
//     }

//     archivoTS.open("sc1_hist.dat", ios::out | ios::trunc);
//     for(int n = 0; n < nBins; n++) {
//         archivoTS << binEdges[n] << " " << binEdges[n + 1] << " " << hist[n] << endl;
//     }
//     archivoTS.close();

//     clock_t end = clock();
//     double elapsed_time = static_cast<double>(end - start) / CLOCKS_PER_SEC;
//     cout << "Tiempo de ejecucion: " << elapsed_time << " segundos." << endl;

//     return 0;
// }

void separarDatos(const vector<double>& datos, vector<double> &datos_separados, double lim1, double lim2){
    for(double dato : datos){
        if(dato >= lim1 && dato <= lim2){
            datos_separados.push_back(dato);
        }
    }
}

// // calculo de TS en bins
// int main(int argc, char** argv){
//     srand(time(NULL));
//     int nAuger = 1393;
//     // Leo datos
//     ifstream archivoXmax("Datos/evs_Xmax_CenA_33He67N.txt");
//     if(!archivoXmax.is_open()){
//         cout << "Error al abrir el archivo" << endl;
//         return 1;
//     }
//     int id, Z, CenA_;
//     double E, Xmax_;
//     vector<vector<double>> Xmax_por_ev(nAuger);
//     vector<vector<double>> CenA_por_ev(nAuger);
//     while(archivoXmax >> id >> E >> Z >> Xmax_ >> CenA_){
//         // Xmax_por_ev[id].push_back(Xmax_);
//         Xmax_por_ev[id].push_back(pseudoRigidez(E,Xmax_a_Xmax19(E,Xmax_)));
//         CenA_por_ev[id].push_back(CenA_);
//     }

//     vector<vector<double>> percentiles = {{0.0,10.0},{10.0,20.0},{20.0,30.0},{30.0,40.0},{40.0,50.0},{50.0,60.0},
//                                         {60.0,70.0},{70.0,80.0},{80.0,90.0},{90.0,100.0}}; // percentiles en los que voy a binear
//     vector<vector<double>> TS;
//     int N = atoi(argv[1]); // Numero de realizaciones
//     for(int n = 0; n < N; n++){
//         // Eligo una muestra cualquiera
//         vector<double> Xmax_in , Xmax_out;
//         for(int i = 0; i < nAuger; i++){
//             int r = rand()%Xmax_por_ev[i].size();
//             if(CenA_por_ev[i][r]) Xmax_in.push_back(Xmax_por_ev[i][r]);
//             else Xmax_out.push_back(Xmax_por_ev[i][r]);
//         }
//         for(vector<double> rango: percentiles){
//             vector<double> Xmax_in_bin, Xmax_out_bin;
//             double lim1 = percentile(Xmax_in, rango[0]);
//             double lim2 = percentile(Xmax_in, rango[1]);
//             separarDatos(Xmax_in, Xmax_in_bin, lim1, lim2);
//             lim1 = percentile(Xmax_out, rango[0]);
//             lim2 = percentile(Xmax_out, rango[1]);
//             separarDatos(Xmax_out, Xmax_out_bin, lim1, lim2);
//             thrust::device_vector<double> Xmax_in_d(Xmax_in_bin.size());
//             thrust::device_vector<double> Xmax_out_d(Xmax_out_bin.size());
//             thrust::copy(Xmax_in_bin.begin(), Xmax_in_bin.end(), Xmax_in_d.begin());
//             thrust::copy(Xmax_out_bin.begin(), Xmax_out_bin.end(), Xmax_out_d.begin());
//             // Aca aplico lo que hace Eric Mayotte para que el test sea sensible al orden
//             double Xmax_in_mean = thrust::reduce(Xmax_in_d.begin(), Xmax_in_d.end())/Xmax_in.size();
//             double Xmax_out_mean = thrust::reduce(Xmax_out_d.begin(), Xmax_out_d.end())/Xmax_out.size();
//             vector<thrust::device_vector<double>> samples;
//             samples.push_back(Xmax_in_d);
//             samples.push_back(Xmax_out_d);
//             double ts;
//             ts = anderson_darling_test(samples);
//             // if(Xmax_in_mean < Xmax_out_mean) ts = -3; // esta bien?
//             // else ts = anderson_darling_test(samples);
//             TS.push_back({rango[0],ts});
//         }
//     }

//     ofstream archivoTS("sc1_pR_ts_bineado.txt");
//     for(int n = 0; n < TS.size(); n++) archivoTS << TS[n][0] << " " << TS[n][1] << endl;

//     return 0;
// }