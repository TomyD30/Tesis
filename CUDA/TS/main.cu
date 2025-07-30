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

using namespace std;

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

// // calculo de TS total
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

//     vector<double> TS;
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
//         // vector<thrust::device_vector<double>> samples;
//         // samples.push_back(Xmax_in_d);
//         // samples.push_back(Xmax_out_d);
//         double ts;
//         ts = anderson_darling_test(samples);
//         // if(Xmax_in_mean < Xmax_out_mean) ts = -3; // esta bien?
//         // else ts = anderson_darling_test(samples);
//         TS.push_back(ts);
//     }

//     ofstream archivoTS("sc1_pR_ts_ordenado.txt");
//     for(int n = 0; n < N; n++) archivoTS << TS[n] << endl;

//     return 0;
// }

// calculo de TS total en Histograma
int main(int argc, char** argv){
    clock_t start = clock();

    srand(time(NULL));
    int nAuger = 1393;
    // Leo datos
    ifstream archivoXmax("evs_Xmax_CenA_fondo2.txt");
    if(!archivoXmax.is_open()){
        cout << "Error al abrir el archivo de Xmax" << endl;
        return 1;
    }
    int id, Z, CenA_;
    double E, Xmax_;
    vector<vector<double>> Xmax_por_ev(nAuger);
    vector<vector<double>> CenA_por_ev(nAuger);
    while(archivoXmax >> id >> E >> Z >> Xmax_ >> CenA_){
        // Xmax_por_ev[id].push_back(Xmax_);
        Xmax_por_ev[id].push_back(pseudoRigidez(E,Xmax_a_Xmax19(E,Xmax_)));
        CenA_por_ev[id].push_back(CenA_);
    }
    archivoXmax.close();

    // Parametros del histograma
    int tsMin = 0, tsMax = 50, nBins = 1000;
    double binWidth = static_cast<double>(tsMax - tsMin) / nBins;
    vector<double> binEdges(nBins + 1);
    for(int i = 0; i <= nBins; i++){
        binEdges[i] = tsMin + i * binWidth;
    }

    vector<unsigned long> hist(nBins, 0);
    fstream archivoTS("sc1_hist.dat");
    if (archivoTS.peek() != std::ifstream::traits_type::eof()) {
        cout << "Leyendo datos de histograma existente..." << endl;
        double binStart, binEnd;
        int count;
        while (archivoTS >> binStart >> binEnd >> count) {
            int binIndex = static_cast<int>((binStart - tsMin) / binWidth);
            if (binIndex >= 0 && binIndex < nBins) {
                hist[binIndex] = count;
            }
        }
        archivoTS.close();
    }

    int N = atoi(argv[1]); // Numero de realizaciones
    for(int n = 0; n < N; n++){
        // Eligo una muestra cualquiera
        vector<double> Xmax_in , Xmax_out;
        for(int i = 0; i < nAuger; i++){
            int r = rand()%Xmax_por_ev[i].size();
            if(CenA_por_ev[i][r]) Xmax_in.push_back(Xmax_por_ev[i][r]);
            else Xmax_out.push_back(Xmax_por_ev[i][r]);
        }
        thrust::device_vector<double> Xmax_in_d(Xmax_in.size());
        thrust::device_vector<double> Xmax_out_d(Xmax_out.size());
        thrust::copy(Xmax_in.begin(), Xmax_in.end(), Xmax_in_d.begin());
        thrust::copy(Xmax_out.begin(), Xmax_out.end(), Xmax_out_d.begin());
        // Aca aplico lo que hace Eric Mayotte para que el test sea sensible al orden
        // double Xmax_in_mean = thrust::reduce(Xmax_in_d.begin(), Xmax_in_d.end())/Xmax_in.size();
        // double Xmax_out_mean = thrust::reduce(Xmax_out_d.begin(), Xmax_out_d.end())/Xmax_out.size();
        vector<thrust::device_vector<double>> samples;
        samples.push_back(Xmax_in_d);
        samples.push_back(Xmax_out_d);
        double ts;
        ts = anderson_darling_test(samples);
        // if(Xmax_in_mean < Xmax_out_mean) ts = -3; // esta bien?
        // else ts = anderson_darling_test(samples);
        // Encuentro el bin correspondiente al valor de ts
        int binIndex = static_cast<int>((ts - tsMin) / binWidth);
        if(binIndex >= 0 && binIndex < nBins) {
            hist[binIndex]++;
        }
        else{
            cout << "Warning: ts value out of bounds: " << ts << endl;
        }
    }

    archivoTS.open("sc1_hist.dat", ios::out | ios::trunc);
    for(int n = 0; n < nBins; n++) {
        archivoTS << binEdges[n] << " " << binEdges[n + 1] << " " << hist[n] << endl;
    }
    archivoTS.close();

    clock_t end = clock();
    double elapsed_time = static_cast<double>(end - start) / CLOCKS_PER_SEC;
    cout << "Tiempo de ejecucion: " << elapsed_time << " segundos." << endl;

    return 0;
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