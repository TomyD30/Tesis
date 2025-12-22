#include <iostream>
#include <fstream>
#include <vector>
#include <sstream>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/transform_reduce.h>
#include <thrust/extrema.h>
#include <thrust/reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>

#include "../Utilidades/healpix.cuh"
#include "../Utilidades/cuda.cuh"
#include "../Utilidades/GenXmax/genXmax.hpp"
#include "../Utilidades/funcsExtras.hpp"

#include <map>
#include <random>
#include <set>

double expoAuger(double dec, double theta_min, double theta_max);

struct Mapa{
    int npix;
    coordEsf *pixeles;
    double *valores;
};

Mapa obtenerMapa(int nside);

// Funciones de likelihood
struct Objeto{
    coordEsf pos;
    double flujo_aten; //flujo atenuado
};
struct Objetos{
    int n;
    coordEsf *pos;
    double *flujo_aten;
};

__host__ __device__ double sumar(double *vec, int n);

__device__ float productoPunto(coordEsf p1, coordEsf p2);

__global__ void precalcularSenalObjetos(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, double *w, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s);
__global__ void precalcularSenalObjetos2(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, double *w1, double *w2, int nObj, coordEsf *obj_pos, double *obj_flujo_aten1, double *obj_flujo_aten2, double *s);
__global__ void precalcularSenalObjetos3(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, double *w1, double *w2, double theta2, int nObj, coordEsf *obj_pos, double *obj_flujo_aten1, double *obj_flujo_aten2, double *s);

Objetos cargarModelo(string archivo, string coordA, string coordF, string unit);
void actualizarFlujos(Objetos &objetos, const string nombreArchivo);

struct RayoCosmico{
    unsigned long id;
    coordEsf posTierra;
    float E;
    float th;
    float Xmax;
};
struct RayosCosmicos{
    int n;
    unsigned long *id;
    coordEsf *posTierra;
    float *E;
    float *th;
    float *Xmax;
};

RayosCosmicos cargarDatosAuger(string NarchivoAuger, float Emin, string coordA, string coordF, string unit, bool hor);

void cargarDatosAuger(string NarchivoAuger, float Emin, string coordA, string coordF, string unit, bool hor, vector<RayoCosmico> &evsAuger);

void cargarDatosAugerConXmax(string NarchivoAuger, float Emin, string coordA, string coordF, string unit, bool hor,vector<RayoCosmico> &evsAuger, bool incluirXmax0 = true);

RayosCosmicos agruparYTomarMuestra(RayosCosmicos &evsAuger);

const float fracVert = 0.7728201; //fraccion de cascadas verticales (calculada con HEFD_ICRC2023_20EeV_Id_sId_Neigh_POS_UTC_Th_Ph_RA_Dec_l_b_E)
const float theta_minV = 0.0 , theta_maxV = 60.0/180.0 * M_PI; //angulo cenital minimo y maximo para cascadas verticales
const float theta_minI = 60.0/180.0 * M_PI , theta_maxI = 80.0/180.0 * M_PI; //angulo cenital minimo y maximo para cascadas inclinadas
float declinacion(float theta, float phi);

coordEsf angsIsotropicos(mt19937 &gen, float f = fracVert);

struct resultTS{
    double tsmax;
    double thetamax;
    double alphamax;
};

void calcularTSs(int npix, int npixDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *normas_ptr, double *s_por_pix_ptr, double *n_H0_d, int *conteoEventos, int *pixelesDatos, thrust::device_vector<double> &TSs);

//
__global__ void calcularSenalObjetos(double theta, coordEsf *pixeles, double *w, int nObj, coordEsf *obj_pos, double *obj_flujo_aten, double *s);

void calcularTSs2(int npix, int npixDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *normas_1_ptr, double *normas_2_ptr, double *s_por_theta_y_pix_ptr_1, double *s_por_theta_y_pix_ptr_2, double *n_H0_d, int *conteoEventos, int *pixelesDatos, double theta2, double alpha2, double f1, double f2, thrust::device_vector<double> &TSs);

void calcularTSs2_2(int npix, int npixDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *normas_1_ptr, double *normas_2_ptr, double *s_por_theta_y_pix_ptr_1, double *s_por_theta_y_pix_ptr_2, double *n_H0_d, int *conteoEventos, int *pixelesDatos, double theta2, 
                    thrust::device_vector<double> &TSs);

//

void calcularTSs2Pob(int npix, int npixDatos, int *pixelesDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *nH0_1, double *nH0_2,
                    double *s_por_por_theta_y_pix_1, double *s_por_por_theta_y_pix_2,
                    double *norm_por_theta_1, double *norm_por_theta_2,
                    int *conteoEventos1, int *conteoEventos2,
                    thrust::device_vector<double> &TSs);
__global__ void precalcularSenalObjetos2Pob(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, int nObj, coordEsf *obj_pos, double *w1, double *w2, double *obj_flujo_aten1, double *obj_flujo_aten2, double *s1, double *s2);

void calcularTSs2Pob_2(int npix, int npixDatos, int *pixelesDatos, int nThetas, int nAlphas, double limtheta1, double steptheta, double limalpha1, double stepalpha,
                    double *nH0_1, double *nH0_2,
                    double *s_por_por_theta_y_pix_1, double *s_por_por_theta_y_pix_2,
                    double *norm_por_theta_1, double *norm_por_theta_2,
                    int *conteoEventos1, int *conteoEventos2,
                    double theta1, double alpha1,
                    thrust::device_vector<double> &TSs);

__global__ void precalcularSenalObjetos2Pob_4(int ntheta, double limtheta1, double steptheta, int npix, coordEsf *pixeles, int nObj, coordEsf *obj_pos, double *w1, double *w2, double *obj_flujo_aten1, double *obj_flujo_aten2, double *s1, double *s2, double p);