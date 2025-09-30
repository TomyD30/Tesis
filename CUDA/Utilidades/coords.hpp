#pragma once

#include <iostream>
#include <cmath>

using namespace std;

#define M_PI 3.14159265358979323846

struct coordEsf{
    //esf: ang1=phi, ang2=theta | eq: ang1=ra, ang2=dec; | gal: ang1=l, ang2=b
    double ang1, ang2;
    // string sist; //indica el sistema de coordenadas
};

const double EQ_TO_GAL[3][3] = {
    {-0.0548755604, -0.8734370902, -0.4838350155},
    { 0.4941094279, -0.4448296300,  0.7469822445},
    {-0.8676661490, -0.1980763734,  0.4559837762}
};

const double GAL_TO_EQ[3][3] = {
    {-0.0548755604,  0.4941094279, -0.8676661490},
    {-0.8734370902, -0.4448296300, -0.1980763734},
    {-0.4838350155,  0.7469822445,  0.4559837762}
};

constexpr double ang_a_rad(double deg) { return deg*M_PI/180.0; }
constexpr double rad_a_ang(double rad) { return rad*180.0/M_PI; }

coordEsf cambioDeCoordenadas(const coordEsf &pos, string coordI = "G", string coordF = "eq");