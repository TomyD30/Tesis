/* SCHEME RING
Codigo de https://healpix.sourceforge.io/downloads.php
*/

#include "healpix.cuh"

__host__ __device__ void pix2loc(int pix, double &z, double &phi, double &sth, bool &have_sth){
    have_sth=false;
    int npface = NSIDE*NSIDE;
    int ncap  = (npface-NSIDE)<<1;
    double fact2 = 1.0/(3*NSIDE*NSIDE);
    double fact1 = (NSIDE<<1)*fact2;
    int order = ::log2f(NSIDE);
    int npix = 12*npface;
    if (pix<ncap){// North Polar cap
        int iring = (1+::sqrtf(1+2*pix))/2; // counted from North pole
        int iphi  = (pix+1) - 2*iring*(iring-1);

        double tmp=(iring*iring)*fact2;
        z = 1.0 - tmp;
        if (z>0.99) { sth=::sqrtf(tmp*(2.-tmp)); have_sth=true; }
        phi = (iphi-0.5) * (M_PI/2)/iring;
    }
    else if (pix<(npix-ncap)){ // Equatorial region
        int nl4 = 4*NSIDE;
        int ip  = pix - ncap;
        int tmp = (order>=0) ? ip>>(order+2) : ip/nl4;
        int iring = tmp + NSIDE,
        iphi = ip-nl4*tmp+1;
        // 1 if iring+NSIDE is odd, 1/2 otherwise
        double fodd = ((iring+NSIDE)&1) ? 1 : 0.5;

        z = (2*NSIDE-iring)*fact1;
        phi = (iphi-fodd) * M_PI*0.75*fact1;
    }
    else{// South Polar cap
        int ip = npix - pix;
        int iring = (1+::sqrtf(2*ip-1))/2; // counted from South pole
        int iphi  = 4*iring + 1 - (ip - 2*iring*(iring-1));

        double tmp=(iring*iring)*fact2;
        z = tmp - 1.0;
        if (z<-0.99) { sth=::sqrtf(tmp*(2.-tmp)); have_sth=true; }
        phi = (iphi-0.5) * (M_PI/2)/iring;
    }
    if(phi >= 2*M_PI or phi < 0 or z > 1 or z < -1) {
        printf("pix: %d z: %f phi: %f\n", pix, z, phi);
        printf("Region: %s\n", (pix<ncap ? "North Polar Cap" : (pix<(npix-ncap) ? "Equatorial region" : "South Polar Cap")));
        printf("Coordenadas fuera de rango\n");
    }
}

__host__ __device__ coordEsf pix2ang(int pix){
    double z, phi, sth;
    bool have_sth;
    pix2loc(pix,z,phi,sth,have_sth);
    coordEsf pos;
    if(have_sth) {
        pos = {phi, acos(z)};
    } else {
        pos = {phi, acos(z)};
    }
    return pos;
}

__host__ __device__ double fmodulo(double x, double y) {
    double result = fmod(x, y); // Utiliza la función estándar fmod para calcular el módulo
    if (result < 0) {
        result += y; // Ajusta el resultado para que esté en el rango [0, y)
    }
    return result;
}
__host__ __device__ int loc2pix(double z, double phi, double sth, bool have_sth){
    double za = abs(z);
    double tt = fmodulo(phi*2.0/M_PI,4.0); // in [0,4)
    int npface = NSIDE*NSIDE;
    int ncap  = (npface-NSIDE)<<1;
    double fact2 = 1.0/(3*NSIDE*NSIDE);
    double fact1 = (NSIDE<<1)*fact2;
    int order = ::log2f(NSIDE);
    int npix = 12*npface;

    if (za<=2.0/3.0) // Equatorial region
        {
        int nl4 = 4*NSIDE;
        double temp1 = NSIDE*(0.5+tt);
        double temp2 = NSIDE*z*0.75;
        int jp = int(temp1-temp2); // index of  ascending edge line
        int jm = int(temp1+temp2); // index of descending edge line

        // ring number counted from z=2/3
        int ir = NSIDE + 1 + jp - jm; // in {1,2n+1}
        int kshift = 1-(ir&1); // kshift=1 if ir even, 0 otherwise

        int t1 = jp+jm-NSIDE+kshift+1+nl4+nl4;
        int ip = (order>0) ?
        (t1>>1)&(nl4-1) : ((t1>>1)%nl4); // in {0,4n-1}

        return ncap + (ir-1)*nl4 + ip;
        }
    else  // North & South polar caps
        {
        double tp = tt-int(tt);
        double tmp = ((za<0.99)||(!have_sth)) ?
                    NSIDE*sqrt(3*(1-za)) :
                    NSIDE*sth/sqrt((1.+za)/3.);

        int jp = int(tp*tmp); // increasing edge line index
        int jm = int((1.0-tp)*tmp); // decreasing edge line index

        int ir = jp+jm+1; // ring number counted from the closest pole
        int ip = int(tt*ir); // in {0,4*ir-1}
        // planck_assert((ip>=0)&&(ip<4*ir),"must not happen");
        //ip %= 4*ir;

        return (z>0)  ?  2*ir*(ir-1) + ip  :  npix - 2*ir*(ir+1) + ip;
        }
}
//tipo= esf: si esta en esfericas, cel = si esta en coordenadas celestes (la que sea)
__host__ __device__ int ang2pix(const coordEsf &pos, bool coordCeleste){
    double ang1 = pos.ang1, ang2 = pos.ang2;
    if(coordCeleste) ang2 = M_PI/2 - ang2; // paso de coord ecuatoriales a esfericas (las que necesitan las otras funcs)
    return ((ang2<0.01) || (ang2 > 3.14159-0.01)) ?
        loc2pix(cos(ang2),ang1,sin(ang2),true) :
        loc2pix(cos(ang2),ang1,0.,false);
}

__host__ __device__ coordEsf* obtenerPixeles(){
    coordEsf *pixeles = new coordEsf[NPIX];
    for(int i = 0; i < NPIX ; i++) pixeles[i] = pix2ang(i), pixeles[i].ang2 = M_PI/2 - pixeles[i].ang2; // Convierto a coordenadas celestes, despues si quiero eq o gal es por interpretacion
    return pixeles;
}