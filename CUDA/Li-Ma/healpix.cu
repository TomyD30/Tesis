#include "healpix.cuh"

// int pos_a_idx(coordEsf pos, int Nside) { //chequear esto
//     double theta = pos.theta;
//     double phi = pos.phi;
//     if (theta < 0 || theta > PI || phi < 0 || phi >= 2 * PI) {
//         throw std::out_of_range("Coordenadas fuera de rango.");
//     }

//     int Npix = 12 * Nside * Nside;
//     double z = std::cos(theta);
//     int ncap = 2 * Nside * (Nside - 1);

//     if (z >= 1 - (2.0 / 3.0)) {  // Casquete norte
//         int iring = static_cast<int>(std::sqrt(3 * Nside * Nside * (1 - z)));
//         int i = static_cast<int>(phi / (PI / (2 * iring)));
//         return 2 * iring * (iring - 1) + i;
//     } else if (z <= -1 + (2.0 / 3.0)) {  // Casquete sur
//         int iring = static_cast<int>(std::sqrt(3 * Nside * Nside * (1 + z)));
//         int i = static_cast<int>(phi / (PI / (2 * iring)));
//         return Npix - 1 - (2 * iring * (iring - 1) + i);
//     } else {  // Zona ecuatorial
//         int iring = static_cast<int>((2 * Nside * (1 - z)) + Nside);
//         int i = static_cast<int>(phi / (PI / (2 * Nside)));
//         return ncap + (iring - Nside) * (4 * Nside) + i;
//     }
// }

void pix2loc(int pix, double &z, double &phi, double &sth, bool &have_sth, int nside){
    have_sth=false;
    int npface = nside*nside;
    int ncap  = (npface-nside)<<1;
    double fact2 = 1.0/(3*nside*nside);
    double fact1 = (nside<<1)*fact2;
    int order = log2(nside);
    int npix = 12*npface;
    if (pix<ncap){// North Polar cap
        int iring = (1+sqrt(1+2*pix))/2; // counted from North pole
        int iphi  = (pix+1) - 2*iring*(iring-1);

        double tmp=(iring*iring)*fact2;
        z = 1.0 - tmp;
        if (z>0.99) { sth=sqrt(tmp*(2.-tmp)); have_sth=true; }
        phi = (iphi-0.5) * (PI/2)/iring;
    }
    else if (pix<(npix-ncap)){ // Equatorial region
        int nl4 = 4*nside;
        int ip  = pix - ncap;
        int tmp = (order>=0) ? ip>>(order+2) : ip/nl4;
        int iring = tmp + nside,
        iphi = ip-nl4*tmp+1;
        // 1 if iring+nside is odd, 1/2 otherwise
        double fodd = ((iring+nside)&1) ? 1 : 0.5;

        z = (2*nside-iring)*fact1;
        phi = (iphi-fodd) * PI*0.75*fact1;
    }
    else{// South Polar cap
        int ip = npix - pix;
        int iring = (1+sqrt(2*ip-1))/2; // counted from South pole
        int iphi  = 4*iring + 1 - (ip - 2*iring*(iring-1));

        double tmp=(iring*iring)*fact2;
        z = tmp - 1.0;
        if (z<-0.99) { sth=sqrt(tmp*(2.-tmp)); have_sth=true; }
        phi = (iphi-0.5) * (PI/2)/iring;
    }
    if(phi >= 2*PI or phi < 0 or z > 1 or z < -1) {
        std::cout << "pix: " << pix << " z: " << z << " phi: " << phi << std::endl;
        std::cout << "Region: " << (pix<ncap ? "North Polar Cap" : (pix<(npix-ncap) ? "Equatorial region" : "South Polar Cap")) << std::endl;
        throw std::out_of_range("Coordenadas fuera de rango.");
    }
}

coordEsf pix_a_pos(int pix, int nside){
    double z, phi, sth;
    bool have_sth;
    pix2loc(pix,z,phi,sth,have_sth,nside);
    coordEsf pos;
    if(have_sth) {
        pos = {atan2(sth, z), phi};
    } else {
        pos = {acos(z), phi};
    }
    return pos;
}

// coordEsf pix2ang(int pix, int Nside){
//     double theta, phi;
//     int npix = 12 * Nside * Nside;  // Número total de píxeles
//     int ncap = 2 * Nside * (Nside - 1);  // Píxeles en los casquetes

//     if (pix < ncap){  // Casquete norte
//         int iring = static_cast<int>(0.5 + sqrt(0.5 * pix + 0.25));
//         int iphi = pix - 2 * iring * (iring - 1);
//         int nphi = 4 * iring;
//         theta = acos(1.0 - iring * iring / (4.0 * Nside * Nside));
//         phi = (iphi + 0.5) * (2.0 * PI / nphi);
//     } else if (pix < npix - ncap) {  // Zona ecuatorial
//         int ip = pix - ncap;
//         int iring = ip / (4 * Nside) + Nside;
//         int iphi = ip % (4 * Nside);
//         theta = acos((2.0 * Nside - iring) / (2.0 * Nside));
//         phi = (iphi - 0.5) * (PI / (2.0 * Nside));
//     } else {  // Casquete sur
//         int ip = npix - pix - 1;
//         int iring = static_cast<int>(0.5 + sqrt(0.5 * ip - 0.25));
//         // int iphi = ip - 2 * iring * (iring - 1);
//         int iphi  = 4*iring + 1 - (ip - 2*iring*(iring-1));
//         int nphi = 4 * iring;
//         theta = acos(-1.0 + iring * iring / (3.0 * Nside * Nside));
//         phi = (iphi - 0.5) * (2.0 * PI / nphi);
//     }
//     return {theta, phi};
// }