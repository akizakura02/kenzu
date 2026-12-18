/* ボクセル有限要素法（8 節点の立方体要素、行列を作らない前処理つき共役勾配法）
 * gcc -O3 -march=native -fopenmp -shared -fPIC -o voxfem.so voxfem.c -lm
 * conn[ne][8]: 要素の節点番号、E[ne]: 要素のヤング率、fix[nn*3]: 1 なら固定、f[nn*3]: 節点の力、u: 変位（出力）、sig[ne][6]: 要素中心の応力 (xx,yy,zz,xy,yz,zx)
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static const int CX[8][3] = {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};

static void dshape(const double *x, double h, double B[8][3]) {            /* x: 0..1 の要素内座標 */
    for (int a = 0; a < 8; a++) {
        double n[3], d[3];
        for (int k = 0; k < 3; k++) { n[k] = CX[a][k] ? x[k] : 1 - x[k]; d[k] = (CX[a][k] ? 1.0 : -1.0) / h; }
        B[a][0] = d[0] * n[1] * n[2]; B[a][1] = n[0] * d[1] * n[2]; B[a][2] = n[0] * n[1] * d[2];
    }
}

static void stiffness(double nu, double h, double K[24][24]) {              /* E = 1 */
    double la = nu / ((1 + nu) * (1 - 2 * nu)), mu = 0.5 / (1 + nu), g = 0.5 / sqrt(3.0);
    memset(K, 0, sizeof(double) * 576);
    for (int q = 0; q < 8; q++) {
        double x[3] = {0.5 + (CX[q][0] ? g : -g), 0.5 + (CX[q][1] ? g : -g), 0.5 + (CX[q][2] ? g : -g)}, B[8][3];
        dshape(x, h, B);
        double w = h * h * h / 8;
        for (int a = 0; a < 8; a++) for (int b = 0; b < 8; b++) {
            double dot = B[a][0] * B[b][0] + B[a][1] * B[b][1] + B[a][2] * B[b][2];
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
                K[3 * a + i][3 * b + j] += w * (la * B[a][i] * B[b][j] + mu * B[a][j] * B[b][i] + (i == j ? mu * dot : 0));
        }
    }
}

int solve(int nn, int ne, const int *conn, const float *E, const unsigned char *fix, const double *f, double *u, double *sig, double h, double nu, double tol, int maxit, double *res) {
    double K[24][24]; float Kf[24][24];
    stiffness(nu, h, K);
    for (int i = 0; i < 24; i++) for (int j = 0; j < 24; j++) Kf[i][j] = (float)K[i][j];
    int n = 3 * nn, nt = omp_get_max_threads();
    double *r = malloc(n * 8), *z = malloc(n * 8), *p = malloc(n * 8), *Ap = malloc(n * 8), *D = calloc(n, 8);
    double *buf = malloc((size_t)n * 8 * nt);
    for (int e = 0; e < ne; e++) for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) D[3 * conn[8 * e + a] + i] += E[e] * K[3 * a + i][3 * a + i];
    double rz = 0, r0 = 0;
    memset(u, 0, n * 8);
    for (int i = 0; i < n; i++) { r[i] = fix[i] ? 0 : f[i]; z[i] = D[i] > 0 ? r[i] / D[i] : 0; p[i] = z[i]; rz += r[i] * z[i]; r0 += r[i] * r[i]; }
    int it;
    for (it = 0; it < maxit; it++) {
        #pragma omp parallel
        {
            int t = omp_get_thread_num();
            double *y = buf + (size_t)n * t;
            memset(y, 0, n * 8);
            #pragma omp for schedule(static)
            for (int e = 0; e < ne; e++) {
                float x[24], v[24] = {0};
                const int *c = conn + 8 * e;
                for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) x[3 * a + i] = (float)p[3 * c[a] + i];
                for (int j = 0; j < 24; j++) { float xj = x[j]; for (int i = 0; i < 24; i++) v[i] += Kf[j][i] * xj; }
                for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) y[3 * c[a] + i] += (double)E[e] * v[3 * a + i];
            }
            #pragma omp for schedule(static)
            for (int i = 0; i < n; i++) { double s = 0; for (int k = 0; k < nt; k++) s += buf[(size_t)n * k + i]; Ap[i] = fix[i] ? 0 : s; }
        }
        double pAp = 0, rr = 0, rzn = 0;
        #pragma omp parallel for reduction(+:pAp)
        for (int i = 0; i < n; i++) pAp += p[i] * Ap[i];
        double al = rz / pAp;
        #pragma omp parallel for reduction(+:rr,rzn)
        for (int i = 0; i < n; i++) { u[i] += al * p[i]; r[i] -= al * Ap[i]; z[i] = D[i] > 0 ? r[i] / D[i] : 0; rr += r[i] * r[i]; rzn += r[i] * z[i]; }
        *res = sqrt(rr / r0);
        if (*res < tol) { it++; break; }
        double be = rzn / rz; rz = rzn;
        #pragma omp parallel for
        for (int i = 0; i < n; i++) p[i] = z[i] + be * p[i];
    }
    double xc[3] = {0.5, 0.5, 0.5}, B[8][3];
    dshape(xc, h, B);
    double la = nu / ((1 + nu) * (1 - 2 * nu)), mu = 0.5 / (1 + nu);
    for (int e = 0; e < ne; e++) {
        double G[3][3] = {{0}};
        for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) G[i][j] += u[3 * conn[8 * e + a] + i] * B[a][j];
        double tr = G[0][0] + G[1][1] + G[2][2], *s = sig + 6 * e;
        for (int i = 0; i < 3; i++) s[i] = E[e] * (la * tr + 2 * mu * G[i][i]);
        s[3] = E[e] * mu * (G[0][1] + G[1][0]); s[4] = E[e] * mu * (G[1][2] + G[2][1]); s[5] = E[e] * mu * (G[2][0] + G[0][2]);
    }
    free(r); free(z); free(p); free(Ap); free(D); free(buf);
    return it;
}
