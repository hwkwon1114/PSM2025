///////////////////////////////////////////////////////////////////////////////
//
// HLBFGS (trimmed to two-loop L-BFGS recurrence and diagonal scaling)
// http://www.loria.fr/~liuyang/software/HLBFGS/
// Version 1.2 (2010), Copyright (C) 2009--2010 Yang Liu
//
///////////////////////////////////////////////////////////////////////////////

#include "HLBFGS.h"
#include "HLBFGS_BLAS.h"

void INIT_HLBFGS(double PARAMETERS[], int INFO[])
{
    PARAMETERS[0] = 1.0e-4;  // ftol
    PARAMETERS[1] = 1.0e-16; // xtol
    PARAMETERS[2] = 0.9;     // gtol
    PARAMETERS[3] = 1.0e-20; // stpmin
    PARAMETERS[4] = 1.0e+20; // stpmax
    PARAMETERS[5] = 1.0e-9;  // ||g||/max(1,||x||)
    PARAMETERS[6] = 1.0e-10; // ||g||

    INFO[0] = 20;     // max_fev_in_linesearch
    INFO[1] = 0;      // total_num_fev
    INFO[2] = 0;      // iter
    INFO[3] = 0;      // update strategy. 0: standard lbfgs, 1: m1qn3
    INFO[4] = 100000; // max iterations
    INFO[5] = 1;      // 1: print message, 0: do nothing
    INFO[6] = 10;     // T: update interval of Hessian
    INFO[7] = 0;      // 0: without hessian, 1: with accurate hessian
    INFO[8] = 15;     // icfs parameter
    INFO[9] = 0;      // 0: linesearch
    INFO[10] = 0;     // 0: disable preconditioned CG
    INFO[11] = 1;     // CG beta method
    INFO[12] = 1;     // 0: only update diag, 1: scale q by diag
    INFO[13] = 0;     // lbfgs update variant
}

void HLBFGS_UPDATE_Hessian(void * /*instance*/, int N, int M, double *q, double *s, double *y,
                           int cur_pos, double *diag, int INFO[])
{
    if (M <= 0 || INFO[2] == 0)
        return;

    const int start = cur_pos * N;
    double *y_start = &y[start];
    double *s_start = &s[start];
    const double ys = HLBFGS_DDOT(N, y_start, s_start);

    if (INFO[3] == 0)
    {
        const double yy = HLBFGS_DDOT(N, y_start, y_start);
        const double factor = ys / yy;
        if (INFO[12] == 1)
            HLBFGS_DSCAL(N, factor, q);
        else
            diag[0] = factor;
    }
    else if (INFO[3] == 1)
    {
        // m1qn3 diagonal scaling update
        double dyy = 0.0;
        double dinvss = 0.0;
        int i = 0;
#ifdef HLBFGS_OPENMP
#pragma omp parallel for private(i) reduction(+:dinvss) reduction(+:dyy)
#endif
        for (i = 0; i < N; i++)
        {
            dinvss += s_start[i] * s_start[i] / diag[i];
            dyy += diag[i] * y_start[i] * y_start[i];
        }
#ifdef HLBFGS_OPENMP
#pragma omp parallel for private(i)
#endif
        for (i = 0; i < N; i++)
        {
            diag[i] = 1.0 / (dyy / (ys * diag[i]) + y_start[i] * y_start[i] / ys
                - dyy * s_start[i] * s_start[i] / (ys * dinvss * diag[i] * diag[i]));
        }
        if (INFO[12] == 1)
        {
#ifdef HLBFGS_OPENMP
#pragma omp parallel for private(i)
#endif
            for (i = 0; i < N; i++)
                q[i] *= diag[i];
        }
    }
}

void HLBFGS_UPDATE_First_Step(int N, int M, double *q, double *s, double *y,
                              double *rho, double *alpha, int bound, int cur_pos, int iter)
{
    if (M <= 0)
        return;

    for (int i = bound; i >= 0; i--)
    {
        const int start = iter <= M ? cur_pos - bound + i : (cur_pos - (bound - i) + M) % M;
        alpha[i] = rho[start] * HLBFGS_DDOT(N, q, &s[start * N]);
        HLBFGS_DAXPY(N, -alpha[i], &y[start * N], q);
    }
}

void HLBFGS_UPDATE_Second_Step(int N, int M, double *q, double *s, double *y,
                               double *rho, double *alpha, int bound, int cur_pos, int iter)
{
    if (M <= 0)
        return;

    for (int i = 0; i <= bound; i++)
    {
        const int start = iter <= M ? i : (cur_pos + 1 + i) % M;
        const double tmp = alpha[i] - rho[start] * HLBFGS_DDOT(N, &y[start * N], q);
        HLBFGS_DAXPY(N, tmp, &s[start * N], q);
    }
}
