///////////////////////////////////////////////////////////////////////////////
//
// HLBFGS (trimmed to two-loop L-BFGS recurrence and diagonal scaling)
// http://www.loria.fr/~liuyang/software/HLBFGS/
// Version 1.2 (2010), Copyright (C) 2009--2010 Yang Liu
//
///////////////////////////////////////////////////////////////////////////////

#ifndef HLBFGS_H
#define HLBFGS_H

// Dimension of arrays: 20, 20
void INIT_HLBFGS(double PARAMETERS[], int INFO[]);

void HLBFGS_UPDATE_First_Step(int N, int M, double *q, double *s, double *y,
                              double *rho, double *alpha, int bound, int cur_pos, int iter);

void HLBFGS_UPDATE_Hessian(void *instance, int N, int M, double *q, double *s, double *y,
                           int cur_pos, double *diag, int INFO[]);

void HLBFGS_UPDATE_Second_Step(int N, int M, double *q, double *s, double *y,
                               double *rho, double *alpha, int bound, int cur_pos, int iter);

#endif
