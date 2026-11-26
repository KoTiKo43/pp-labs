#include <cuda_runtime.h>

__global__ void sumKernel(double* c, const double* a, const double* b,
                          const double* d, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (; i < n; i += stride)
        c[i] = a[i] + b[i] + d[i];
}

#include "mainGPU.c"
