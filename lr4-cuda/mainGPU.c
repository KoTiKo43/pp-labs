#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#include <windows.h>          /* QueryPerformanceCounter (Windows) */
#else
#include <sys/time.h>         /* gettimeofday (кластер) */
#endif

#define K_VECTORS 3      /* число слагаемых векторов */
#define N_LEN 4200000    /* длина каждого вектора */
#define MEASURES_DEF 25  /* число повторений измерений */

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256        /* нитей в блоке */
#endif

/* время на хосте */
static double wall_time(void)
{
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1.0e-6;
#endif
}

static void CheckCudaSuccess(cudaError_t cuerr, const char* msg)
{
    if (cuerr != cudaSuccess)
    {
        fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(cuerr));
        exit(EXIT_FAILURE);
    }
}

int main(int argc, char* argv[])
{
    int N = N_LEN;
    int MEASURES = MEASURES_DEF;
    int T = 0;
    int GRID_SIZE;
    int launched;
    int i, m;
    size_t bytes;

    double* a;
    double* b;
    double* d;
    double* s;
    double* c;
    double expected = 0.0;

    double* adev = NULL;
    double* bdev = NULL;
    double* ddev = NULL;
    double* cdev = NULL;
    cudaEvent_t start, stop;

    double t_s = 0.0;
    double t_h2d = 0.0;
    double t_d2h = 0.0;
    double t_tr = 0.0;
    double t_cu = 0.0;
    double w0, th, td;
    float  gpu_ms;
    double a_cu, a_cutr;
    double sum_s, sum_c, maxdiff, df;
    int ok_s, ok_c;

    if (argc > 1) T = atoi(argv[1]);
    if (argc > 2) MEASURES = atoi(argv[2]);
    if (MEASURES < 1) MEASURES = 1;
    if (T < 1) T = ((N + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    GRID_SIZE = (T + BLOCK_SIZE - 1) / BLOCK_SIZE;
    launched = GRID_SIZE * BLOCK_SIZE;
    bytes = (size_t)N * sizeof(double);

    /* параметры варианта */
    printf("=== Variant ===\n");
    printf("type = double, K = %d, N = %d, MEASURES = %d\n", K_VECTORS, N, MEASURES);
    printf("threads: requested = %d, BLOCK_SIZE = %d, GRID_SIZE = %d, launched = %d\n",
        T, BLOCK_SIZE, GRID_SIZE, launched);

    /* создание массивов на хосте */
    a = (double*)calloc(N, sizeof(double));
    b = (double*)calloc(N, sizeof(double));
    d = (double*)calloc(N, sizeof(double));
    s = (double*)calloc(N, sizeof(double));
    c = (double*)calloc(N, sizeof(double));

    for (i = 0; i < N; i++)
        a[i] = b[i] = d[i] = 1.0 + (double)(i % 7);

    /* контрольная сумма для проверки */
    for (i = 0; i < N; i++)
        expected += a[i] + b[i] + d[i];

    /* выделение памяти на устройстве */
    CheckCudaSuccess(cudaMalloc((void**)&adev, bytes),
        "Cannot allocate device array for a");
    CheckCudaSuccess(cudaMalloc((void**)&bdev, bytes),
        "Cannot allocate device array for b");
    CheckCudaSuccess(cudaMalloc((void**)&ddev, bytes),
        "Cannot allocate device array for d");
    CheckCudaSuccess(cudaMalloc((void**)&cdev, bytes),
        "Cannot allocate device array for c");

    /* обработчики событий */
    CheckCudaSuccess(cudaEventCreate(&start), "Cannot create CUDA start event");
    CheckCudaSuccess(cudaEventCreate(&stop), "Cannot create CUDA end event");

    /* цикл измерений */
    for (m = 0; m < MEASURES; m++)
    {
        /* последовательный алгоритм t_s */
        w0 = wall_time();
        for (i = 0; i < N; i++)
            s[i] = a[i] + b[i] + d[i];
        t_s += wall_time() - w0;

        /* копирование с хоста на устройство t_h2d */
        w0 = wall_time();

        CheckCudaSuccess(cudaMemcpy(adev, a, bytes, cudaMemcpyHostToDevice),
            "Cannot copy a array from host to device");
        CheckCudaSuccess(cudaMemcpy(bdev, b, bytes, cudaMemcpyHostToDevice),
            "Cannot copy b array from host to device");
        CheckCudaSuccess(cudaMemcpy(ddev, d, bytes, cudaMemcpyHostToDevice),
            "Cannot copy d array from host to device");

        th = wall_time() - w0;
        t_h2d += th;

        /* запуск ядра t_cu */
        CheckCudaSuccess(cudaEventRecord(start, 0),
            "Cannot record CUDA start event");

        sumKernel << < GRID_SIZE, BLOCK_SIZE >> > (cdev, adev, bdev, ddev, N);
        CheckCudaSuccess(cudaGetLastError(), "Cannot launch CUDA kernel");

        CheckCudaSuccess(cudaDeviceSynchronize(),
            "Cannot synchronize CUDA device");

        CheckCudaSuccess(cudaEventRecord(stop, 0),
            "Cannot record CUDA stop event");

        CheckCudaSuccess(cudaEventSynchronize(stop),
            "Cannot synchronize CUDA stop event");

        CheckCudaSuccess(cudaEventElapsedTime(&gpu_ms, start, stop),
            "Cannot get CUDA event elapsed time");
        t_cu += (double)gpu_ms / 1000.0;

        /* копирование результата на хост t_d2h, t_tr */
        w0 = wall_time();

        CheckCudaSuccess(cudaMemcpy(c, cdev, bytes, cudaMemcpyDeviceToHost),
            "Cannot copy c array from device to host");

        td = wall_time() - w0;
        t_d2h += td;
        t_tr += th + td;

        /* проверка корректности (по первой итерации) */
        if (m == 0)
        {
            sum_s = 0.0;
            sum_c = 0.0;
            maxdiff = 0.0;
            for (i = 0; i < N; i++)
            {
                sum_s += s[i];
                sum_c += c[i];
                df = s[i] - c[i];
                if (df < 0.0) df = -df;
                if (df > maxdiff) maxdiff = df;
            }
            ok_s = (sum_s - expected > -0.5 && sum_s - expected < 0.5);
            ok_c = (sum_c - expected > -0.5 && sum_c - expected < 0.5);
            printf("=== Verification ===\n");
            printf("expected checksum = %.0f\n", expected);
            printf("serial checksum   = %.0f [%s]\n", sum_s, ok_s ? "OK" : "FAIL");
            printf("CUDA checksum     = %.0f [%s]\n", sum_c, ok_c ? "OK" : "FAIL");
            printf("max |serial - CUDA| = %.6f\n", maxdiff);
        }
    }

    /* средние значения и ускорения */
    t_s /= MEASURES;
    t_h2d /= MEASURES;
    t_d2h /= MEASURES;
    t_tr /= MEASURES;
    t_cu /= MEASURES;

    a_cu = t_s / t_cu;
    a_cutr = t_s / (t_cu + t_tr);

    /* вывод */
    printf("=== Average times over %d runs ===\n", MEASURES);
    printf("t_s  = %.9f s (serial algorithm)\n", t_s);
    printf("t_cu = %.9f s (kernel)\n", t_cu);
    printf("t_tr = %.9f s (transfer: h2d %.9f s + d2h %.9f s)\n",
        t_tr, t_h2d, t_d2h);
    printf("=== Speedup ===\n");
    printf("a_cu   = t_s / t_cu          = %.6f\n", a_cu);
    printf("a_cutr = t_s / (t_cu + t_tr) = %.6f\n", a_cutr);

    /* освобождение памяти */
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(adev);
    cudaFree(bdev);
    cudaFree(ddev);
    cudaFree(cdev);

    free(a);
    free(b);
    free(d);
    free(s);
    free(c);

    return 0;
}
