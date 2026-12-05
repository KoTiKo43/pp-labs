#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include <curand.h>
#include <cublas_v2.h>

// автоматическая линковка CUBLAS/CURAND в VS
#ifdef _MSC_VER
#pragma comment(lib, "cublas.lib")
#pragma comment(lib, "curand.lib")
#endif

// Параметры варианта
#define N_DEF 1024 // Размерность матриц
#define MEASURES_DEF 20
#define CURAND_FILL curandGenerateUniform
#define CUBLAS_GEMM cublasSgemm
#define TTYPE float

// Хранение матриц по столбцам
#define IDX2C(i,j,n) ((j) * (n) + (i))

#ifdef _WIN32
#include <windows.h> // QueryPerformanceCounter (Windows)
#else
#include <sys/time.h> // gettimeofday (кластер)
#endif

// Время на хосте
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

// Обработка ошибок CUDA
static void CheckCudaSuccess(cudaError_t cuerr, const char* msg)
{
    if (cuerr != cudaSuccess)
    {
        fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(cuerr));
        exit(EXIT_FAILURE);
    }
}

// Обработка ошибок CURAND
static void CheckCurandSuccess(curandStatus_t status, const char* msg)
{
    if (status != CURAND_STATUS_SUCCESS)
    {
        fprintf(stderr, "%s (CURAND status %d)\n", msg, (int)status);
        exit(EXIT_FAILURE);
    }
}

// Обработка ошибок CUBLAS
static void CheckCublasSuccess(cublasStatus_t status, const char* msg)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        fprintf(stderr, "%s (CUBLAS status %d)\n", msg, (int)status);
        exit(EXIT_FAILURE);
    }
}

// Последовательный алгоритм (транспонированные матрицы)
static void SerialMatrixMul(const TTYPE* A, const TTYPE* B, TTYPE* C, int n) {
    int i, j, k;
    for (j = 0; j < n; j++) {
        for (i = 0; i < n; i++) {
            TTYPE sum = (TTYPE)0;
            for (k = 0; k < n; k++) {
                sum += A[IDX2C(k, i, n)] * B[IDX2C(j, k, n)];
            }
            C[IDX2C(i,j,n)] = sum;
        }
    }

}

// Заполнение матрицы псевдослучайными числами на хосте
static void HostFillRand(TTYPE* A, size_t n, unsigned long long* seed)
{
    size_t i;
    for (i = 0; i < n; i++)
    {
        *seed = *seed * 6364136223846793005ULL + 1442695040888963407ULL;
        A[i] = (TTYPE)((double)(*seed >> 11) * (1.0 / 9007199254740992.0));
    }
}

int main(int argc, char* argv[]) {
    int N = N_DEF;
    int MEASURES = MEASURES_DEF;
    int i, m;
    size_t n2, bytes;

    /* Матрицы */
    // На хосте
    TTYPE* hA;
    TTYPE* hB;
    // Последовательный алгоритм
    TTYPE* hS;
    // Результат CUBLAS
    TTYPE* hC;
    // На девайсе
    TTYPE* dA;
    TTYPE* dB;
    TTYPE* dC;

    curandGenerator_t prng;
    cublasHandle_t handle;
    cudaEvent_t start, stop;
    unsigned long long seed;
    const TTYPE alpha = (TTYPE)1.0;
    const TTYPE beta = (TTYPE)0.0;

    double tMh = 0.0, tMd = 0.0, ts = 0.0;
    double ttrdev = 0.0, tcu = 0.0, ttrhost = 0.0;
    double w0;
    float  gpu_ms;
    double acu, aMgen, aMhcu, aMdcu;
    double sumS, sumC, maxdiff, df, tol;
    int ok;

    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) MEASURES = atoi(argv[2]);
    if (MEASURES < 1) MEASURES = MEASURES_DEF;
    if (N < 1) N = N_DEF;

    n2 = (size_t)N * N;
    bytes = n2 * sizeof(TTYPE);

    // Параметры варианта
    printf("=== Variant ===\n");
    printf("type = float, N = %d, MEASURES = %d\n", N, MEASURES);
    printf("fill = random [0,1): host LCG / device CURAND\n");
    printf("layout = column-major (CUBLAS, IDX2C)\n");

    // Создание матриц на хосте
    hA = (TTYPE*)calloc(n2, sizeof(TTYPE));
    hB = (TTYPE*)calloc(n2, sizeof(TTYPE));
    hS = (TTYPE*)calloc(n2, sizeof(TTYPE));
    hC = (TTYPE*)calloc(n2, sizeof(TTYPE));

    seed = (unsigned long long)time(NULL);

    // Выделение памяти на устройстве
    CheckCudaSuccess(cudaMalloc((void**)&dA, bytes), "Cannot allocate device matrix A");
    CheckCudaSuccess(cudaMalloc((void**)&dB, bytes), "Cannot allocate device matrix B");
    CheckCudaSuccess(cudaMalloc((void**)&dC, bytes), "Cannot allocate device matrix C");

    // Генератор CURAND и обработчик CUBLAS
    CheckCurandSuccess(curandCreateGenerator(&prng, CURAND_RNG_PSEUDO_DEFAULT), "Cannot create CURAND generator");
    CheckCurandSuccess(curandSetPseudoRandomGeneratorSeed(prng, (unsigned long long)time(NULL)), "Cannot set CURAND seed");
    CheckCublasSuccess(cublasCreate(&handle), "Cannot create CUBLAS handle");

    // Обработчики событий
    CheckCudaSuccess(cudaEventCreate(&start), "Cannot create CUDA start event");
    CheckCudaSuccess(cudaEventCreate(&stop), "Cannot create CUDA stop event");

    // Прогрев: первая загрузка модулей CURAND/CUBLAS в замер не входит
    CheckCurandSuccess(CURAND_FILL(prng, dA, n2), "Cannot generate matrix A on device");
    CheckCudaSuccess(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice), "Cannot copy matrix A to device");
    CheckCudaSuccess(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice), "Cannot copy matrix B to device");
    CheckCublasSuccess(CUBLAS_GEMM(handle, CUBLAS_OP_T, CUBLAS_OP_T, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N), "Cannot multiply matrices on device");
    CheckCudaSuccess(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost), "Cannot copy result matrix C to host");

    for (m = 0; m < MEASURES; m++) {
        w0 = wall_time();
        HostFillRand(hA, n2, &seed);
        HostFillRand(hB, n2, &seed);
        tMh += wall_time() - w0;

        // Генерация матриц на девайсе
        CheckCudaSuccess(cudaEventRecord(start, 0), "Cannot record CUDA start event");
        CheckCurandSuccess(CURAND_FILL(prng, dA, n2), "Cannot generate matrix A on device");
        CheckCurandSuccess(CURAND_FILL(prng, dB, n2), "Cannot generate matrix B on device");
        CheckCudaSuccess(cudaEventRecord(stop, 0), "Cannot record CUDA stop event");
        CheckCudaSuccess(cudaEventSynchronize(stop), "Cannot synchronize CUDA stop event");
        CheckCudaSuccess(cudaEventElapsedTime(&gpu_ms, start, stop), "Cannot get CUDA event elapsed time");
        tMd += (double)gpu_ms / 1000.0;

        // Передача матриц на видеокарту
        w0 = wall_time();
        CheckCudaSuccess(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice), "Cannot copy matrix A to device");
        CheckCudaSuccess(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice), "Cannot copy matrix B to device");
        ttrdev += wall_time() - w0;

        // Последовательный алгоритм ts
        w0 = wall_time();
        SerialMatrixMul(hA, hB, hS, N);
        ts += wall_time() - w0;

        // Умножение на видеокарте (CUBLAS) tcu
        CheckCudaSuccess(cudaEventRecord(start, 0), "Cannot record CUDA start event");
        CheckCublasSuccess(CUBLAS_GEMM(handle, CUBLAS_OP_T, CUBLAS_OP_T, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N), "Cannot multiply matrices on device");
        CheckCudaSuccess(cudaEventRecord(stop, 0), "Cannot record CUDA stop event");
        CheckCudaSuccess(cudaEventSynchronize(stop), "Cannot synchronize CUDA stop event");
        CheckCudaSuccess(cudaEventElapsedTime(&gpu_ms, start, stop), "Cannot get CUDA event elapsed time");
        tcu += (double)gpu_ms / 1000.0;

        // Возврат результата на хост ttrhost
        w0 = wall_time();
        CheckCudaSuccess(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost), "Cannot copy result matrix C to host");
        ttrhost += wall_time() - w0;

        // Проверка корректности
        if (m == 0) {
            sumS = 0.0;
            sumC = 0.0;
            maxdiff = 0.0;
            for (i = 0; i < (int)n2; i++)
            {
                sumS += (double)hS[i];
                sumC += (double)hC[i];
                df = fabs((double)hS[i] - (double)hC[i]);
                if (df > maxdiff) maxdiff = df;
            }
            tol = 1.0e-4 * (double)N;
            ok = (maxdiff <= tol);
            printf("=== Verification ===\n");
            printf("serial checksum   = %.3f\n", sumS);
            printf("CUBLAS checksum   = %.3f [%s]\n", sumC, ok ? "OK" : "FAIL");
            printf("max |serial - CUBLAS| = %.3e (tolerance %.1e)\n", maxdiff, tol);
        }
    }

    // Средние значения и ускорения
    tMh /= MEASURES;
    tMd /= MEASURES;
    ts /= MEASURES;
    ttrdev /= MEASURES;
    tcu /= MEASURES;
    ttrhost /= MEASURES;

    acu = ts / tcu;
    aMgen = tMh / tMd;
    aMhcu = ts / (tMh + ttrdev + tcu + ttrhost);
    aMdcu = ts / (tMd + tcu + ttrhost);

    // Вывод
    printf("=== Average times over %d runs ===\n", MEASURES);
    printf("tMh     = %.9f s (matrix generation, host)\n", tMh);
    printf("tMd     = %.9f s (matrix generation, device)\n", tMd);
    printf("ts      = %.9f s (serial algorithm)\n", ts);
    printf("ttrdev  = %.9f s (transfer A, B: host -> device)\n", ttrdev);
    printf("tcu     = %.9f s (CUBLAS multiplication)\n", tcu);
    printf("ttrhost = %.9f s (transfer C: device -> host)\n", ttrhost);
    printf("=== Speedup ===\n");
    printf("acu   = ts / tcu                            = %.6f\n", acu);
    printf("aMgen = tMh / tMd                           = %.6f\n", aMgen);
    printf("aMhcu = ts / (tMh + ttrdev + tcu + ttrhost) = %.6f\n", aMhcu);
    printf("aMdcu = ts / (tMd + tcu + ttrhost)          = %.6f\n", aMdcu);

    // Освобождение памяти
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cublasDestroy(handle);
    curandDestroyGenerator(prng);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);

    free(hA);
    free(hB);
    free(hS);
    free(hC);

    return 0;
}