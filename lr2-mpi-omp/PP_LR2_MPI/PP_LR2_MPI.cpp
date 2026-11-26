#include <iostream>
#include <iomanip>
#include <vector>
#include "mpi.h"

const int K = 3;
const int N = 4200000;
const int Q = 1;
const int MEASURES = 20;

const int TOTAL = K * N;

// Последовательный алгоритм (выполняет процесс 0)
static double sum_seq(const std::vector<double>& a)
{
	double sum = 0.0;
	for (int i = 0; i < TOTAL; i++) {
		sum += a[i];
	}
	return sum;
}

int main(int argc, char* argv[])
{
	double TotalSum;
	int ProcRank, ProcNum;
	MPI_Status Status;

	double st_time, end_time;

	MPI_Init(&argc, &argv);
	MPI_Comm_size(MPI_COMM_WORLD, &ProcNum);
	MPI_Comm_rank(MPI_COMM_WORLD, &ProcRank);

	// Вывод параметров варианта
	if (ProcRank == 0)
	{
		std::cout << std::fixed;
		std::cout << "=== PARAMETERS ===\n";
		std::cout << "K (number of vectors): " << K << "\n";
		std::cout << "N (vector size): " << N << "\n";
		std::cout << "Q (sum repetitions): " << Q << "\n";
		std::cout << "Number of processes: " << ProcNum << "\n";
		std::cout << "Number of measures: " << MEASURES << "\n";
		std::cout << "Total elements K*N: " << TOTAL << "\n";
		std::cout << "\n";
	}

	// Создание массивов
	std::vector<double> x(TOTAL);
	if (ProcRank == 0) {
		for (int i = 0; i < TOTAL; i++) {
			x[i] = 1.0 + (i % 7);
		}
	}

	int k = TOTAL / ProcNum; // Размер куска
	int i1 = k * ProcRank; // Начала "своего" куска
	int i2 = k * (ProcRank + 1); // Конец "своего" куска
	if (ProcRank == ProcNum - 1) i2 = TOTAL;

	// Результаты алгоритмов
	double s_seq = 0.0, TotalPP = 0.0, TotalR = 0.0;

	// Переменные для замера времени
	double ts = 0.0, tB = 0.0, tpp = 0.0, tR = 0.0;

	// Цикл замеров
	for (int m = 0; m < MEASURES; m++) {
		// Все алгоритмы запускаются Q раз
		
		// Последовательный алгоритм
		if (ProcRank == 0) {
			double t0 = MPI_Wtime();
			for (int q = 0; q < Q; q++) {
				s_seq = sum_seq(x);
			}
			ts += MPI_Wtime() - t0;
		}

		// Широковещательная рассылка и её замер
		MPI_Barrier(MPI_COMM_WORLD);
		double t0 = MPI_Wtime();
		MPI_Bcast(x.data(), TOTAL, MPI_DOUBLE, 0, MPI_COMM_WORLD);
		tB += MPI_Wtime() - t0;

		// Параллельный алгоритм с операциями "точка-точка"
		MPI_Barrier(MPI_COMM_WORLD);
		t0 = MPI_Wtime();
		for (int q = 0; q < Q; q++) {
			double ProcSum = 0.0;
			// Считаем "свой" кусок от i1 до i2
			for (int i = i1; i < i2; i++) {
				ProcSum += x[i];
			}
			if (ProcRank == 0) {
				TotalPP = ProcSum; // Для процесса 0 инициализируем собственным значением суммы
				for (int p = 1; p < ProcNum; p++) {
					double tmp; // Переменная для записи сумм других процессов
					MPI_Recv(&tmp, TOTAL, MPI_DOUBLE, p, 0, MPI_COMM_WORLD, &Status);
					TotalPP += tmp; // Добавление сумм других процессов к общей
				}
			}
			else {
				MPI_Send(&ProcSum, 1, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
			}
		}
		MPI_Barrier(MPI_COMM_WORLD);
		tpp += MPI_Wtime() - t0;

		// Параллельный алгоритм с коллективной операцией
		// MPI_Reduce собирает куски со всех процессов в TotalR
		MPI_Barrier(MPI_COMM_WORLD);
		t0 = MPI_Wtime();
		for (int q = 0; q < Q; q++) {
			double ProcSum = 0.0;
			for (int i = i1; i < i2; i++) {
				ProcSum += x[i];
			}
			MPI_Reduce(&ProcSum, &TotalR, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);
		tR += MPI_Wtime() - t0;
	}

	// Средние значения замеров
	ts /= MEASURES; tB /= MEASURES; tpp /= MEASURES; tR /= MEASURES;

	if (ProcRank == 0)
	{
		std::cout << std::setprecision(2);      /* как "%.2f" в printf     */
		std::cout << "=== SUMS VERIFICATION ===\n";
		std::cout << "Sequential sum: " << s_seq << "\n";
		std::cout << "Point-to-point sum: " << TotalPP << "  [" << ((TotalPP == s_seq) ? "OK" : "FAIL") << "]\n";
		std::cout << "Reduce sum: " << TotalR << "  [" << ((TotalR == s_seq) ? "OK" : "FAIL") << "]\n";
		std::cout << "\n";

		// Ускорения
		double aRB = ts / (tR + tB); double aR = ts / tR;
		double appB = ts / (tpp + tB); double app = ts / tpp;

		std::cout << std::setprecision(6);
		std::cout << "=== AVERAGE TIME, seconds ===\n";
		std::cout << "ts, time sequential: " << ts << '\n';
		std::cout << "tB, time broadcast: " << tB << '\n';
		std::cout << "tpp, time point-to-point: " << tpp << '\n';
		std::cout << "tR, time reduce: " << tR << '\n';
		std::cout << '\n';

		std::cout << std::setprecision(3);
		std::cout << "=== Speedup ===" << '\n';
		std::cout << "aRB, (reduce, with broadcast): " << aRB << '\n';
		std::cout << "aR, (reduce, without broadcast): " << aR << '\n';
		std::cout << "appB (point-to-point, with broadcast): " << appB << '\n';
		std::cout << "app (point-to-point, without broadcast): " << app << '\n';
		std::cout << '\n';
	}

	MPI_Finalize();
	return 0;
}
