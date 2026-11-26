#include <iostream>
#include <iomanip>
#include <vector>
#include <cstdlib>
#include <mpi.h>

const int K = 3;
const int N_MUL = 4200000;
const int N_NON = 16069;
const int MEASURES = 20;

int Q = 25;

using namespace std; 

// Контрольная сумма вектора-результата
static double total_sum(const vector<double>& sum, int n) {
	double s = 0.0;
	for (int i = 0; i < n; i++) {
		s += sum[i];
	}
	return s;
}

int main(int argc, char* argv[]) {
	int ProcRank, ProcNum;

	// Параметры для замера времени
	double t0 = 0.0;
	double t_Smul = 0.0, t_Snon = 0.0;
	double t_Sc = 0.0, t_ScV = 0.0;
	double t_mul = 0.0, t_non = 0.0;
	// Параметры для записи сумм
	double s_Smul = 0.0, s_Snon = 0.0, s_mul = 0.0, s_non = 0.0;


	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &ProcRank);
	MPI_Comm_size(MPI_COMM_WORLD, &ProcNum);

	if (argc > 1) Q = atoi(argv[1]);
	if (Q < 1) Q = 1;

	// Кратная размерность - поровну
	int count = N_MUL / ProcNum;

	// Некратная размерность - первые N_non mod ProcNum процессов получают
    // на один элемент больше; displs хранит смещения блоков в векторе
	vector<int> counts(ProcNum), displs(ProcNum);
	{
		int base = N_NON / ProcNum, rest = N_NON % ProcNum, pos = 0;
		for (int p = 0; p < ProcNum; p++) {
			counts[p] = base + (p < rest ? 1 : 0);
			displs[p] = pos;
			pos += counts[p];
		}
	}

	// Создание массивов
	vector<vector<double>> v(K); // Полные векторы кратной размерности
	vector<vector<double>> v2(K); // Полные векторы некратной размерности
	vector<vector<double>> loc(K); // Части векторов кратного размера
	vector<vector<double>> loc2(K); // Части векторов некратного размера

	vector<double> sum1; // Вектор-результат для кратного размера
	vector<double> sum2; // Вектор-результат для некратного размера

	if (ProcRank == 0) {
		for (int k = 0; k < K; k++) {
			v[k].resize(N_MUL);
			v2[k].resize(N_NON);
			for (int i = 0; i < N_MUL; i++) v[k][i] = 1.0 + (i % 7);
			for (int i = 0; i < N_NON; i++) v2[k][i] = 1.0 + (i % 7);
		}
		// Определение размера векторов только для 0 процесса (экономия оперативки)
		sum1.resize(N_MUL);
		sum2.resize(N_NON);
	}

	for (int k = 0; k < K; k++) {
		loc[k].resize(count); // Своя часть кратной размерности
		loc2[k].resize(counts[ProcRank]); // Своя часть некратной размерности
	}
	vector<double> loc_sum(count); // Часть вектора-результата
	vector<double> loc_sum2(counts[ProcRank]); // Часть вектора-результата (некратная)

	// Вывод параметров варианта
	if (ProcRank == 0)
	{
		cout << fixed;
		cout << "=== PARAMETERS ===\n";
		cout << "K (number of vectors): " << K << "\n";
		cout << "N_mul (multiple size): " << N_MUL << "\n";
		cout << "N_non (non-multiple size): " << N_NON << "\n";
		cout << "Q (sum repetitions): " << Q << "\n";
		cout << "Number of processes: " << ProcNum << "\n";
		cout << "Number of measures: " << MEASURES << "\n";
		cout << "\n";
	}

	for (int m = 0; m < MEASURES; m++) {
		// Последовательный алгоритм, кратная размерность
		if (ProcRank == 0) {
			t0 = MPI_Wtime();
			for (int q = 0; q < Q; q++) {
				for (int i = 0; i < N_MUL; i++) {
					double s = v[0][i];
					for (int k = 1; k < K; k++) s += v[k][i];
					sum1[i] = s;
				}
			}
			t_Smul += MPI_Wtime() - t0;
			s_Smul = total_sum(sum1, N_MUL);

			t0 = MPI_Wtime();
			for (int q = 0; q < Q; q++) {
				for (int i = 0; i < N_NON; i++) {
					double s = v[0][i];
					for (int k = 1; k < K; k++) s += v[k][i];
					sum2[i] = s;
				}
			}
			t_Snon += MPI_Wtime() - t0;
			s_Snon = total_sum(sum2, N_NON);
		}

		// Рассылка частей MPI_Scatter (t_Sc)
		MPI_Barrier(MPI_COMM_WORLD);
		t0 = MPI_Wtime();
		for (int k = 0; k < K; k++) {
			double* send_buffer = ProcRank == 0 ? v[k].data() : loc[k].data();
			double* recv_buffer = loc[k].data();

			MPI_Scatter(send_buffer, count, MPI_DOUBLE,
						recv_buffer, count, MPI_DOUBLE,
						0, MPI_COMM_WORLD);
		}
		t_Sc += MPI_Wtime() - t0;

		// Вычисление своей части и сборка MPI_Gather (t_mul)
		MPI_Barrier(MPI_COMM_WORLD);
		t0 = MPI_Wtime();
		for (int q = 0; q < Q; q++) {               // цикл по Q вложен в замер
			for (int i = 0; i < count; i++) {
				double s = loc[0][i];
				for (int k = 1; k < K; k++) s += loc[k][i];
				loc_sum[i] = s;
			}
			double* send_buffer = loc_sum.data();
			double* recv_buffer = ProcRank == 0 ? sum1.data() : loc_sum.data();
			MPI_Gather(send_buffer, count, MPI_DOUBLE,
					   recv_buffer, count, MPI_DOUBLE, 
					   0, MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);
		t_mul += MPI_Wtime() - t0;
		if (ProcRank == 0) s_mul = total_sum(sum1, N_MUL);

		// Рассылка частей MPI_Scatterv (t_ScV)
		MPI_Barrier(MPI_COMM_WORLD);
		t0 = MPI_Wtime();
		for (int k = 0; k < K; k++) {
			double* send_buffer = ProcRank == 0 ? v2[k].data() : loc2[k].data();
			double* recv_buffer = loc2[k].data();
			MPI_Scatterv(send_buffer, counts.data(), displs.data(), MPI_DOUBLE,
						 recv_buffer, counts[ProcRank], MPI_DOUBLE,
						 0, MPI_COMM_WORLD);
		}
		t_ScV += MPI_Wtime() - t0;

		// Вычисление своей части и сборка MPI_Gatherv (t_non)
		MPI_Barrier(MPI_COMM_WORLD);
		t0 = MPI_Wtime();
		for (int q = 0; q < Q; q++) {
			for (int i = 0; i < counts[ProcRank]; i++) {
				double s = loc2[0][i];
				for (int k = 1; k < K; k++) s += loc2[k][i];
				loc_sum2[i] = s;
			}
			double* send_buffer = loc_sum2.data();
			double* recv_buffer = ProcRank == 0 ? sum2.data() : loc_sum2.data();
			MPI_Gatherv(send_buffer, counts[ProcRank], MPI_DOUBLE,
				recv_buffer, counts.data(), displs.data(), MPI_DOUBLE,
				0, MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);
		t_non += MPI_Wtime() - t0;
		if (ProcRank == 0) s_non = total_sum(sum2, N_NON);
	}

	// Усреднение замеров времени
	t_Smul /= MEASURES; t_Snon /= MEASURES; t_Sc /= MEASURES;
	t_ScV /= MEASURES; t_mul /= MEASURES; t_non /= MEASURES;

	// Проверка и вывод
	if (ProcRank == 0) {
		double a_mul = t_Smul / t_mul;
		double a_mulSc = t_Smul / (t_mul + t_Sc);
		double a_non = t_Snon / t_non;
		double a_nonScV = t_Snon / (t_non + t_ScV);

		cout << fixed;
		cout << "=== SUMS VERIFICATION ===" << "\n";
		cout << "Sequential control sum (multiple): " << setprecision(1) << s_Smul << "\n";
		cout << "Parallel control sum (multiple): " << s_mul << " [" << ((s_mul == s_Smul) ? "OK" : "FAIL") << "]" << "\n";
		cout << "Sequential control sum (non-multiple): " << s_Snon << "\n";
		cout << "Parallel control sum (non-multiple): " << s_non << " [" << ((s_non == s_Snon) ? "OK" : "FAIL") << "]" << "\n";
		cout << "\n";

		cout << "=== AVERAGE TIME, seconds ===" << setprecision(6) << "\n";
		cout << "t_Smul, time sequential (multiple size): " << t_Smul << "\n";
		cout << "t_Snon, time sequential (non-multiple size): " << t_Snon << "\n";
		cout << "t_Sc, time scatter: " << t_Sc << "\n";
		cout << "t_ScV, time scatterv: " << t_ScV << "\n";
		cout << "t_mul, time parallel (multiple size): " << t_mul << "\n";
		cout << "t_non, time parallel (non-multiple size): " << t_non << "\n";
		cout << "\n";

		cout << "=== SPEEDUP ===" << setprecision(4) << "\n";
		cout << "a_mul (multiple, without scatter): " << a_mul << "\n";
		cout << "a_mulSc (multiple, with scatter): " << a_mulSc << "\n";
		cout << "a_non (non-multiple, without scatterv): " << a_non << "\n";
		cout << "a_nonScV (non-multiple, with scatterv): " << a_nonScV << "\n";
	}

	MPI_Finalize();
	return 0;
}
