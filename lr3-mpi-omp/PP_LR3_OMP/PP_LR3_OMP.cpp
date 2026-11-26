#include <omp.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <iomanip>

const int K = 3;
const int N = 4200000;
const int Q = 25;
const int CHUNK = 100;
const int MEASURES = 20;

using namespace std;

// Последовательный алгоритм (t_smul)
static void seq_sum(const vector<vector<double>>& input_v, vector<double>& sum) {
	for (int q = 0; q < Q; q++) {
		for (int i = 0; i < N; i++) {
			double s = input_v[0][i];
			for (int k = 1; k < K; k++) {
				s += input_v[k][i];
			}
			sum[i] = s;
		}
	}
}

// Параллельный алгоритм с распределением static (t_st)
static void static_sum(const vector<vector<double>>& input_v, vector<double>& sum) {
	#pragma omp parallel
	for (int q = 0; q < Q; q++) {
		#pragma omp for schedule(static, CHUNK)
		for (int i = 0; i < N; i++) {
			double s = input_v[0][i];
			for (int k = 1; k < K; k++) {
				s += input_v[k][i];
			}
			sum[i] = s;
		}
	}
}

// Параллельный алгоритм с распределением dynamic (t_d)
static void dynamic_sum(const vector<vector<double>>& input_v, vector<double>& sum) {
	#pragma omp parallel
	for (int q = 0; q < Q; q++) {
		#pragma omp for schedule(dynamic, CHUNK)
		for (int i = 0; i < N; i++) {
			double s = input_v[0][i];
			for (int k = 1; k < K; k++) {
				s += input_v[k][i];
			}
			sum[i] = s;
		}
	}
}

// Параллельный алгоритм с распределением guided (t_g)
static void guided_sum(const vector<vector<double>>& input_v, vector<double>& sum) {
	#pragma omp parallel
	for (int q = 0; q < Q; q++) {
		#pragma omp for schedule(guided, CHUNK)
		for (int i = 0; i < N; i++) {
			double s = input_v[0][i];
			for (int k = 1; k < K; k++) {
				s += input_v[k][i];
			}
			sum[i] = s;
		}
	}
}

// Контрольная сумма элементов вектора-результата
static double total_sum(const vector<double>& sum) {
	double s = 0.0;
	for (int i = 0; i < N; i++) {
		s += sum[i];
	}
	return s;
}

// Замер времени инициализации параллельной области
static double parallel_init_time() {
	double t0 = omp_get_wtime();
	#pragma omp parallel
	{
		// Пустой замер времени инициализации
	}
	return omp_get_wtime() - t0;
}

int main(int argc, char* argv[]) {
	// Можно передать количество потоков через аргумент командной строки
	int threads = (argc > 1) ? atoi(argv[1]) : 4;
	if (threads < 1) threads = 4;
	omp_set_num_threads(threads);

	// Вывод параметров варианта
	cout << fixed;    // вывод чисел с фикс. точкой
	cout << "=== PARAMETERS ===\n";
	cout << "K (number of vectors): " << K << "\n";
	cout << "N (vector size): " << N << "\n";
	cout << "Q (sum repetitions): " << Q << "\n";
	cout << "Number of threads: " << threads << "\n";
	cout << "Number of measures: " << MEASURES << "\n";
	cout << "\n";

	// Создание и заполнение набора из K векторов
	vector<vector<double>> v(K, vector<double>(N));
	for (int k = 0; k < K; k++) {
		for (int i = 0; i < N; i++) {
			v[k][i] = 1.0 + (i % 7);
		}
	}
	vector<double> sum(N); // Вектор-результат

	// Контрольные суммы для всех реализаций
	double s_smul = 0.0, s_st = 0.0, s_d = 0.0, s_g = 0.0;

	// Переменные для замера времени
	double t_smul = 0.0, t_p = 0.0, t_st = 0.0, t_d = 0.0, t_g = 0.0;

	for (int m = 0; m < MEASURES; m++) {
		double t0 = omp_get_wtime();
		seq_sum(v, sum);
		t_smul += omp_get_wtime() - t0;
		s_smul = total_sum(sum);

		t_p += parallel_init_time();

		t0 = omp_get_wtime();
		static_sum(v, sum);
		t_st += omp_get_wtime() - t0;
		s_st = total_sum(sum);

		t0 = omp_get_wtime();
		dynamic_sum(v, sum);
		t_d += omp_get_wtime() - t0;
		s_d = total_sum(sum);

		t0 = omp_get_wtime();
		guided_sum(v, sum);
		t_g += omp_get_wtime() - t0;
		s_g = total_sum(sum);
	}

	// Средние значения времени
	t_smul /= MEASURES; t_st /= MEASURES; t_d /= MEASURES; t_g /= MEASURES;
	t_p /= MEASURES;

	// Средние значения и сравнение с последовательной версией
	cout << setprecision(2);
	cout << "=== SUMS VERIFICATION ===\n";
	cout << "Sequential sum:" << s_smul << '\n';
	cout << "Static sum: " << s_st << "  [" << ((s_smul == s_st) ? "OK" : "FAIL") << "]\n";
	cout << "Dynamic sum: " << s_d << "  [" << ((s_smul == s_d) ? "OK" : "FAIL") << "]\n";
	cout << "Guided sum: " << s_g << "  [" << ((s_smul == s_g) ? "OK" : "FAIL") << "]\n";
	cout << '\n';

	// Ускорения
	double a_stp = t_smul / (t_st + t_p); double a_st = t_smul / t_st;
	double a_dp = t_smul / (t_d + t_p); double a_d = t_smul / t_d;
	double a_gp = t_smul / (t_g + t_p); double a_g = t_smul / t_g;

	// Вывод полученных значений
	cout << setprecision(10);
	cout << "=== AVERAGE TIME, seconds ===\n";
	cout << "ts, time sequential: " << t_smul << '\n';
	cout << "tp, time parallel init: " << t_p << '\n';
	cout << "tc, time static: " << t_st << '\n';
	cout << "ta, time dynamic: " << t_d << '\n';
	cout << "tr, time guided: " << t_g << '\n';
	cout << '\n';

	cout << "=== SPEEDUP ===\n";
	cout << "a_st (static, without init): " << a_st << '\n';
	cout << "a_stp (static, with init): " << a_stp << '\n';
	cout << "a_d (dynamic, without init): " << a_d << '\n';
	cout << "a_dp (dynamic, with init): " << a_dp << '\n';
	cout << "a_g (guided, without init): " << a_g << '\n';
	cout << "a_gp (guided, with init): " << a_gp << '\n';

	return 0;
}
