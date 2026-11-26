#include <omp.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <iomanip>

const int K = 3;
const int N = 4200000;
const int Q = 1;
const int MEASURES = 20;

const int TOTAL = K * N;

// Последовательный алгоритм (время - ts)
static double sum_seq(const std::vector<double>& a)
{
	double sum = 0.0;
	for (int i = 0; i < TOTAL; i++) {
		sum += a[i];
	}
	return sum;
}

// Параллельный алгоритм с директивой critical (время - tc)
static double sum_critical(const std::vector<double>& a)
{
	double sum = 0.0;

	#pragma omp parallel for
	for (int i = 0; i < TOTAL; i++) {
		#pragma omp critical
		sum += a[i];
	}
	return sum;
}

// Параллельный алгоритм с директивой atomic (время - ta)
static double sum_atomic(const std::vector<double>& a)
{
	double sum = 0.0;

	#pragma omp parallel for
	for (int i = 0; i < TOTAL; i++) {
		#pragma omp atomic
		sum += a[i];
	}
	return sum;
}

// Параллельный алгоритм с опцией Reduction (время - tr)
static double sum_reduction(const std::vector<double>& a)
{
	double sum = 0.0;

	#pragma omp parallel for reduction(+:sum)
	for (int i = 0; i < TOTAL; i++) {
		sum += a[i];
	}
	return sum;
}

// Замер времени инициализации параллельной области (tp)
static double parallel_init_time(void)
{
	double t0 = omp_get_wtime();

	#pragma omp parallel
	{
		// Пустая инициализация
	}

	return omp_get_wtime() - t0;
}

int main(int argc, char* argv[]) {
	
	// Можно передать количество потоков через аргумент командной строки
	int threads = (argc > 1) ? std::atoi(argv[1]) : 4;
	if (threads < 1) threads = 4;
	omp_set_num_threads(threads);

	// Вывод параметров варианта
	std::cout << std::fixed;    // вывод чисел с фикс. точкой
	std::cout << "=== PARAMETERS ===\n";
	std::cout << "K (number of vectors): " << K << "\n";
	std::cout << "N (vector size): " << N << "\n";
	std::cout << "Q (sum repetitions): " << Q << "\n";
	std::cout << "Number of threads: " << threads << "\n";
	std::cout << "Number of measures: " << MEASURES << "\n";
	std::cout << "Total elements K*N: " << TOTAL << "\n";
	std::cout << "\n";

	// Создание и заполнение массива (вектора)
	std::vector<double> a(TOTAL);
	for (int i = 0; i < TOTAL; i++) {
		a[i] = 1.0 + (i % 7);
	}

	// Для проверки правильности - суммы всех алгоритмов
	double s_seq = 0.0, s_crit = 0.0, s_atom = 0.0, s_reduc = 0.0;

	// Переменные для замера времени
	double ts = 0.0, tc = 0.0, ta = 0.0, tr = 0.0, tp = 0.0;

	// Цикл замеров
	for (int m = 0; m < MEASURES; m++) {
		// Все алгоритмы запускаются Q раз
		double t0 = omp_get_wtime();
		for (int q = 0; q < Q; q++) {
			s_seq = sum_seq(a);
		}
		ts += omp_get_wtime() - t0;

		tp += parallel_init_time();

		t0 = omp_get_wtime();
		for (int q = 0; q < Q; q++) {
			s_crit = sum_critical(a);
		}
		tc += omp_get_wtime() - t0;

		t0 = omp_get_wtime();
		for (int q = 0; q < Q; q++) {
			s_atom = sum_atomic(a);
		}
		ta += omp_get_wtime() - t0;

		t0 = omp_get_wtime();
		for (int q = 0; q < Q; q++) {
			s_reduc = sum_reduction(a);
		}
		tr += omp_get_wtime() - t0;
	}

	// Средние значения времени
	ts /= MEASURES; tp /= MEASURES; tc /= MEASURES;
	ta /= MEASURES; tr /= MEASURES;

	// Средние значения и сравнение с последовательной версией
	std::cout << std::setprecision(2);
	std::cout << "=== SUMS VERIFICATION ===\n";
	std::cout << "Sequential sum:" << s_seq << '\n';
	std::cout << "Critical sum: " << s_crit << "  [" << ((s_seq == s_crit) ? "OK" : "FAIL") << "]\n";
	std::cout << "Atomic sum: " << s_atom << "  [" << ((s_seq == s_atom) ? "OK" : "FAIL") << "]\n";
	std::cout << "Reduction sum: " << s_reduc << "  [" << ((s_seq == s_reduc) ? "OK" : "FAIL") << "]\n";
	std::cout << '\n';

	// Ускорения
	double acp = ts / (tc + tp); double ac = ts / tc;
	double aap = ts / (ta + tp); double aa = ts / ta;
	double arp = ts / (tr + tp); double ar = ts / tr;

	// Вывод полученных значений
	std::cout << std::setprecision(10);
	std::cout << "=== AVERAGE TIME, seconds ===\n";
	std::cout << "ts, time sequential: " << ts << '\n';
	std::cout << "tp, time parallel init: " << tp << '\n';
	std::cout << "tc, time critical: " << tc << '\n';
	std::cout << "ta, time atomic: " << ta << '\n';
	std::cout << "tr, time reduction: " << tr << '\n';
	std::cout << '\n';

	std::cout << "=== SPEEDUP ===\n";
	std::cout << "ac (critical, without init): " << ac << '\n';
	std::cout << "acp (critical, with init): " << acp << '\n';
	std::cout << "aa (atomic, without init): " << aa << '\n';
	std::cout << "aap (atomic, with init): " << aap << '\n';
	std::cout << "ar (reduction, without init): " << ar << '\n';
	std::cout << "arp (reduction, with init): " << arp << '\n';

	return 0;
}
