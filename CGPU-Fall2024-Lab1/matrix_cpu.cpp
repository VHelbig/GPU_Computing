// Matrix addition, CPU version

#include <iostream>
#include <chrono>
using namespace std::chrono;

void add_matrix(float *a, float *b, float *c, int N)
{
	int index;

	for (int i = 0; i < N; i++)
		for (int j = 0; j < N; j++)
		{
			index = i + j * N;
			c[index] = a[index] + b[index];
		}
}

int main()
{
	const int N = 1024;

	float *a=new float[N * N];
	float *b=new float[N * N];
	float *c=new float[N * N];

	for (int i = 0; i < N; i++)
		for (int j = 0; j < N; j++)
		{
			a[i + j * N] = 10 + i;
			b[i + j * N] = float(j) / N;
		}

	auto start = high_resolution_clock::now();

	add_matrix(a, b, c, N);

	auto stop = high_resolution_clock::now();

	auto time_passed = stop-start;
	time_passed=duration_cast<milliseconds>(time_passed);

	// std::cout << "a:" << std::endl;

	// for (int i = 0; i < N; i++)
	// {
	// 	for (int j = 0; j < N; j++)
	// 	{
	// 		std::cout << a[i + j * N] << " ";
	// 	}
	// 	std::cout << std::endl;
	// }

	// std::cout << "b:" << std::endl;

	// for (int i = 0; i < N; i++)
	// {
	// 	for (int j = 0; j < N; j++)
	// 	{
	// 		std::cout << b[i + j * N] << " ";
	// 	}
	// 	std::cout << std::endl;
	// }

	// std::cout << "result:" << std::endl;

	// for (int i = 0; i < N; i++)
	// {
	// 	for (int j = 0; j < N; j++)
	// 	{
	// 		std::cout << c[i + j * N] << " ";
	// 	}
	// 	std::cout << std::endl;
	// }
	std::cout << typeid(time_passed).name()<< std::endl;
	std::cout << "Execution took " << std::to_string(time_passed.count()) << " ms" << std::endl;
}
