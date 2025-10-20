
// -----------------------------------------------------------------------------
// * Name:       main_cpu.cxx
// * Purpose:    Driver for matrix multiplication on CPU
// * History:    Christophe Picard, Fall 2021
// -----------------------------------------------------------------------------

#include <chrono>
#include <cmath>
#include <iostream>
#include <tuple>

// #include <typeinfo>

// Parsing command line options using cxxopts 
// https://github.com/jarro2783/cxxopts.git
#include "args.hxx"

#include "gemm_noblas.h"
#include "matrix_utils.h"

/*----------------------------------------------------------------------------*/
/* Floating point datatype and op                                             */
/*----------------------------------------------------------------------------*/
#ifdef DP
typedef double REAL;
#else
typedef float REAL;
#endif
#define check_out 1

std::tuple<float, float> MakeTest(int MatSize) {

  // Initialisation 
  int M = MatSize;
  int N = MatSize;
  int K = MatSize;

  REAL *A = new REAL[M*K];
  REAL *B = new REAL[K*N];

  fill_random<REAL>(A, M, K);
  fill_random<REAL>(B, K, N);
  REAL *C = new REAL[M*N];
  REAL *TB = new REAL[N*K];
  fill_zero<REAL>(C, M, N);

  // Matrix product computation
  std::cout << " Product of two matrices of float"
            << " of size " << M << "x" << K << " and " << K << "x" << N
            << std::endl;


  auto start = std::chrono::system_clock::now();

  gemm_cpu_noblas_par<REAL>(A, B, C, M, N, K); 
  
  auto elapse = std::chrono::system_clock::now() - start;
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(elapse);

  /* Performance computation, results and performance printing ------------ */
  auto flop = 2 * M * N * K ;

  float ms = duration.count();
  float gflops = flop / ms / 1e+6;

  delete[] A;
  delete[] B;
  delete[] C;
  delete[] TB;

  return std::make_tuple(ms, gflops);
}

/*----------------------------------------------------------------------------*/
/* Toplevel function.                                                         */
/*----------------------------------------------------------------------------*/
int main(int argc, char *argv[]) {
  std::cout << "[Matrix Multiply Using CPU]" << std::endl;

  std::cout << " == Computation starts..." << std::endl;

  int NumMeasures=6;
  int sizes[NumMeasures]={4,  403,  802, 1201, 1600, 2000};
  float timings[NumMeasures];
  float gflops[NumMeasures];

  for (int i=0;i<NumMeasures;i++){
    std::tuple<float, float> res=MakeTest(sizes[i]);
    timings[i]=std::get<0>(res);
    gflops[i]=std::get<1>(res);
  }


  std::cout << " == Performances " << std::endl;
  // Print sizes, timings, and gflops, and save to a file
  std::ofstream outfile("cpu_results.txt");
  std::cout << "Size\tTime (ms)\tGFLOPS" << std::endl;
  outfile << "Size\tTime (ms)\tGFLOPS" << std::endl;
  for (int i = 0; i < NumMeasures; ++i) {
    std::cout << sizes[i] << "\t" << timings[i] << "\t" << gflops[i] << std::endl;
    outfile << sizes[i] << "\t" << timings[i] << "\t" << gflops[i] << std::endl;
  }
  outfile.close();

  /* End of the parallel program ------------------------------------------ */
  return (EXIT_SUCCESS);
}