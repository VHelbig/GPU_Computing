// -----------------------------------------------------------------------------
// * Name:       main_gpu.cxx
// * Purpose:    Driver for matrix multiplication on GPU
// * History:    Christophe Picard, Fall 2021
// -----------------------------------------------------------------------------

// includes, system
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>

#include <cuda.h>
#include <matrix_utils.h>

// Parsing command line options using cxxopts 
// https://github.com/jarro2783/cxxopts.git
#include "args.hxx"

// Matrix manipulation function
#include "matrix_utils.h"

// Define different gemm kernel
#include <gemm_kernel.cuh>
#include "makeTest.cuh"


///
/// Top level driver
///
int main(int argc, char **argv) {

  std::cout << "[Matrix Multiply Using CUDA] - Starting..." << std::endl;

  int numTests=8;
  int sizes[numTests]={64,128,256,514,1024,2048,4096,8192};
  float timings[numTests];
  float gflops[numTests];

  // Setup CUDA environnement 
  cudaError_t error;

  cudaDeviceProp deviceProp;
  int devID = 0;
  error = cudaGetDevice(&devID);

  if (error != cudaSuccess) {
    printf("cudaGetDevice returned error code %d, line(%d)\n", error, __LINE__);
  }

  error = cudaGetDeviceProperties(&deviceProp, devID);

  if (deviceProp.computeMode == cudaComputeModeProhibited) {
    std::cerr << "Error: device is running in <Compute Mode Prohibited>, no threads can use ::cudaSetDevice() ." <<std::endl;
    exit(EXIT_SUCCESS);
  }

  if (error != cudaSuccess) {
    printf("cudaGetDeviceProperties returned error code %d, line(%d)\n", error, __LINE__);
  } else {
    printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n", devID, deviceProp.name, deviceProp.major, deviceProp.minor);
  }
  
  MakeTest(sizes[0]);
  //Do actual test
  for(int i=0;i<numTests;i++){
      std::tuple<float,float> res=MakeTest(sizes[i]);
      timings[i]=std::get<0>(res);
      gflops[i]=std::get<1>(res);
  }
  

  cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess){
		std::cout <<"Error occured" <<std::endl;
		std::cout<<cudaGetErrorString(err)<<std::endl;
    exit(EXIT_FAILURE);
	}

  std::cout << " == Performances " << std::endl;
  // Print sizes, timings, and gflops, and save to a file
  std::ofstream outfile("gpu_results.txt");
  std::cout << "Size\tTime (ms)\tGFLOPS" << std::endl;
  outfile << "Size\tTime (ms)\tGFLOPS" << std::endl;
  for (int i = 0; i < numTests; ++i) {
    std::cout << sizes[i] << "\t" << timings[i] << "\t" << gflops[i] << std::endl;
    outfile << sizes[i] << "\t" << timings[i] << "\t" << gflops[i] << std::endl;
  }
  outfile.close();

  return (EXIT_SUCCESS);
}
