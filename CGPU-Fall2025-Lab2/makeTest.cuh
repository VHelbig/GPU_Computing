#include <tuple>
#include <cuda.h>

#define BLOCK_SIZE 32
#define REAL float

std::tuple<float,float> MakeTest(int MatSize){
// Initialize matrix dimensions

  // utilities
  cudaEvent_t start;
  cudaEvent_t stop;
  float msecTotal;

  // allocate host memory for matrices A and B
  unsigned int size_A = MatSize*MatSize;
  unsigned int mem_size_A = sizeof(float) * size_A;
  float *h_A = (float *)malloc(mem_size_A);
  unsigned int size_B = MatSize*MatSize;
  unsigned int mem_size_B = sizeof(float) * size_B;
  float *h_B = (float *)malloc(mem_size_B);
  
  // initialize host memory
  fill_random<REAL>(h_A, MatSize,MatSize);
  fill_random<REAL>(h_B, MatSize,MatSize);
  // Transpose B on the CPU before copying to device
  float* h_B_T = (float*)malloc(mem_size_B);
  for (int i = 0; i < MatSize; ++i) {
    for (int j = 0; j < MatSize; ++j) {
      h_B_T[j * MatSize + i] = h_B[i * MatSize + j];
    }
  }
 
  // allocate device memory
  float *d_A;
  cudaMalloc((void **)&d_A, mem_size_A);
  float *d_B;
  cudaMalloc((void **)&d_B, mem_size_B);

  // allocate device memory for result
  unsigned int size_C = MatSize*MatSize;
  unsigned int mem_size_C = sizeof(float) * size_C;
  float *d_C;
  cudaMalloc((void **)&d_C, mem_size_C);

  // allocate host memory for the result
  float *h_C = (float *)malloc(mem_size_C);

  dim3 threads, grid;

  // create and start timer
  cudaEventCreate(&start);
  cudaEventRecord(start, NULL);
 
  // copy host memory to device
  cudaMemcpy(d_A, h_A, mem_size_A, cudaMemcpyHostToDevice);
  
  cudaMemcpy(d_B, h_B_T, mem_size_B, cudaMemcpyHostToDevice);

  // setup execution parameters
  threads = dim3(TILE_SIZE, TILE_SIZE);
  grid = dim3(MatSize / threads.x, MatSize / threads.y);
  // execute the kernel
  tiled_transposed_matrix_multiply<<<grid, threads>>>(d_C, d_A, d_B, MatSize);

  // copy result from device to host
  cudaMemcpy(h_C, d_C, mem_size_C, cudaMemcpyDeviceToHost);

  // stop and destroy timer
  cudaEventCreate(&stop);
  cudaEventRecord(stop, NULL);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&msecTotal, start, stop);

  /* Performance computation, results and performance printing ------------ */
  auto flop = 2 * (float)MatSize * (float)MatSize * (float)MatSize;

  return std::make_tuple(msecTotal,flop);
}