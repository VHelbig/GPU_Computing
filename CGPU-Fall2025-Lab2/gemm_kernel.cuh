
__global__ void
gemm_naive( float* C, float* A, float* B, int wA, int wB)
{
  // Block index
  int bx = blockIdx.x;
  int by = blockIdx.y;
  
  // Thread index
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  
  // Accumulate row i of A and column j of B
  int i = by * blockDim.y + ty;
  int j = bx * blockDim.x + tx;
  
  float accu = 0.0;
  
  for(int k=0; k<wA; k++){
    accu += A[ i * wA + k ] * B[ k * wB + j ];
  }
  
  // Write the block sub-matrix to device memory;
  // each thread writes one element
  C[ i * wB + j ] = accu;
  
}

#define TILE_SIZE 16
__global__ void
tiled_matrix_multiply( float* C, float* A, float* B, int N)
{
  // Block index
  int bx = blockIdx.x;
  int by = blockIdx.y;
  
  // Thread index
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  
  //load a and b
  __shared__ float A_tile[TILE_SIZE][TILE_SIZE];
  __shared__ float B_tile[TILE_SIZE][TILE_SIZE];

  //for each tile to sum
  float tmp_sum=0.0f;

  for (int i=0;i<N/TILE_SIZE;i++){
      //All thread load one part of the tile
      int col_a=i*TILE_SIZE+tx;
      int row_a=by*TILE_SIZE+ty;
      A_tile[ty][tx]=A[row_a*N+col_a];

      int col_b=bx*TILE_SIZE+tx;
      int row_b=i*TILE_SIZE+ty;
      B_tile[ty][tx]=B[row_b*N+col_b];

      __syncthreads();

      //compute mini matrix product
      for (int k=0;k<TILE_SIZE;k++){
        tmp_sum+=A_tile[ty][k]*B_tile[k][tx];
      }

      __syncthreads();
  }

  //put results back to global
  int row_c=by*TILE_SIZE+ty;
  int col_c=bx*TILE_SIZE+tx;

  C[row_c*N+col_c]=tmp_sum;
}

__global__ void
tiled_transposed_matrix_multiply( float* C, float* A, float* B, int N)
{
  // Block index
  int bx = blockIdx.x;
  int by = blockIdx.y;
  
  // Thread index
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  
  //load a and b
  __shared__ float A_tile[TILE_SIZE][TILE_SIZE];
  __shared__ float B_tile[TILE_SIZE][TILE_SIZE+1];

  //for each tile to sum
  float tmp_sum=0.0f;

  for (int i=0;i<N/TILE_SIZE;i++){
      //All thread load one part of the tile
      int col_a=i*TILE_SIZE+tx;
      int row_a=by*TILE_SIZE+ty;
      A_tile[ty][tx]=A[row_a*N+col_a];

      int col_b=i*TILE_SIZE+tx;
      int row_b=bx*TILE_SIZE+ty;
      B_tile[ty][tx]=B[row_b*N+col_b];

      __syncthreads();

      //compute mini matrix product
      for (int k=0;k<TILE_SIZE;k++){
        tmp_sum+=A_tile[ty][k]*B_tile[tx][k];
      }

      __syncthreads();
  }

  //put results back to global
  int row_c=by*TILE_SIZE+ty;
  int col_c=bx*TILE_SIZE+tx;

  C[row_c*N+col_c]=tmp_sum;
}