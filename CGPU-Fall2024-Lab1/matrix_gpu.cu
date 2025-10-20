// Matrix addition, CPU version

#include <iostream>
__global__ void add_matrix(float *a, float *b, float *c)
{
	int index=threadIdx.x+blockIdx.x*1024+blockIdx.y*2048;

	c[index] = a[index] + b[index];
}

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

bool CheckResults(float *c,float *a, float *b,int N){
	int index;
	bool resultTrue=true;

	for (int i = 0; i < N; i++){
		for (int j = 0; j < N; j++)
		{
			index = i + j * N;
			if(c[index] != a[index] + b[index]){
				resultTrue=false;
				return resultTrue;
			}
		}
	}
	return resultTrue;
}

int main()
{
	const int N = 2048;

	// declare arrays
	float *a=new float[N * N];
	float *b=new float[N * N];
	float *c=new float[N * N];
	float *empty=new float[N * N];

	// initialize arrays
	for (int i = 0; i < N; i++)
	{
		for (int j = 0; j < N; j++)
		{
			a[i + j * N] = 10 + i;
			b[i + j * N] = float(j) / N;
		}
	}

	// declare GPU
	size_t array_mem_size = N * N * sizeof(float);
	float *a_d;
	float *b_d;
	float *c_d;
	cudaMalloc((void **)&a_d, array_mem_size);
	cudaMalloc((void **)&b_d, array_mem_size);
	cudaMalloc((void **)&c_d, array_mem_size);


	// move data to gpu
	cudaMemcpy(a_d, empty, array_mem_size, cudaMemcpyHostToDevice);
	cudaMemcpy(b_d, empty, array_mem_size, cudaMemcpyHostToDevice);
	cudaMemcpy(a_d, a, array_mem_size, cudaMemcpyHostToDevice);
	cudaMemcpy(b_d, b, array_mem_size, cudaMemcpyHostToDevice);

	// thread topology
	dim3 blockSize(1024, 1, 1);
	dim3 gridSize(2, 2048, 1);

	// Capture Time Object
	cudaEvent_t start;
	cudaEventCreate(&start);
	cudaEvent_t stop;
	cudaEventCreate(&stop);

	// Record time
	cudaEventRecord(start, 0);
	cudaEventSynchronize(start);

	// compute
	add_matrix<<<gridSize, blockSize>>>(a_d, b_d, c_d);

	cudaDeviceSynchronize();

	// Record time
	cudaEventRecord(stop, 0);
	cudaEventSynchronize(stop);

	float time_passed;

	cudaEventElapsedTime(&time_passed, start, stop);

	// retrieve results
	cudaMemcpy(c, c_d, array_mem_size, cudaMemcpyDeviceToHost);

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess){
		std::cout <<"Error occured" <<std::endl;
		std::cout<<cudaGetErrorString(err)<<std::endl;
	}else{
		std::cout <<"No error occured" <<std::endl;
	}


	

	std::cout << "Execution took ";
	std::cout << time_passed;
	std::cout << " ms" << std::endl;

	if(CheckResults(c,a,b,N)){
		std::cout << "Results are correct" << std::endl;
	}else{
		std::cout << "Results are not correct" << std::endl;
	}

	
	free(a);free(b);free(c);
	cudaFree(a_d);
	cudaFree(b_d);
	cudaFree(c_d);
}
