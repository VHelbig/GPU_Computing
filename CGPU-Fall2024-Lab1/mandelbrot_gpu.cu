#include <cstdio>
#include <cstdlib>
#include <string>
#include <cmath>
#include <iostream>
#include "readppm.h"

unsigned char *pixels = NULL;
unsigned char *pixels_d = NULL;

// Init image data
void initBitmap(int width, int height)
{
	if (pixels) free(pixels);
    if (pixels_d) cudaFree(pixels_d);
	pixels = (unsigned char *)malloc(width * height * 4);
    cudaMalloc((void **)&pixels_d,width * height * 4);
}

#define DIM 512

// Select precision here! float or double!
#define MYFLOAT float

// User controlled parameters
#define MAX_ITER 20
__device__ MYFLOAT offsetx = -200, offsety = 0, zoom = 0;
__device__ MYFLOAT scale = 1.5;

// Complex number class
struct cuComplex
{
    MYFLOAT   r;
    MYFLOAT   i;
    
    __device__ cuComplex( MYFLOAT a, MYFLOAT b ) : r(a), i(b)  {}
    
    __device__ float magnitude2( void )
    {
        return r * r + i * i;
    }
    
    __device__ cuComplex operator*(const cuComplex& a)
    {
        return cuComplex(r*a.r - i*a.i, i*a.r + r*a.i);
    }
    
    __device__ cuComplex operator+(const cuComplex& a)
    {
        return cuComplex(r+a.r, i+a.i);
    }
};

__device__ int mandelbrot( int x, int y)
{
    MYFLOAT jx = scale * (MYFLOAT)(DIM/2 - x + offsetx/scale)/(DIM/2);
    MYFLOAT jy = scale * (MYFLOAT)(DIM/2 - y + offsety/scale)/(DIM/2);

    cuComplex c(jx, jy);
    cuComplex a(jx, jy);

    int i = 0;
    for (i=0; i<MAX_ITER; i++)
    {
        a = a * a + c;
        if (a.magnitude2() > 1000)
            return i;
    }

    return i;
}

__global__ void computeFractal( unsigned char *ptr)
{
    int x=threadIdx.x;
    int y=blockIdx.y;
    int offset = x + y * DIM;

    // now calculate the value at that position
    int fractalValue = mandelbrot( x, y);
    
    // Colorize it
    int red = 255 * fractalValue/MAX_ITER;
    if (red > 255) red = 255 - red;
    int green = 255 * fractalValue*4/MAX_ITER;
    if (green > 255) green = 255 - green;
    int blue = 255 * fractalValue*20/MAX_ITER;
    if (blue > 255) blue = 255 - blue;
    
    ptr[offset*4 + 0] = red;
    ptr[offset*4 + 1] = green;
    ptr[offset*4 + 2] = blue;
    
    ptr[offset*4 + 3] = 255;
}

// Main program, inits
int main( int argc, char** argv) 
{

    dim3 BlockSize(512,1,1);

    dim3 GridSize(512,1,1);

    initBitmap(DIM, DIM);

    cudaEvent_t start;
    cudaEventCreate(&start);
    cudaEvent_t stop;
    cudaEventCreate(&stop);

    // Record time
    cudaEventRecord(start, 0);
    cudaEventSynchronize(start);

    //compute
    computeFractal<<<GridSize,BlockSize>>>(pixels_d);
    cudaDeviceSynchronize();

    // Record time
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float time_passed;

    cudaEventElapsedTime(&time_passed, start, stop);

    cudaMemcpy(pixels, pixels_d, DIM*DIM*4, cudaMemcpyDeviceToHost);
    // std::cout << (int)pixels[0]<<std::endl;
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    std::cout<<"Errors occured: "<<cudaGetErrorString(err)<<std::endl;

    // Dump to PPM
	writeppm("fractalout.ppm", DIM, DIM, pixels);

    std::cout << "Execution took ";
	std::cout << time_passed;
	std::cout << " ms" << std::endl;

    free(pixels);
    cudaFree(pixels_d);
}
