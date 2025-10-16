#include <stdio.h>
#include <stdlib.h>
#include <time.h>

//CUDA RunTime API
#include <cuda_runtime.h>

#define MATRIX_SIZE 1024

#define threadDim 16 	//can be 4, 8, 16 or 32

#define sharedDim (threadDim * threadDim)

void printDeviceProp(const cudaDeviceProp &prop)
{
    printf("Device Name : %s.\n", prop.name);
    printf("totalGlobalMem : %d.\n", prop.totalGlobalMem);
    printf("sharedMemPerBlock : %d.\n", prop.sharedMemPerBlock);
    printf("regsPerBlock : %d.\n", prop.regsPerBlock);
    printf("warpSize : %d.\n", prop.warpSize);
    printf("memPitch : %d.\n", prop.memPitch);
    printf("maxThreadsPerBlock : %d.\n", prop.maxThreadsPerBlock);
    printf("maxThreadsDim[0 - 2] : %d %d %d.\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("maxGridSize[0 - 2] : %d %d %d.\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    printf("totalConstMem : %d.\n", prop.totalConstMem);
    printf("major.minor : %d.%d.\n", prop.major, prop.minor);
    printf("clockRate : %d.\n", prop.clockRate);
    printf("textureAlignment : %d.\n", prop.textureAlignment);
    printf("deviceOverlap : %d.\n", prop.deviceOverlap);
    printf("multiProcessorCount : %d.\n", prop.multiProcessorCount);
}

//CUDA Initialization
bool InitCUDA()
{
    int count;
    cudaGetDeviceCount(&count);
    if (count == 0) 
    {
        fprintf(stderr, "There is no device.\n");
        return false;
    }

    int i;
    for (i = 0; i < count; i++) 
    {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        printDeviceProp(prop);
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) 
        {
            if (prop.major >= 1) 
            {
            break;
            }
        }
    }
    if (i == count) 
    {
        fprintf(stderr, "There is no device supporting CUDA 1.x.\n");
        return false;
    }
    cudaSetDevice(i);
    return true;
}

// Generate Random Matrix Elements
void matgen(float* a, int n)
{
    int i, j;
    for (i = 0; i < n; i++)
    {
        for (j = 0; j < n; j++)
        {
            a[i * n + j] = (float)rand() / RAND_MAX + (float)rand() / (RAND_MAX * RAND_MAX);
	    //printf("%f\n", a[i * n + j]);
        }
    }
}

/* Task 1 & 2: Implement Your Kernel Function Here */
__global__ static void matMultCUDA(const float* a, const float* b, float* c, int n)
{
	__shared__ float sharedA[sharedDim];
	__shared__ float sharedB[sharedDim];

	int row = blockIdx.y * blockDim.y + threadIdx.y;
        int column = blockIdx.x * blockDim.x + threadIdx.x;
	float temp = 0;
	for (int i = 0; i < ((n + blockDim.x -1) / blockDim.x); i++){
	     sharedA[threadIdx.y * blockDim.x + threadIdx.x] = a[threadIdx.x + (row * n) + (i * blockDim.x)];
	     sharedB[threadIdx.y * blockDim.x + threadIdx.x] = b[column + (i * blockDim.x * n) + (threadIdx.y * n)];
	     __syncthreads();
	     for ( int j = 0; j < blockDim.x; j++ ){
	     	  temp += sharedA[threadIdx.y * blockDim.x + j] * sharedB[j * blockDim.x + threadIdx.x];
	     }
	     __syncthreads();
	}
	c[row * n + column] = temp;	
}

int main()
{
    if (!InitCUDA()) return 0; 

    float *a, *b, *c, *d;

    int n = MATRIX_SIZE;

    int sharedMemSizeBits = 65536;
    int numFloats = sharedMemSizeBits/sizeof(float);
    int actualMemSize = numFloats * sizeof(float);
    int numBlocksNeeded = ceil((float) (n * n * sizeof(float)) / (float) actualMemSize);
    printf("numBlocksNeeded: %i\n", numBlocksNeeded);

    a = (float*)malloc(sizeof(float)* n * n); 
    b = (float*)malloc(sizeof(float)* n * n); 
    c = (float*)malloc(sizeof(float)* n * n); 
    d = (float*)malloc(sizeof(float)* n * n);

    srand(0);

    matgen(a, n);
    matgen(b, n);

    float *cuda_a, *cuda_b, *cuda_c;

    /* Task: Memory Allocation */
    cudaMalloc(&cuda_a, n * n * sizeof(float));
    cudaMalloc(&cuda_b, n * n * sizeof(float));
    cudaMalloc(&cuda_c, n * n * sizeof(float));



    /* Task: CUDA Memory Copy from Host to Device */
    cudaMemcpy(cuda_a, a, n * n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(cuda_b, b, n * n * sizeof(float), cudaMemcpyHostToDevice);

    /* Task: Number of Blocks and Threads && Dimention*/
    int gridDim = n / threadDim;
    dim3 dimGrid(gridDim,gridDim);   //64
    dim3 dimBlock(threadDim,threadDim);  //16

    // Kernel Execution
    matMultCUDA << < dimGrid, dimBlock >> >(cuda_a , cuda_b , cuda_c , n);

    /* Task: CUDA Memory Copy from Device to Host */
    cudaMemcpy(c, cuda_c, n * n * sizeof(float), cudaMemcpyDeviceToHost);
    
    //Free
    cudaFree(cuda_a);
    cudaFree(cuda_b);
    cudaFree(cuda_c);

    // CPU Implementation of MatMul
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        { 
            double t = 0;
            for (int k = 0; k < n; k++)
            { 
                t += a[i * n + k] * b[k * n + j]; 
            } 
            d[i * n + j] = t; 

        } 
    }
    
    // Check the accuracy of GPU results with CPU results
    float max_err = 0;
    float average_err = 0; 
    for (int i = 0; i < n; i++) 
    {
        for (int j = 0; j < n; j++) 
        {
            if (d[i * n + j] != 0)
            { 
                float err = fabs((c[i * n + j] - d[i * n + j]) / d[i * n + j]);
                if (max_err < err) max_err = err; 
                average_err += err; 
            } 
        } 
    }
    printf("Max error: %g Average error: %g\n",max_err, average_err / (n * n));
    /*
    for (int i = 0; i < n; i++) 
    {
        for (int j = 0; j < n; j++) 
        {
            if (d[i * n + j] != 0)
            { 
		if ( c[i * n + j] != d[i *n + j]){
		    int index = i * n + j;
		    printf("failed for: %i\n", index);
		    printf("cuda: %f, seq: %f\n", c[index], d[index]);
		}
            } 
        } 
    }
    */
    //printf("cuda[0]: %g, seq[0]: %g\n", c[0], d[0]);
    return 0;
}
