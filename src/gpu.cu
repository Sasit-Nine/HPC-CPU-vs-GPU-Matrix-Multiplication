#include <iostream>
#include <vector>
#include <cstdint>
#include <chrono>
#include <fstream>

#include "dataset_loader.cuh"
#include <cuda_runtime_api.h>

using namespace std;
using namespace std::chrono;

__global__ void matrixMulGPU(
  const int32_t *A,
  const int32_t *B,
  int32_t *C,
  int N
) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N*N) {
    int row = idx/N;
    int col = idx%N;
    int sum = 0;
    for (int k = 0; k<N; k++) {
      sum += A[row*N+k] * B[k*N+col];
    }
    C[idx] = sum;
  }
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    cerr << "Usage: ./gpu <N> <threadPerBlock>\n";
    return 1;
  }

  int N = atoi(argv[1]);
  int threadPerBlock = atoi(argv[2]);
  int size = N*N;
  int gridDim = (size+threadPerBlock-1)/threadPerBlock;


  if (N != 256 && N!= 512 && N!= 1024 && N!= 2048) {
    cerr << "N must be greater than 0\n";
    return 1;
  }

  vector<int32_t> C(N*N);

  string filename = "./datasets/dataset_" + to_string(N) + ".bin";

  Dataset dataset;

  if(!loadDataset(filename, dataset)) {
    cerr << "Dataset loading failed\n";
    return 1;
  }

  if(dataset.N != N) {
    cout << "filename : " << filename << endl;
    cout << "Dataset.N : " << dataset.N << endl;
    cout << "N : " << N << endl;
    cerr << "Dataset size does not match requested N\n";
    return 1;
  }

  cout << "Dataset Loaded Successfully!\n";
  cout << "Matrix Size: " << N << "x" << N << endl;

  cudaEvent_t start, stop;
  float time;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start,0);

  int32_t *d_a, *d_b, *d_c;

  cudaMalloc((void **)&d_a, size*sizeof(int32_t));
  cudaMalloc((void **)&d_b, size*sizeof(int32_t));
  cudaMalloc((void **)&d_c, size*sizeof(int32_t));

  cudaMemcpy(d_a, dataset.A.data(), size*sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, dataset.B.data(), size*sizeof(int32_t), cudaMemcpyHostToDevice);

  matrixMulGPU<<<gridDim, threadPerBlock>>>(
        d_a,
        d_b,
        d_c,
        N
  );

  cudaMemcpy(C.data(), d_c, size*sizeof(int32_t), cudaMemcpyDeviceToHost);

  cudaEventRecord(stop,0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&time, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  string outputFilename = "./outputs/gpu_result_" + to_string(N) +
                  "_threads_" + to_string(threadPerBlock) + ".txt";
  ofstream outputFile(outputFilename);
  if (!outputFile.is_open()) {
    cerr << "Cannot open output file: " << strerror(errno) << endl;
    return 1;
  }

  outputFile << "Matrix Size: " << N << "x" << N << "\n";
  outputFile << "Time : " << time << "ms" << "\n";  
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      outputFile << C[i * N + j] << " ";
    }
    outputFile << "\n";
  }

  outputFile.close();
  
  cout << "\nGPU Matrix Multiplication Complete!\n";
  cout << "Execution Time: " << time << " ms\n";
  cout << "\nMatrix C First 10 Elements:\n";
  for (int i = 0; i < min<size_t>(10, C.size()); i++) {
    cout << C[i] << " ";
  }
  cout << endl;
  return 0;
}
