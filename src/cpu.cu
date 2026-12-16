#include <iostream>
#include <vector>
#include <cstdint>
#include <chrono>
#include <fstream>

#include "dataset_loader.cuh"

using namespace std;
using namespace std::chrono;

void matrixMulCPU (
  const int32_t* A,
  const int32_t* B,
  int32_t* C,
  int N
) {
  for (int i=0; i<N; i++) {
    for (int j=0; j<N; j++) {
      int32_t sum = 0;
      for (int k=0; k<N; k++) {
        sum += A[i*N+k] * B[k*N+j];
      }
      C[i*N+j] = sum;
    }
  }
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    cerr << "Usage: ./cpu <N>\n";
    return 1;
  }

  int N = atoi(argv[1]);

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

  auto start = high_resolution_clock::now();
  matrixMulCPU(
        dataset.A.data(),
        dataset.B.data(),
        C.data(),
        N
  );

  auto end = high_resolution_clock::now();
  double executionTime = duration<double, milli>(end - start).count();
  cout << "\nCPU Matrix Multiplication Complete!\n";
  cout << "Execution Time: " << executionTime << " ms\n";
  cout << "\nMatrix C First 10 Elements:\n";

  string outputFilename = "./outputs/cpu_result_" + to_string(N) + ".txt";
  ofstream outputFile(outputFilename);
  if (!outputFile.is_open()) {
    cerr << "Cannot open output file: " << strerror(errno) << endl;
    return 1;
  }

  outputFile << "Matrix Size: " << N << "x" << N << "\n";
  outputFile << "Time : " << executionTime << "ms" << "\n";
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      outputFile << C[i * N + j] << " ";
    }
    outputFile << "\n";
  }

  outputFile.close();  

  for (int i = 0; i < min<size_t>(10, C.size()); i++) {
    cout << C[i] << " ";
  }
  cout << endl;
  return 0;
}
