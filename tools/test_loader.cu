#include <iostream>
#include "dataset_loader.cuh"

int main() {
  Dataset dataset;
  if(!loadDataset("./dataset_256.bin",dataset)) {
    return 1;
  }

  std::cout << "Dataset Loaded Successfully!\n";

  std::cout << "Matrix Size: " << dataset.N << " x " << dataset.N << '\n';
  std::cout << "Total Elements: " << dataset.A.size() << '\n';
  std::cout << "\nMatrix A First 10 Elements:\n";
  for (int i = 0; i < 10; i++) {
        std::cout << dataset.A[i] << " ";
  }

  std::cout << "\n\nMatrix B First 10 Elements:\n";

  for (int i = 0; i < 10; i++) {
        std::cout << dataset.B[i] << " ";
  }

  std::cout << '\n';
  return 0;
}
