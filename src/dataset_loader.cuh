#ifndef DATASET_LOADER_CUH
#define DATASET_LOADER_CUH

#include <iostream>
#include <vector>
#include <fstream>
#include <cstdint>

struct Dataset {
  int N;
  std::vector<int32_t> A;
  std::vector<int32_t> B;
};

bool loadDataset(
  const std::string& filename,
  Dataset& dataset
) {
  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    std::cerr << "Cannot Open: " << filename << "\n";
    return false;
  }

  file.read(
    reinterpret_cast<char*>(&dataset.N),
    sizeof(dataset.N)
  );

  if (!file || dataset.N <= 0) {
    std::cerr << "Invalid dataset header \n";
    return false;
  }

  size_t totalElement = static_cast<size_t>(dataset.N) * dataset.N;
  dataset.A.resize(totalElement);
  dataset.B.resize(totalElement);

  file.read(
    reinterpret_cast<char*>(dataset.A.data()),
    totalElement*sizeof(int32_t)
  );

  if (!file) {
    std::cerr << "Cannot read Matrix A\n";
    return false;
  }

  file.read(
    reinterpret_cast<char*>(dataset.B.data()),
    totalElement*sizeof(int32_t)
  );
  
  if (!file) {
    std::cerr << "Cannot read Matrix A\n";
    return false;
  }

  file.close();

  return true;
}

#endif
