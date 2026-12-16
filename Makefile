NVCC      ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17
SIZES     := 256 512 1024 2048
THREADS   := 32 64 128 256 512 1024

.PHONY: all clean run-cpu run-gpu run-all

all: cpu gpu

cpu: src/cpu.cu src/dataset_loader.cuh
	$(NVCC) $(NVCCFLAGS) -o $@ src/cpu.cu

gpu: src/gpu.cu src/dataset_loader.cuh
	$(NVCC) $(NVCCFLAGS) -o $@ src/gpu.cu

test_loader: tools/test_loader.cu src/dataset_loader.cuh
	$(NVCC) $(NVCCFLAGS) -Isrc -o $@ tools/test_loader.cu

run-cpu: cpu
	@for n in $(SIZES); do ./cpu $$n; done

run-gpu: gpu
	@for n in $(SIZES); do for t in $(THREADS); do ./gpu $$n $$t; done; done

run-all: all
	./scripts/run_all.sh

clean:
	rm -f cpu gpu test_loader
