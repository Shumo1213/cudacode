ARCH ?= sm_60
HOST_COMP ?= mpicc

NVCC = nvcc
CXX = $(HOST_COMP)

# 去掉 --use_fast_math 以提高精度稳定性
NVCC_FLAGS = -arch=$(ARCH) -ccbin=$(HOST_COMP) -O3 -Xcompiler -fopenmp -Xcompiler -Wall
LDFLAGS = -lm -L/usr/local/cuda/lib64 -lcudart

TARGET = poisson_mpi_cuda
OBJS = main.o cuda_kernels.o

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) -o $@ $(OBJS) $(LDFLAGS) -fopenmp

cuda_kernels.o: cuda_kernels.cu settings.h
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

main.o: main.cpp settings.h
	$(HOST_COMP) -O3 -fopenmp -I/usr/local/cuda/include -c $< -o $@

clean:
	rm -f $(TARGET) $(OBJS)