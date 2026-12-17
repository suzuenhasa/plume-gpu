# Portable Makefile for plume-gpu (CUDA 11.8 / 12.x / 13.x; Linux / Docker / HPC / Conda)
# Override GPU architecture for newer cards: e.g. make ARCH=-arch=sm_89 (RTX 40xx), sm_90 (H100), sm_120 (RTX 5070)
NVCC     ?= $(shell command -v nvcc 2>/dev/null || ([ -x /usr/local/cuda/bin/nvcc ] && echo /usr/local/cuda/bin/nvcc) || echo /usr/local/cuda-11.8/bin/nvcc)
ARCH     ?= -arch=sm_75

HDF5_INC := $(shell \
  if [ -f /usr/include/hdf5/serial/hdf5.h ]; then echo "-I/usr/include/hdf5/serial"; \
  elif [ -n "$$CONDA_PREFIX" ] && [ -f "$$CONDA_PREFIX/include/hdf5.h" ]; then echo "-I$$CONDA_PREFIX/include"; \
  elif [ -f "$(HOME)/anaconda3/include/hdf5.h" ]; then echo "-I$(HOME)/anaconda3/include"; \
  fi)
HDF5_LIB := $(shell \
  if [ -d /usr/lib/x86_64-linux-gnu/hdf5/serial ]; then echo "-L/usr/lib/x86_64-linux-gnu/hdf5/serial"; \
  elif [ -n "$$CONDA_PREFIX" ] && [ -d "$$CONDA_PREFIX/lib" ]; then echo "-L$$CONDA_PREFIX/lib -Xlinker -rpath,$$CONDA_PREFIX/lib"; \
  elif [ -d "$(HOME)/anaconda3/lib" ]; then echo "-L$(HOME)/anaconda3/lib -Xlinker -rpath,$(HOME)/anaconda3/lib"; \
  fi)
S3_FLAGS := $(shell \
  if ([ -f /usr/include/x86_64-linux-gnu/curl/curl.h ] || [ -f /usr/include/curl/curl.h ] || [ -f "$(HOME)/anaconda3/include/curl/curl.h" ]) && \
     ([ -f /usr/include/openssl/hmac.h ] || [ -f "$(HOME)/anaconda3/include/openssl/hmac.h" ]); then \
     echo "-DHAVE_S3_VFD -lcurl -lcrypto"; \
  fi)

NVFLAGS   = -O3 $(ARCH) -std=c++17 $(HDF5_INC) $(HDF5_LIB)
LIBS      = -lhdf5 -lpthread $(S3_FLAGS)

all: bin/emit-imap-doas-gpu bin/emit-v3-gpu bin/s2-mbmp-gpu

bin/emit-imap-doas-gpu: cuda/emit_imap_doas_gpu.cu cuda/df64.cuh cuda/s5p_s3_vfd.hpp
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) cuda/emit_imap_doas_gpu.cu -o $@ $(LIBS)

bin/emit-v3-gpu: cuda/emit_v3_full212_gpu.cu cuda/df64.cuh cuda/s5p_s3_vfd.hpp
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) cuda/emit_v3_full212_gpu.cu -o $@ $(LIBS)

bin/s2-mbmp-gpu: cuda/s2_mbmp_gpu.cu cuda/df64.cuh
	@mkdir -p bin
	$(NVCC) -O3 $(ARCH) -std=c++17 cuda/s2_mbmp_gpu.cu -o $@

clean:
	rm -rf bin
