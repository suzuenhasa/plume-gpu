NVCC      = /usr/local/cuda-11.8/bin/nvcc
CONDA     = /home/suzunik/anaconda3
S3_FLAGS  := $(shell if [ \( -f "$(CONDA)/include/curl/curl.h" -o -f "/usr/include/x86_64-linux-gnu/curl/curl.h" -o -f "/usr/include/curl/curl.h" \) -a \( -f "/usr/include/openssl/hmac.h" -o -f "$(CONDA)/include/openssl/hmac.h" \) ]; then echo "-DHAVE_S3_VFD -lcurl -lcrypto"; fi)
NVFLAGS   = -O3 -arch=sm_75 -std=c++17 -I$(CONDA)/include -L$(CONDA)/lib -Xlinker -rpath,$(CONDA)/lib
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
	$(NVCC) -O3 -arch=sm_75 -std=c++17 cuda/s2_mbmp_gpu.cu -o $@

clean:
	rm -rf bin
