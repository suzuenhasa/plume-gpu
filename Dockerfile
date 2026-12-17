# Zero-friction reproducible container for plume-gpu (zero Python/GDAL required at runtime!)
# Build: docker build --build-arg GPU_ARCH=-arch=sm_89 -t plume-gpu .
# Run:   docker run --gpus all -v ~/.earthdata_token:/root/.earthdata_token:ro plume-gpu --rad <EMIT_URL> ...
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ARG GPU_ARCH=-arch=sm_75
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential libhdf5-dev libcurl4-openssl-dev libssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/plume-gpu
COPY Makefile ./
COPY cuda/ ./cuda/
COPY cache/ ./cache/
COPY benchmarks/ ./benchmarks/

RUN make ARCH=${GPU_ARCH}

ENTRYPOINT ["/opt/plume-gpu/bin/emit-v3-gpu"]
CMD ["--help"]
