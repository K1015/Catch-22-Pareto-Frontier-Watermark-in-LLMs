# GPU image: full pipeline (generation, attacks, detection) plus everything in Dockerfile.cpu.
#   docker build -f docker/Dockerfile -t catch22:gpu .
#   docker run --gpus all -e HF_TOKEN -v $HF_CACHE:/hf_cache -v $PWD/artifacts/results:/data/results \
#     catch22:gpu pipeline MODEL=llama2 ARM=low
# Model weights are not baked in (Llama-2 is gated): mount a Hugging Face cache at /hf_cache
# or pass HF_TOKEN so they download on first use.
ARG BASE=pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
FROM ${BASE}
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY docker/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install -r /tmp/requirements.lock.txt bitsandbytes==0.41.3 \
    && python -c "import sys, torch, transformers; assert sys.version_info[:2] == (3, 11), sys.version; assert torch.__version__.startswith('2.5.1'), torch.__version__; print(sys.version, torch.__version__, transformers.__version__)"
ENV NLTK_DATA=/usr/local/share/nltk_data
RUN python -c "import nltk; [nltk.download(r, download_dir='/usr/local/share/nltk_data', quiet=True) for r in ('punkt', 'punkt_tab', 'wordnet', 'omw-1.4')]"
WORKDIR /opt/catch22
COPY . /opt/catch22
RUN CATCH22_EXTERNAL_DIR=/opt/catch22/external bash scripts/fetch_external.sh \
    && chmod -R a+rX /opt/catch22
ENV CATCH22_ROOT=/opt/catch22 CATCH22_EXTERNAL_DIR=/opt/catch22/external CATCH22_HF_CACHE=/hf_cache \
    CATCH22_RESULTS_DIR=/data/results CATCH22_OUTPUT_DIR=/data/outputs CATCH22_LOG_DIR=/data/logs \
    HF_HOME=/hf_cache HF_HUB_CACHE=/hf_cache PYTHONPATH=/opt/catch22
ENTRYPOINT ["/opt/catch22/docker/entrypoint.sh"]
CMD ["help"]
