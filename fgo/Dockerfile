FROM python:3.11-slim
WORKDIR /work
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 gtsam==4.2 evo==1.38.3
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu
RUN pip install --no-cache-dir matplotlib==3.10.1 numpy==1.26.4
COPY ins/strapdown.py ins/
COPY repeatability/common.py repeatability/
COPY fgo/ fgo/
CMD ["python","-m","unittest","fgo.test_engine","fgo.test_field","fgo.test_gru","fgo.test_controls","fgo.test_anchors","-v"]
