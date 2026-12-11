# Exports a Hugging Face model to the ONNX layout open-source-model-server loads.
# Built and run on the GPU server by deploy.py; CPU is enough for the export.
FROM python:3.11-slim
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
 && pip install --no-cache-dir -r /tmp/requirements.txt
COPY export_model.py triton_decoder.py /app/
ENV HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
ENTRYPOINT ["python", "/app/export_model.py"]
