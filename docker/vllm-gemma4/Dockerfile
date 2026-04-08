FROM vllm/vllm-openai:latest

ARG HF_TOKEN
ENV HF_TOKEN=${HF_TOKEN}

ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \
    "--model", "google/gemma-4-E4B", \
    "--quantization", "awq", \
    "--max-model-len", "4096", \
    "--gpu-memory-utilization", "0.85", \
    "--host", "0.0.0.0", \
    "--port", "8000"]
