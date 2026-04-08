FROM vllm/vllm-openai:latest

ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \
    "--model", "Qwen/Qwen3.5-4B", \
    "--max-model-len", "4096", \
    "--gpu-memory-utilization", "0.85", \
    "--host", "0.0.0.0", \
    "--port", "8000"]
