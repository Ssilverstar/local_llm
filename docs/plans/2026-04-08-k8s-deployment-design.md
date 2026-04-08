# Text-to-SQL K8s Deployment Design

## 1. Model Selection Summary

| Model | Base Accuracy | Fine-tuned Accuracy | Throughput | Notes |
|-------|:------------:|:-------------------:|:----------:|-------|
| Qwen3.5-4B | 24.0% | 23.0% | 57.4 tok/s | Stable, PEFT-compatible on Windows/Linux |
| Gemma4 E4B | N/A | N/A | N/A | vLLM 0.19.0 unsupported; requires future vLLM release |

**Decision:** Qwen3.5-4B as primary model. Gemma4 E4B to be evaluated when vLLM adds `gemma4` architecture support.

Schema-specific fine-tuning (20 QA pairs, 5 epochs) showed negligible general accuracy change (-1%), confirming that domain-specific training targets schema-aware behavior rather than broad SQL generation.

## 2. Container Architecture

```
┌─────────────────────────────────────────┐
│  vLLM Container (per model)             │
│  ┌─────────────────────────────────┐    │
│  │ vllm/vllm-openai:latest        │    │
│  │ --model Qwen/Qwen3.5-4B       │    │
│  │ --enable-lora                   │    │
│  │ --lora-modules <dynamic>       │    │
│  │ --max-model-len 4096           │    │
│  │ --gpu-memory-utilization 0.85  │    │
│  └─────────────────────────────────┘    │
│  Port: 8000 (OpenAI-compatible API)     │
│  GPU: 1x NVIDIA L4 (24GB)              │
└─────────────────────────────────────────┘
```

**Base Image:** `vllm/vllm-openai:latest`

**Dockerfile Pattern:**
```dockerfile
FROM vllm/vllm-openai:latest
ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \
    "--model", "Qwen/Qwen3.5-4B", \
    "--enable-lora", \
    "--max-model-len", "4096", \
    "--gpu-memory-utilization", "0.85", \
    "--host", "0.0.0.0", \
    "--port", "8000"]
```

## 3. K8s Resource Design

### 3.1 GPU Node Pool

```yaml
# GKE example
apiVersion: container.cnrm.cloud.google.com/v1beta1
kind: ContainerNodePool
spec:
  nodeConfig:
    machineType: g2-standard-8    # 1x NVIDIA L4 24GB
    accelerators:
      - acceleratorType: nvidia-l4
        acceleratorCount: 1
    diskSizeGb: 200
  autoscaling:
    minNodeCount: 1
    maxNodeCount: 4
```

### 3.2 vLLM Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-text-to-sql
  labels:
    app: text-to-sql
spec:
  replicas: 1
  selector:
    matchLabels:
      app: text-to-sql
  template:
    metadata:
      labels:
        app: text-to-sql
    spec:
      containers:
        - name: vllm
          image: registry.example.com/vllm-text-to-sql:latest
          ports:
            - containerPort: 8000
          resources:
            requests:
              cpu: "4"
              memory: "16Gi"
              nvidia.com/gpu: "1"
            limits:
              cpu: "8"
              memory: "24Gi"
              nvidia.com/gpu: "1"
          volumeMounts:
            - name: model-cache
              mountPath: /root/.cache/huggingface
            - name: lora-adapters
              mountPath: /adapters
          readinessProbe:
            httpGet:
              path: /v1/models
              port: 8000
            initialDelaySeconds: 180
            periodSeconds: 10
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 300
            periodSeconds: 30
          env:
            - name: HF_TOKEN
              valueFrom:
                secretKeyRef:
                  name: hf-credentials
                  key: token
      volumes:
        - name: model-cache
          persistentVolumeClaim:
            claimName: model-cache-pvc
        - name: lora-adapters
          persistentVolumeClaim:
            claimName: lora-adapters-pvc
      nodeSelector:
        cloud.google.com/gke-accelerator: nvidia-l4
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
```

### 3.3 Service

```yaml
apiVersion: v1
kind: Service
metadata:
  name: vllm-text-to-sql
spec:
  type: ClusterIP
  ports:
    - port: 8000
      targetPort: 8000
      protocol: TCP
  selector:
    app: text-to-sql
```

### 3.4 HPA (Horizontal Pod Autoscaler)

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: vllm-text-to-sql-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: vllm-text-to-sql
  minReplicas: 1
  maxReplicas: 4
  metrics:
    - type: Pods
      pods:
        metric:
          name: vllm_num_requests_waiting
        target:
          type: AverageValue
          averageValue: "5"
```

### 3.5 Model Storage (PVC)

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: model-cache-pvc
spec:
  accessModes: [ReadOnlyMany]
  storageClassName: standard-rwo
  resources:
    requests:
      storage: 50Gi
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: lora-adapters-pvc
spec:
  accessModes: [ReadWriteMany]
  storageClassName: standard-rwx
  resources:
    requests:
      storage: 10Gi
```

## 4. LoRA Adapter Management

### Dynamic Loading Strategy

vLLM supports `--lora-modules` for static loading and `/v1/load_lora_adapter` API for dynamic loading.

**Per-Schema Adapter Pattern:**
```
/adapters/
├── ecommerce/        # ecommerce schema adapter
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── inventory/        # inventory schema adapter
│   ├── adapter_config.json
│   └── adapter_model.safetensors
└── hr/               # HR schema adapter
    ├── adapter_config.json
    └── adapter_model.safetensors
```

**API Usage:**
```bash
# Use specific schema adapter
curl /v1/completions -d '{"model": "ecommerce", "prompt": "..."}'

# Use base model (no adapter)
curl /v1/completions -d '{"model": "Qwen/Qwen3.5-4B", "prompt": "..."}'
```

**Dynamic Registration:**
```bash
curl -X POST /v1/load_lora_adapter \
  -d '{"lora_name": "new_schema", "lora_path": "/adapters/new_schema"}'
```

## 5. Schema Fine-tuning Pipeline

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ New Schema   │───>│ Generate QA  │───>│ QLoRA Train  │───>│ Deploy LoRA  │
│ Registration │    │ Pairs        │    │ (GPU Job)    │    │ Adapter      │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

### K8s Training Job

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: schema-finetune-ecommerce
spec:
  template:
    spec:
      containers:
        - name: trainer
          image: registry.example.com/text-to-sql-trainer:latest
          command: ["python", "src/schema_finetune.py", "configs/schema_finetune_config.yaml"]
          resources:
            requests:
              nvidia.com/gpu: "1"
            limits:
              nvidia.com/gpu: "1"
          volumeMounts:
            - name: lora-adapters
              mountPath: /output
      restartPolicy: Never
      nodeSelector:
        cloud.google.com/gke-accelerator: nvidia-l4
  backoffLimit: 2
```

**Pipeline Steps:**
1. User registers new schema (DDL + sample QA pairs)
2. Training Job runs QLoRA fine-tuning (~2-5 min for 20 QA pairs)
3. LoRA adapter saved to shared PVC
4. vLLM dynamically loads new adapter via API
5. New schema available immediately for queries

## 6. Monitoring

### Key Metrics

| Metric | Source | Alert Threshold |
|--------|--------|----------------|
| `vllm_num_requests_running` | vLLM Prometheus | > 10 sustained |
| `vllm_num_requests_waiting` | vLLM Prometheus | > 5 for HPA |
| `vllm_avg_generation_throughput_toks_per_s` | vLLM Prometheus | < 30 tok/s |
| `vllm_gpu_cache_usage_perc` | vLLM Prometheus | > 90% |
| GPU utilization | DCGM exporter | < 20% (scale down) |
| GPU memory | DCGM exporter | > 95% |

### Prometheus ServiceMonitor

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: vllm-monitor
spec:
  selector:
    matchLabels:
      app: text-to-sql
  endpoints:
    - port: http
      path: /metrics
      interval: 15s
```

### Grafana Dashboard

- Request latency (p50/p95/p99)
- Token throughput (tok/s)
- GPU utilization and memory
- Queue depth (waiting requests)
- LoRA adapter cache hit rate

## 7. CI/CD Pipeline

```
┌─────────┐   ┌──────────┐   ┌───────────┐   ┌──────────┐   ┌──────────┐
│ Git Push│──>│ Build    │──>│ Eval Gate │──>│ Push     │──>│ Rolling  │
│         │   │ Container│   │ (>=20%    │   │ Registry │   │ Update   │
│         │   │          │   │ accuracy) │   │          │   │          │
└─────────┘   └──────────┘   └───────────┘   └──────────┘   └──────────┘
```

**Steps:**
1. **Build:** Docker build with vLLM + model config
2. **Eval Gate:** Run `eval_vllm.py` against test dataset; fail if accuracy < threshold
3. **Push:** Push to container registry (GCR/ECR/ACR)
4. **Deploy:** Rolling update to K8s Deployment (zero-downtime)

**Model Update Strategy:**
- Base model updates: New container image → rolling update
- LoRA adapter updates: Copy to PVC → dynamic reload (no restart)

## 8. Resource Estimates

### Per-Model Instance (L4 24GB)

| Resource | Value |
|----------|-------|
| GPU Memory | ~9 GB (model) + ~2 GB (KV cache) |
| CPU | 4-8 cores |
| RAM | 16-24 GB |
| Disk | 10 GB (model) + 1 GB (adapters) |
| Throughput | ~50-60 tok/s (single request) |

### Cost Estimate (GKE, us-central1)

| Config | Monthly Cost (approx) |
|--------|----------------------|
| 1x g2-standard-8 (1 L4) | ~$500 |
| 2x g2-standard-8 (HA) | ~$1,000 |
| + Storage (50GB SSD) | ~$10 |
| + Egress | Variable |
