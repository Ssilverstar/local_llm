# Text-to-SQL LLM Fine-Tuning PRD

## 1. Overview

MariaDB 환경에서 자연어 질의를 SQL로 변환하는 경량 LLM을 QLoRA 파인튜닝으로 구축한다.

**목표**: 자연어 입력 → MariaDB 호환 SQL 쿼리 자동 생성

**핵심 제약**:
- Windows PC: RTX 5080 VRAM 16GB (개발/테스트)
  - **WSL2 (권장)**: Unsloth + triton 네이티브 지원, Gemma4 QLoRA 가능
  - **Windows native (대안)**: triton-windows 포크 + PyTorch nightly cu128
- Linux 서버: NVIDIA L4 24GB (본격 학습/운영)
- 대상 DB: MariaDB (MySQL 호환 SQL dialect)

**RTX 5080 (Blackwell sm_120) 호환성 참고**:
- 공식 PyTorch stable은 sm_120 미지원 → PyTorch nightly cu128 필요
- WSL2에서 triton이 네이티브로 동작하여 Unsloth 완전 지원
- Windows native에서는 `triton-windows` 포크 패키지로 Unsloth 사용 가능

---

## 2. Model Comparison

### 2.1 후보 모델 (4B 클래스)

| | Gemma 4 E4B | Qwen3.5-4B | Qwen3-4B |
|---|---|---|---|
| **파라미터** | 4B effective (PLE) | 4B (Gated Delta + MoE) | 4B dense |
| **컨텍스트** | 128K | 256K | 32K |
| **라이선스** | Gemma (상업 가능) | Apache 2.0 | Apache 2.0 |
| **text-to-SQL** | Google 공식 QLoRA 가이드 존재 | 구조화 추론 강점 | XiYanSQL 시리즈 존재 |
| **Unsloth** | 지원 | 지원 | 지원 |
| **양자화** | GGUF/GPTQ/AWQ | GGUF/GPTQ/AWQ | GGUF/GPTQ/AWQ |

### 2.2 선정 결과

- **1순위: Gemma 4 E4B** — 공식 text-to-SQL 가이드, PLE 아키텍처로 추론 효율적
- **2순위: Qwen3.5-4B** — 최신 모델, 256K 컨텍스트, 비교 실험 대상

두 모델 모두 학습 후 Spider/BIRD 벤치마크로 비교 평가.

---

## 3. Fine-Tuning Strategy

### 3.1 방법론: QLoRA + Unsloth

| 항목 | 설정 |
|------|------|
| **기법** | QLoRA (4-bit NF4 quantization + LoRA) |
| **프레임워크** | Unsloth + HuggingFace PEFT + bitsandbytes |
| **LoRA rank** | 16 (text-to-SQL은 구조화된 태스크이므로 낮은 rank로 충분) |
| **LoRA alpha** | 32 |
| **LoRA target** | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| **Learning rate** | 2e-4 |
| **Batch size** | 2 (16GB) / 4 (24GB) |
| **Gradient accumulation** | 4 |
| **Epochs** | 3 |
| **Max seq length** | 2048 (SQL 쿼리 + 스키마 + 질문 수용) |
| **Optimizer** | adamw_8bit |

### 3.2 왜 FFT가 아닌 QLoRA인가

- FFT는 4B 모델 기준 32GB+ VRAM 필요 → 두 환경 모두 불가
- QLoRA는 ~8-10GB VRAM으로 4B 모델 학습 가능
- Unsloth로 VRAM 70% 절감, 속도 2배 향상
- 품질 손실은 ~1-2%로 미미

### 3.3 학습 내용 (What to Teach)

1. **Schema Understanding**: 테이블/컬럼 구조 해석
2. **Natural Language → SQL Mapping**: 자연어 의도를 SQL 문법으로 변환
3. **MariaDB Dialect**: MySQL/MariaDB 특화 문법 (LIMIT, IFNULL, GROUP_CONCAT 등)
4. **Complex Queries**: JOIN, 서브쿼리, 집계함수, HAVING, UNION
5. **Error Awareness**: 잘못된 질의에 대한 적절한 응답

---

## 4. Training Data

### 4.1 데이터셋

| 데이터셋 | 용도 | 규모 | 특징 |
|----------|------|------|------|
| **gretel/synthetic_text_to_sql** | 학습 (primary) | 100K+ | Apache 2.0, 100개 도메인 |
| **Spider** | 평가 | 10K+ | 학계 표준 벤치마크 |
| **BIRD-SQL** | 평가 | 12K+ | 실제 환경 반영 |

### 4.2 데이터 포맷

학습 데이터는 아래 형식으로 전처리:

```
### Task: Generate a MariaDB-compatible SQL query from the given natural language question.

### Schema:
CREATE TABLE employees (
  id INT PRIMARY KEY,
  name VARCHAR(100),
  department_id INT,
  salary DECIMAL(10,2)
);
CREATE TABLE departments (
  id INT PRIMARY KEY,
  name VARCHAR(100)
);

### Question:
각 부서별 평균 급여가 500만원 이상인 부서를 보여줘

### SQL:
SELECT d.name, AVG(e.salary) as avg_salary
FROM employees e
JOIN departments d ON e.department_id = d.id
GROUP BY d.name
HAVING AVG(e.salary) >= 5000000;
```

### 4.3 MariaDB 특화 처리

- SQL dialect을 MariaDB 호환으로 통일 (PostgreSQL 문법 → MariaDB 변환)
- MariaDB 전용 함수 학습: `IFNULL()`, `GROUP_CONCAT()`, `DATE_FORMAT()` 등
- 데이터 타입 매핑: MariaDB 기준으로 정규화

---

## 5. Hardware & Performance

### 5.1 환경별 설정

| | Windows WSL2 (16GB VRAM) | Windows Native (16GB VRAM) | Linux L4 (24GB VRAM) |
|---|---|---|---|
| **역할** | 개발, Gemma4 학습 | Qwen3.5 fallback | 본격 학습, 운영 |
| **Unsloth** | 완전 지원 (triton native) | triton-windows 포크 필요 | 완전 지원 |
| **Gemma4 지원** | 가능 (Unsloth) | PEFT 미지원 → Unsloth 필수 | 가능 |
| **QLoRA 학습** | batch 2, grad_accum 4 | batch 2, grad_accum 4 | batch 4, grad_accum 4 |
| **추론 (4-bit)** | ~100-150 tok/s | ~100-150 tok/s | ~80-120 tok/s |

### 5.2 모델 크기 권장

**4B 모델 권장** — 이유:
- 16GB에서 QLoRA 학습 가능 (여유 있음)
- 24GB에서 FP16 추론도 가능
- SQL 쿼리는 보통 50-200 토큰 → 30 tok/s면 1초 내 응답
- 4B는 text-to-SQL처럼 구조화된 태스크에 충분한 용량

### 5.3 성능 목표

| 지표 | 목표 |
|------|------|
| **추론 속도** | >= 30 tok/s (1초 내 SQL 생성) |
| **Spider EX (Execution Accuracy)** | >= 70% |
| **BIRD EX** | >= 50% |
| **학습 시간 (L4)** | gretel 100K 기준 ~2-4시간 |

---

## 6. Project Structure

```
local_llm/
├── docs/plans/                          ← PRD, 설계 문서
├── data/                                ← 데이터셋 다운로드/전처리
├── src/
│   ├── data_prep.py                     ← 데이터 전처리 (gretel → 학습 포맷)
│   ├── train.py                         ← QLoRA 학습 (Unsloth)
│   ├── eval.py                          ← Spider/BIRD 평가
│   ├── inference.py                     ← 추론 테스트 + MariaDB 실행
│   └── mariadb_schema.py               ← MariaDB 스키마 추출 유틸
├── configs/
│   └── train_config.yaml                ← 학습 하이퍼파라미터
├── models/                              ← 학습된 LoRA 어댑터
└── requirements.txt
```

---

## 7. Implementation Plan

### Phase 1: 환경 구축 + 데이터 준비
1. WSL2 Ubuntu 환경 셋업 (Python 3.12 + CUDA + triton)
2. Python venv 생성 및 requirements.txt 설치
3. gretel 데이터셋 다운로드 및 MariaDB 포맷으로 전처리
4. MariaDB 스키마 추출 유틸 구현

### Phase 2: 학습
5. Gemma 4 E4B QLoRA 학습 (WSL2 + Unsloth)
6. Qwen3.5-4B QLoRA 학습 (Windows native fallback 또는 WSL2)
7. (추후) L4에서 풀 데이터셋 학습

### Phase 3: 평가 + 추론
7. Spider dev set 평가 스크립트
8. 추론 파이프라인 (자연어 → SQL → MariaDB 실행)
9. 토큰 생성 속도 벤치마크

### Phase 4: 비교 실험
10. Qwen3.5-4B 동일 조건 학습
11. 두 모델 비교 리포트 생성
