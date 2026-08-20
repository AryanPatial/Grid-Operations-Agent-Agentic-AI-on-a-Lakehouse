# grid-ops-agent

An **agentic AI system for energy grid operations**. A PySpark **Delta Lake / Databricks**
medallion pipeline turns raw grid telemetry into analytics-ready tables; a **CrewAI**
multi-agent crew then answers operational questions (current state, next-week load
forecast, anomalies) and writes an executive brief; the service is packaged for
**Kubernetes** with autoscaling.

> Data engineering (Spark + Delta / Databricks) → agentic AI (CrewAI) → deployment
> (Docker + Kubernetes), end to end.

---

## What actually runs, and what needs your keys/cluster

| Layer | Runs locally out of the box? | Needs |
|-------|------------------------------|-------|
| Medallion pipeline (Spark, bronze→silver→gold) | ✅ yes (Parquet) | nothing |
| Delta Lake tables | ✅ on your machine / Databricks | Delta JARs (auto-downloaded) |
| Agent tools (query, forecast, anomaly) | ✅ yes, on real pipeline output | nothing |
| CrewAI crew (the LLM reasoning) | ⚠️ needs a key | OpenAI / Azure / Ollama |
| Kubernetes deploy | ⚠️ on your cluster | `kind` / `minikube` / cloud |

The test suite (11 tests) runs the **real Spark transforms** and the **API contract**
with the crew mocked — no GPU, no LLM key, no cloud. CI is green without secrets.

## Architecture

```
 raw CSV ─► BRONZE ─► SILVER ─► GOLD          (PySpark medallion; Delta on Databricks)
 (telemetry)  raw     cleaned   daily metrics + anomaly flags
                                    │
                                    ▼  pandas query layer (agents/tools.py)
                        ┌───────────────────────────┐
                        │  CrewAI crew (sequential)  │
                        │  Analyst → Forecaster →    │
                        │  Ops Reporter              │
                        └───────────┬───────────────┘
                                    ▼
                     FastAPI  POST /ask {region}  ──►  executive brief
                                    │
                                    ▼
                     Docker image ─► Kubernetes (Deployment + Service + HPA)
```

**Design choice that makes it testable:** `pyspark`, `crewai`, and `delta` are
imported lazily, and all analytics live in pure functions (`agents/tools.py`,
`data/pipeline.py` transforms). So the agent layer stays thin and the heavy pieces
are swapped for mocks/tiny-data in tests.

## Quickstart

```bash
git clone https://github.com/<you>/grid-ops-agent.git
cd grid-ops-agent
pip install -r requirements.txt

# 1. Build the lakehouse (generates synthetic data, runs the medallion pipeline)
python -m scripts.run_pipeline --days 120
#    -> lake/gold/grid_daily/  (Parquet by default)

# 2. Run the agentic API (needs an LLM key)
cp .env.example .env          # add OPENAI_API_KEY (or set provider=ollama, key-free)
uvicorn app.api:app --reload
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"region":"north"}'
```

No API key? Set `GRIDOPS_LLM_PROVIDER=ollama` and run a local `llama3` via
[Ollama](https://ollama.com) — the crew then runs entirely offline.

### Use Delta Lake / Databricks

```bash
GRIDOPS_STORAGE_FORMAT=delta python -m scripts.run_pipeline
```
On Databricks, Delta is native — point `data/pipeline.py` at a Unity Catalog volume
and it writes managed Delta tables unchanged.

### Kubernetes

```bash
kind create cluster
docker build -t grid-ops-agent:latest . && kind load docker-image grid-ops-agent:latest
cp k8s/secret.example.yaml k8s/secret.yaml   # add your key
kubectl apply -f k8s/
kubectl get hpa grid-ops-agent               # autoscaling 2–6 pods on CPU
```

## Semantic Kernel variant (optional)

`agents/semantic_kernel_variant.py` implements the same flow with Microsoft
Semantic Kernel (fits an Azure OpenAI stack). It's an **alternative** to the CrewAI
crew, not run alongside it — swap it into the API's runner to use it.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -v      # 11 tests: real Spark transforms + API contract, no LLM/cloud
```

## License

MIT
