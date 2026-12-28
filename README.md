# HSL City Bike Trip Duration MLOps (Incomplete - in progress!)

End-to-end Kubernetes MLOps pipeline predicting Helsinki & Espoo (HSL) City Bike trip durations (`Duration (sec.)`) from open historical trip data (2024–2025) and station coordinates.

## Architecture & Roadmap
- **Data Ingestion & Validation:** Automated monthly ingestion from HSL Open Data (`od-trips`) + station coordinates (`GBFS`), stored in MinIO (S3).
- **Training & HPO:** LightGBM regression + Optuna hyperparameter tuning tracked and registered in MLflow.
- **Serving:** Containerized FastAPI inference service deployed on Kubernetes (`kind`) with `/predict` and `/metrics`.
- **Monitoring & Alerting:**
  - Service health & latency via **Prometheus + Grafana** with custom alert rules.
  - Monthly data/target drift & regression quality via **Evidently AI**.
- **Automation & CI/CD:** Kubernetes `CronJob` for monthly ingestion/monitoring/retraining + GitHub Actions (`ruff`, `pytest`).
- **Map Visualization:** Interactive Helsinki station & trip duration map.

## Quickstart (Local Kubernetes)
```bash
# 1. Start local Kubernetes cluster
make cluster-up

# 2. Check cluster status
make cluster-status
```
