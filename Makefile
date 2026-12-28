CLUSTER_NAME := hsl-mlops

.PHONY: cluster-up cluster-down cluster-status test lint

cluster-up:
	kind create cluster --config k8s/kind-config.yaml

cluster-down:
	kind delete cluster --name $(CLUSTER_NAME)

cluster-status:
	kubectl cluster-info --context kind-$(CLUSTER_NAME)
	kubectl get nodes -o wide

lint:
	ruff check src tests

test:
	pytest -v
