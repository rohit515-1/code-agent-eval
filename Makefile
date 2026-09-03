.PHONY: install test evaluate lint clean

install:
	pip install -e ".[dev]"

test:
	pytest -q

evaluate:
	codeagent evaluate --dataset tasks/benchmark --agent mock

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.egg-info" -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
