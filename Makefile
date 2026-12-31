.PHONY: help status check workflow-check env-check contract-plan backend-matrix precision-cpu task-cards native-smoke test build clean

PYTHON ?= python3

help:
	@printf '%s\n' \
		'Available commands' \
		'  make status  Show the catalog and backend layout' \
		'  make check   Validate task specs against the catalog' \
		'  make workflow-check  Validate the 910C workflow configuration' \
		'  make env-check  Load set_env.sh and validate the active 910C environment' \
		'  make contract-plan   Preview the CPU contract gate command' \
		'  make backend-matrix  Show native and adapter backend coverage' \
		'  make precision-cpu   Run CPU precision alignment for official cases' \
		'  make task-cards     Generate and validate all official task cards' \
		'  make native-smoke   Run bounded native backend NPU smoke checks' \
		'  make test    Run the test suite' \
		'  make build   Build the standalone wheel' \
		'  make clean   Remove generated build artifacts'

status:
	$(PYTHON) -m tools.project_status

check:
	$(PYTHON) -m tools.project_status --check

workflow-check:
	$(PYTHON) -m tools.workflow_config --check
	$(MAKE) env-check

env-check:
	bash -lc 'source ./set_env.sh && CANNKB_ENV_CHECK_JSON=1 cannkernelbench_check_env 1'

contract-plan:
	$(PYTHON) .agents/skills/precision-gate/scripts/run_contract_gate.py --dry-run

backend-matrix:
	$(PYTHON) -m tools.benchmarks.backend_matrix --json

precision-cpu:
	$(PYTHON) -m tools.benchmarks.validate_all_cpu --max-elements 5000000

task-cards:
	$(PYTHON) -m tools.rsi.create_task_cards

native-smoke:
	$(PYTHON) -m tools.benchmarks.native_smoke

test:
	$(PYTHON) -m pytest -q

build:
	./build.sh

clean:
	find build dist -mindepth 1 -maxdepth 1 -exec rm -rf {} + 2>/dev/null || true
