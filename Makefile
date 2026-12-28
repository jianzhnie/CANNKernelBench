.PHONY: help status check test build clean

PYTHON ?= python3

help:
	@printf '%s\n' \
		'Available commands' \
		'  make status  Show the catalog and backend layout' \
		'  make check   Validate task specs against the catalog' \
		'  make test    Run the test suite' \
		'  make build   Build the standalone wheel' \
		'  make clean   Remove generated build artifacts'

status:
	$(PYTHON) -m tools.project_status

check:
	$(PYTHON) -m tools.project_status --check

test:
	$(PYTHON) -m pytest -q

build:
	./build.sh

clean:
	find build dist -mindepth 1 -maxdepth 1 -exec rm -rf {} + 2>/dev/null || true
