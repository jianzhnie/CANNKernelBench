#!/usr/bin/env python3
"""Compatibility entry point for the runtime error parser."""

from parse_runtime_error import main  # noqa: I001


if __name__ == "__main__":
    raise SystemExit(main())
