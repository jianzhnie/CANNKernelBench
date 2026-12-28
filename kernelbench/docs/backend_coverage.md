# Standalone backend coverage

The standalone tree reports backend coverage from the source metadata instead of
inferring support from the PyTorch baseline. Run the matrix inside the CANN
container before each NPU campaign.

```bash
PYTHONPATH=/home/jianzhnie/llmtuner/llm/Ascend-Kernel \
  python3 -m kernelbench.tools.benchmarks.backend_matrix
```

`native` means the backend module has a backend-specific implementation entry
point. It still requires precision and performance evidence on the target NPU
before it is accepted as verified. `reference_adapter` means the route is an
NPU-executable adapter around the standalone PyTorch contract. It is useful for
precision bring-up, but it must not be counted as a three-backend result. `missing`
means the backend has no callable route.

The strict form is useful as a completion gate.

```bash
PYTHONPATH=/home/jianzhnie/llmtuner/llm/Ascend-Kernel \
  python3 -m kernelbench.tools.benchmarks.backend_matrix --strict
```
