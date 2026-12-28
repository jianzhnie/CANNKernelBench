"""Self-contained TileLang programs shared by the level 1 adapters."""

import math
import os
from enum import Enum
from functools import cache

import torch

MAX_CORE_DIM = 65535
TILELANG_BLOCK_SIZE = int(os.environ.get("KERNELBENCH_TILELANG_BLOCK_SIZE", "2048"))


def launch_configuration(
    element_count: int, block_size: int = TILELANG_BLOCK_SIZE
) -> tuple[int, int, int]:
    """Return total blocks, a CoreDim-safe grid, and blocks per program."""
    if element_count <= 0:
        raise ValueError("element_count must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    block_count = math.ceil(element_count / block_size)
    blocks_per_program = math.ceil(block_count / MAX_CORE_DIM)
    grid_count = math.ceil(block_count / blocks_per_program)
    return block_count, grid_count, blocks_per_program


def tilelang_pass_configs() -> dict[Enum, bool]:
    """Return the synchronization and tail handling options for Ascend."""
    import tilelang

    return {
        tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
        tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
        tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        tilelang.PassConfigKey.TL_ASCEND_TAIL_MASK: True,
    }


@cache
def exp_program(
    element_count: int,
    block_size: int,
    scale: float,
    shift: float,
    base_log: float,
):
    """Compile one FP32 TileLang specialization for generalized exp."""
    import tilelang
    import tilelang.language as language

    _, grid_count, blocks_per_program = launch_configuration(element_count, block_size)

    @tilelang.jit(out_idx=[1], pass_configs=tilelang_pass_configs())
    def kernel():
        @language.prim_func
        def main(
            input_tensor: language.Tensor((1, element_count), "float"),
            output_tensor: language.Tensor((1, element_count), "float"),
        ):
            with language.Kernel(grid_count, is_npu=True) as (kernel_index, _):
                input_buffer = language.alloc_ub((1, block_size), "float")
                output_buffer = language.alloc_ub((1, block_size), "float")
                for block_offset in language.serial(blocks_per_program):
                    block_index = kernel_index * blocks_per_program + block_offset
                    start = block_index * block_size
                    language.copy(
                        input_tensor[0, start : start + block_size], input_buffer
                    )
                    if scale == 1.0 and shift == 0.0 and base_log == 1.0:
                        language.tile.exp(output_buffer, input_buffer)
                    else:
                        language.tile.mul(output_buffer, input_buffer, scale)
                        language.tile.add(output_buffer, output_buffer, shift)
                        language.tile.mul(output_buffer, output_buffer, base_log)
                        language.tile.exp(output_buffer, output_buffer)
                    language.copy(
                        output_buffer, output_tensor[0, start : start + block_size]
                    )

        return main

    return kernel()


@cache
def swi_glu_program(element_count: int, block_size: int):
    """Compile one FP32 TileLang specialization for official SwiGLU."""
    import tilelang
    import tilelang.language as language

    _, grid_count, blocks_per_program = launch_configuration(element_count, block_size)

    @tilelang.jit(out_idx=[2], pass_configs=tilelang_pass_configs())
    def kernel():
        @language.prim_func
        def main(
            first_tensor: language.Tensor((1, element_count), "float"),
            second_tensor: language.Tensor((1, element_count), "float"),
            output_tensor: language.Tensor((1, element_count), "float"),
        ):
            with language.Kernel(grid_count, is_npu=True) as (kernel_index, _):
                first_buffer = language.alloc_ub((1, block_size), "float")
                second_buffer = language.alloc_ub((1, block_size), "float")
                output_buffer = language.alloc_ub((1, block_size), "float")
                for block_offset in language.serial(blocks_per_program):
                    block_index = kernel_index * blocks_per_program + block_offset
                    start = block_index * block_size
                    language.copy(
                        first_tensor[0, start : start + block_size], first_buffer
                    )
                    language.copy(
                        second_tensor[0, start : start + block_size], second_buffer
                    )
                    language.tile.sigmoid(output_buffer, first_buffer)
                    language.tile.mul(output_buffer, output_buffer, first_buffer)
                    language.tile.mul(output_buffer, output_buffer, second_buffer)
                    language.copy(
                        output_buffer, output_tensor[0, start : start + block_size]
                    )

        return main

    return kernel()


def launch_exp(
    input: torch.Tensor,
    base: float,
    scale: float,
    shift: float,
) -> torch.Tensor:
    """Launch a TileLang FP32 exp program and restore the input dtype."""
    input_values = input.float().contiguous().reshape(-1)
    block_size = TILELANG_BLOCK_SIZE
    base_log = 1.0 if base <= 0 else math.log(base)
    program = exp_program(input_values.numel(), block_size, scale, shift, base_log)
    output_values = program(input_values.reshape(1, -1))
    return output_values.reshape(input.shape).to(input.dtype)


def launch_swi_glu(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Launch a TileLang FP32 SwiGLU program and restore the input dtype."""
    first_values = first.float().contiguous().reshape(-1)
    second_values = second.float().contiguous().reshape(-1)
    block_size = TILELANG_BLOCK_SIZE
    program = swi_glu_program(first_values.numel(), block_size)
    output_values = program(first_values.reshape(1, -1), second_values.reshape(1, -1))
    return output_values.reshape(first.shape).to(first.dtype)
