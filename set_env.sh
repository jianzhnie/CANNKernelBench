#!/usr/bin/env bash

# CANNKernelBench 的唯一开发环境入口。
# 使用方式：source /home/jianzhnie/llmtuner/llm/CANNKernelBench/set_env.sh

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    printf '%s\n' '请使用 source set_env.sh 加载环境，直接执行不会保留环境变量。' >&2
    exit 2
fi

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
hardware_config=${CANNKB_HARDWARE_CONFIG:-$repository_root/config/hardware_910c.yaml}

read_hardware_value() {
    local key="$1"
    sed -nE "s/^[[:space:]]*${key}:[[:space:]]*['\"]?([^'\"]+)['\"]?[[:space:]]*$/\1/p" \
        "$hardware_config" | head -n 1
}

if [[ ! -r "$hardware_config" ]]; then
    printf '[CANNKernelBench] environment setup failed: missing %s\n' "$hardware_config" >&2
    return 1 2>/dev/null || exit 1
fi

install_path=${CANN_INSTALL_ROOT:-$(read_hardware_value install_root)}
conda_root=${CANN_CONDA_ROOT:-$(read_hardware_value conda_root)}
conda_env=${CANN_CONDA_ENV:-$(read_hardware_value conda_env)}
expected_python=${CANNKB_EXPECTED_PYTHON:-$(read_hardware_value python_version)}
expected_cann=${CANNKB_EXPECTED_CANN:-$(read_hardware_value cann_version)}

if [[ -z "$install_path" || -z "$conda_root" || -z "$conda_env" ]]; then
    printf '%s\n' '[CANNKernelBench] environment setup failed: hardware environment fields are incomplete' >&2
    return 1 2>/dev/null || exit 1
fi

fail_environment_setup() {
    printf '[CANNKernelBench] environment setup failed: %s\n' "$1" >&2
    if declare -F restore_nounset >/dev/null 2>&1; then
        restore_nounset
    fi
    return 1 2>/dev/null || exit 1
}

toolkit_env="$install_path/ascend-toolkit/set_env.sh"
atb_env="$install_path/nnal/atb/set_env.sh"
conda_activate="$conda_root/bin/activate"

if [[ ! -r "$toolkit_env" ]]; then
    fail_environment_setup "missing $toolkit_env"
    return 1 2>/dev/null || exit 1
fi
if [[ ! -r "$atb_env" ]]; then
    fail_environment_setup "missing $atb_env"
    return 1 2>/dev/null || exit 1
fi
if [[ ! -r "$conda_activate" ]]; then
    fail_environment_setup "missing $conda_activate"
    return 1 2>/dev/null || exit 1
fi

# The vendor ATB script references ZSH_VERSION directly.  Temporarily disable
# nounset so this entry point remains safe when sourced from a strict shell.
case "$-" in
    *u*) _ckb_nounset_was_set=1; set +u ;;
    *) _ckb_nounset_was_set=0 ;;
esac

restore_nounset() {
    if [[ "${_ckb_nounset_was_set:-0}" == 1 ]]; then
        set -u
    fi
    unset _ckb_nounset_was_set
}

# shellcheck disable=SC1090
source "$toolkit_env" || {
    fail_environment_setup "failed to source $toolkit_env"
    return 1 2>/dev/null || exit 1
}
# shellcheck disable=SC1090
source "$atb_env" || {
    fail_environment_setup "failed to source $atb_env"
    return 1 2>/dev/null || exit 1
}
# shellcheck disable=SC1090
source "$conda_activate" "$conda_env" || {
    fail_environment_setup "failed to activate $conda_env"
    return 1 2>/dev/null || exit 1
}

if ! command -v python3 >/dev/null 2>&1; then
    fail_environment_setup 'python3 is not available after Conda activation'
    return 1 2>/dev/null || exit 1
fi

actual_python=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if [[ -n "$expected_python" && "$actual_python" != "$expected_python" ]]; then
    printf '[CANNKernelBench] environment warning: Python %s is active, expected %s\n' \
        "$actual_python" "$expected_python" >&2
    if [[ "${CANNKB_STRICT_ENV:-0}" == 1 ]]; then
        fail_environment_setup 'active Python version does not match hardware configuration'
        return 1 2>/dev/null || exit 1
    fi
fi

if [[ -n "$expected_cann" && "${ASCEND_HOME_PATH:-}" != *"$expected_cann"* ]]; then
    printf '[CANNKernelBench] environment warning: ASCEND_HOME_PATH=%s, expected CANN %s\n' \
        "${ASCEND_HOME_PATH:-unset}" "$expected_cann" >&2
    if [[ "${CANNKB_STRICT_ENV:-0}" == 1 ]]; then
        fail_environment_setup 'active CANN version does not match hardware configuration'
        return 1 2>/dev/null || exit 1
    fi
fi

export CANNKERNELBENCH_ENV_SCRIPT="${BASH_SOURCE[0]}"
export CANNKERNELBENCH_ENV_NAME="$conda_env"
export CANNKERNELBENCH_CANN_ROOT="$install_path"
export CANNKB_ROOT="$repository_root"
export CANNKB_HARDWARE_CONFIG="$hardware_config"
export CANNKB_EXPECTED_PYTHON="$expected_python"
export CANNKB_EXPECTED_CANN="$expected_cann"
export CANNKB_PYTHON_ACTUAL="$actual_python"

cannkernelbench_check_env() {
    local strict="${1:-${CANNKB_STRICT_ENV:-0}}"
    local checker="$repository_root/.agents/skills/environment-ascend-910c/scripts/check_910c_env.py"
    if [[ ! -r "$checker" ]]; then
        fail_environment_setup "missing $checker"
        return 1
    fi
    if ! python3 -c 'import yaml' >/dev/null 2>&1; then
        fail_environment_setup 'PyYAML is missing from the active Conda environment'
        return 1
    fi
    local args=(--config "$hardware_config")
    [[ "${CANNKB_ENV_CHECK_JSON:-0}" == 1 ]] && args+=(--json)
    [[ "$strict" == 1 ]] && args+=(--strict)
    python3 "$checker" "${args[@]}"
}

cannkernelbench_install_tilelang_ascend() {
    local wheel="${1:-${CANNKB_TILELANG_ASCEND_WHEEL:-}}"
    local source_dir="${CANNKB_TILELANG_ASCEND_SOURCE:-}"
    local repository="${CANNKB_TILELANG_ASCEND_REPO:-https://github.com/tile-ai/tilelang-ascend.git}"

    if [[ -z "$source_dir" ]]; then
        if [[ -d "$HOME/llmtuner/wheels/tilelang-ascend/src/.git" ]]; then
            source_dir="$HOME/llmtuner/wheels/tilelang-ascend/src"
        else
            source_dir="$HOME/src/tilelang-ascend"
        fi
    fi

    if [[ -z "$wheel" ]]; then
        local candidate
        for candidate in "$HOME"/llmtuner/wheels/tilelang-ascend/tilelang-*.whl; do
            if [[ -f "$candidate" ]]; then
                if [[ "$candidate" == *-cp312-* && "${CANNKB_PYTHON_ACTUAL:-}" != 3.12 ]]; then
                    printf '[CANNKernelBench] skipping incompatible TileLang-Ascend wheel %s for Python %s\n' \
                        "$candidate" "${CANNKB_PYTHON_ACTUAL:-unknown}" >&2
                    continue
                fi
                wheel="$candidate"
                break
            fi
        done
    fi

    if [[ -n "$wheel" ]]; then
        [[ -f "$wheel" ]] || {
            fail_environment_setup "missing TileLang-Ascend wheel $wheel"
            return 1
        }
        python3 -m pip install "$wheel" || return 1
    else
        if [[ ! -d "$source_dir" ]]; then
            git clone --recursive "$repository" "$source_dir" || return 1
        elif [[ -d "$source_dir/.git" ]]; then
            git -C "$source_dir" submodule update --init --recursive || return 1
        else
            fail_environment_setup \
                "TileLang-Ascend source must be a git clone with submodules: $source_dir"
            return 1 2>/dev/null || exit 1
        fi
        (
            cd "$source_dir" || exit 1
            export ASCEND_HOME_PATH
            local build_args=()
            [[ "${CANNKB_TILELANG_ASCEND_ENABLE_LLVM:-0}" == 1 ]] && build_args+=(--enable-llvm)
            ./build_wheel_ascend.sh "${build_args[@]}" || exit 1
            local wheels=(dist/tilelang-*.whl)
            [[ -f "${wheels[0]}" && "${#wheels[@]}" -eq 1 ]] || exit 1
            python3 -m pip install "${wheels[0]}"
        ) || return 1
    fi

    python3 -c 'import tilelang; print(f"tilelang={tilelang.__version__}")'
}

if [[ "${CANNKB_INSTALL_TILELANG_ASCEND:-0}" == 1 ]]; then
    cannkernelbench_install_tilelang_ascend || {
        fail_environment_setup 'TileLang-Ascend installation failed'
        return 1 2>/dev/null || exit 1
    }
fi

restore_nounset
