#!/usr/bin/env bash
# Shared by the environment installer, service manager and standalone launchers.

require_conda_root() {
    if [[ -z "${CONDA_ROOT:-}" ]]; then
        echo '[ERROR] Set CONDA_ROOT to your Conda base directory before continuing.' >&2
        echo '  export CONDA_ROOT="$(conda info --base)"' >&2
        echo '  or export CONDA_ROOT="/path/to/miniconda3"' >&2
        return 1
    fi

    local file
    for file in bin/conda bin/python etc/profile.d/conda.sh; do
        if [[ ! -f "$CONDA_ROOT/$file" || ! -r "$CONDA_ROOT/$file" ||
              ( "$file" == bin/* && ! -x "$CONDA_ROOT/$file" ) ]]; then
            printf '[ERROR] Invalid CONDA_ROOT. Cannot use %s/%s\n' "$CONDA_ROOT" "$file" >&2
            echo 'Use the base directory reported by conda info --base.' >&2
            return 1
        fi
    done

    # Pass the same absolute path to all child processes.
    CONDA_ROOT="$(CDPATH= cd -- "$CONDA_ROOT" && pwd)" || return 1
    export CONDA_ROOT
}

activate_service_env() {
    require_conda_root
    local prefix="$CONDA_ROOT/envs/$1"
    if [[ ! -x "$prefix/bin/python" ]]; then
        printf '[ERROR] Missing service environment at %s\n' "$prefix" >&2
        echo 'Run bash scripts/create_service_environment.sh all from the project root.' >&2
        return 1
    fi
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
    conda activate "$prefix"
}
