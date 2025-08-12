#!/usr/bin/env bash

(return 0 2>/dev/null) && sourced=1 || sourced=0
if [ "$sourced" = "0" ]; then
    echo -e "This script is ment to be sourced. Try\n\n    source $0 $*\n"
    exit 1
fi

# 配置项目路径
SCRIPT_PATH=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
export PROJECT_PATH="$SCRIPT_PATH"
export CACHE_DIR="$PROJECT_PATH"/cache
export DATA_DIR="$PROJECT_PATH"/data
echo "PROJECT_PATH = $PROJECT_PATH"
echo "DATA_DIR = $DATA_DIR"
echo "CACHE_DIR = $CACHE_DIR"

# 配置python环境
# 配置python环境
if [ -d "$SCRIPT_PATH/.venv" ]; then
    echo "Activating python virtual environment..."
    source "$SCRIPT_PATH"/.venv/bin/activate
elif [ $# -eq 0 ]; then
    echo "no conda environment given";
else
    echo "Activating '$1'..."
    conda activate "$1"
fi

if [ -f "$SCRIPT_PATH"/.env ]; then
    export "$(xargs -L 1 < "$SCRIPT_PATH"/.env)"
    echo Setting environment variables by .env file:
cat "$SCRIPT_PATH"/.env
fi

export PYTHONPATH="$PROJECT_PATH":"$PYTHONPATH"
echo "PYTHONPATH = $PYTHONPATH"
