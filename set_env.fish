#!/usr/bin/env fish

if ! string match -q -- "*from sourcing file*" (status)
    echo -e "This script is ment to be sourced. Try\n\n    source "(status filename)" $argv"
    exit 1
end

function show_scalar_variable
    echo $argv[1] = $$argv[1]
end

function show_list_variable
    echo "$argv[1]:"
    for p in $$argv[1]
        echo "  * $p"
    end
    echo
end

# 配置项目路径
set -l SCRIPT_PATH (realpath (dirname (status -f)))
set -xg PROJECT_PATH "$SCRIPT_PATH"
set -xg CACHE_DIR    "$PROJECT_PATH"/cache
set -xg DATA_DIR     "$PROJECT_PATH"/data

show_scalar_variable PROJECT_PATH
show_scalar_variable CACHE_DIR
show_scalar_variable DATA_DIR

# 配置python环境
if test -d "$SCRIPT_PATH/.venv"
    echo "Activating python virtual environment..."
    source "$SCRIPT_PATH"/.venv/bin/activate.fish
else if set -q argv[1]
    echo "Activating '$argv[1]'..."
    conda activate "$argv[1]"
end

# 如果当前目录下存在 .env 文件, 则 source 它.
if test -f $SCRIPT_PATH/.env
    export $(xargs -L 1 < $SCRIPT_PATH/.env)
    echo Setting environment variables by .env file:
    cat $SCRIPT_PATH/.env
end

set -x -g --path --prepend PYTHONPATH "$PROJECT_PATH"
show_list_variable PYTHONPATH
