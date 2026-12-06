#!/usr/bin/env sh
# Headless tests for the wb Neovim plugin.
#   editors/nvim/tests/run.sh            # uses <repo>/.venv/bin/wb if it exists, else wb on PATH
#   WB_CMD=/path/to/wb editors/nvim/tests/run.sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
if [ -z "${WB_CMD:-}" ]; then
  if [ -x "$root/.venv/bin/wb" ]; then WB_CMD="$root/.venv/bin/wb"; else WB_CMD=wb; fi
fi
export WB_CMD
cd "$here/.."
exec nvim --headless --noplugin -i NONE -u tests/minimal_init.lua -c "lua require('wb_test').run()"
