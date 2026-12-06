-- Options for the wb plugin. See :help wb-config.
local M = {}
local executable = vim.fn.has("win32") == 1 and "wb.exe" or "wb"

M.defaults = {
  -- How to run the engine. A list ({ "wb" }, { "/path/python", "-m", "wb.cli" }) or a string:
  -- a path to a python executable (gets "-m wb.cli" added) or to the `wb` script.
  cmd = { executable },
  -- Run `wb inspect` on BufEnter, BufWritePost and (debounced) while typing.
  auto = true,
  debounce_ms = 300,
  filetypes = { "python" },
  -- Extra flags for every call, e.g. input = "1,28,28" or class = "Net".
  input = nil,
  class = nil,
  virtual_text = true, -- shapes at the end of forward() lines
  layer_hints = true, -- in -> out shape and parameter count at __init__ layer lines
  diagnostics = true, -- size mismatches and errors as vim.diagnostic entries
  flash_ms = 1500, -- how long changed lines stay highlighted after an edit
  notify_loading = true, -- say "wb: loading..." once, on the first (slow, torch-importing) run
  arrow = "→",
  float = { border = "rounded" },
  -- "auto": use a running `wb serve` for the file when there is one (instant inspects, live
  -- sync with the GUI), else spawn the CLI. "server": only the server. "cli": only the CLI.
  -- Or a custom table with run(req, callback). See lua/wb/transport.lua.
  transport = "auto",
}

M.options = vim.deepcopy(M.defaults)

function M.setup(opts)
  M.options = vim.tbl_deep_extend("force", vim.deepcopy(M.defaults), opts or {})
  if opts and opts.cmd then
    M.options.cmd = opts.cmd -- lists are replaced, not merged
  end
end

--- The argv prefix that starts the engine.
function M.command()
  local c = M.options.cmd
  if type(c) == "string" then
    local base = vim.fs.basename(c):lower()
    if base:match("^python[%d%.]*$") or base:match("^python[%d%.]*%.exe$") then
      return { c, "-m", "wb.cli" }
    end
    return { c }
  end
  return vim.deepcopy(c or M.defaults.cmd)
end

return M
