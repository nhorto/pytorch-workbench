-- Transport: the one place that knows how a request reaches the wb engine.
--
-- Everything else in the plugin builds a request and gets a response back:
--
--   request  = { cmd  = "inspect" | "set" | "add" | "remove" | "rename" | "move",
--                args = { ... },        -- the command's own arguments, e.g. { "conv2.out_channels", "64" }
--                code = "<buffer text>",
--                file = "/abs/path/model.py",
--                json = true }          -- false: the human-readable text (only `inspect` uses it)
--   response = { ok = true,  data = <decoded JSON> }   -- json = true
--            | { ok = true,  text = "<stdout>" }       -- json = false
--            | { ok = false, error = "<one line>" }
--
-- run(request, callback) never blocks; the callback runs on the main loop.
--
-- Two built-in transports, picked by config.options.transport:
--   "auto" (default)  a running `wb serve` for the buffer's file (found through its
--                     .wb/server.json, see transport_server.lua), else the CLI below
--   "server"          only the server; an error if there is none
--   "cli"             spawn `wb <cmd> --stdin -f <file> --json` per request (imports torch each time)
-- or any table with the same run(request, callback), installed with
-- require("wb.transport").use(t) or setup({ transport = t }).
-- Requests also carry modified = <buffer has unsaved changes> and buf = <bufnr>; responses
-- may say via = "server" | "cli". The server's pushed {"type":"model", code, version}
-- messages are not requests; they go to require("wb").on_remote_model(...) and from there,
-- when the buffer has no unsaved changes, to receive_model(), which applies them through
-- the same minimal-hunk apply as :Wb edits.
local config = require("wb.config")

local M = {}

local function last_line(s)
  local last
  for line in (s or ""):gmatch("[^\n]+") do
    if line:match("%S") then
      last = vim.trim(line)
    end
  end
  return last
end

--- Turn a finished process into a response.
function M.decode(out, req)
  local stdout = out.stdout or ""
  if req.json == false then
    if stdout:match("%S") then
      return { ok = true, text = stdout, code = out.code }
    end
  else
    local ok, data = pcall(vim.json.decode, stdout, { luanil = { object = true, array = true } })
    if ok and type(data) == "table" then
      if type(data.error) == "string" then -- {"error": "..."}: the CLI refused (exit 2)
        return { ok = false, error = data.error, code = out.code }
      end
      return { ok = true, data = data, code = out.code }
    end
  end
  local err = last_line(out.stderr) or last_line(stdout)
  if not err then
    err = ("exited with code %s and no output"):format(tostring(out.code))
  end
  return { ok = false, error = err, code = out.code }
end

--- argv for a request (exposed for tests and :Wb debugging).
function M.argv(req)
  local argv = config.command()
  table.insert(argv, req.cmd)
  vim.list_extend(argv, req.args or {})
  vim.list_extend(argv, { "--stdin", "-f", req.file })
  if req.json ~= false then
    table.insert(argv, "--json")
  end
  local o = config.options
  if o.input then
    vim.list_extend(argv, { "--input", tostring(o.input) })
  end
  if o.class then
    vim.list_extend(argv, { "--class", o.class })
  end
  return argv
end

M.cli = {}

function M.cli.run(req, cb)
  local argv = M.argv(req)
  local dir = vim.fs.dirname(req.file)
  local opts = {
    stdin = req.code,
    text = true,
    cwd = (dir and vim.fn.isdirectory(dir) == 1) and dir or nil,
    env = { NO_COLOR = "1", PYTHONIOENCODING = "utf-8" },
  }
  local ok, handle = pcall(vim.system, argv, opts, function(out)
    vim.schedule(function()
      cb(M.decode(out, req))
    end)
  end)
  if not ok then
    local msg = tostring(handle):gsub("^.-:%d+: ", "")
    vim.schedule(function()
      cb({ ok = false, error = ("could not start %s: %s (set cmd in require('wb').setup)"):format(argv[1], msg) })
    end)
    return nil
  end
  return handle
end

local current

--- Install a transport (a table with run(req, cb)); nil goes back to config.options.transport.
function M.use(t)
  current = t
end

--- The transport setting in effect: a table, or "auto" | "server" | "cli".
function M.mode()
  local t = current or config.options.transport
  if t == nil then
    return "auto"
  end
  return t
end

function M.run(req, cb)
  local t = M.mode()
  if type(t) == "table" then
    return t.run(req, cb)
  elseif t == "cli" then
    return M.cli.run(req, function(res)
      res.via = "cli"
      cb(res)
    end)
  end
  -- "auto": a running `wb serve` for the file if there is one, else the CLI. "server": only the server.
  return require("wb.transport_server").run(req, cb, { fallback = t ~= "server" })
end

return M
