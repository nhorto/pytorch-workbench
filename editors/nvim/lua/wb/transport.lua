-- Transport: the one place that knows how a request reaches the wb engine.
--
-- Everything else in the plugin builds a request and gets a response back:
--
--   request  = { cmd  = "inspect" | "set" | "add" | "remove" | "rename",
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
-- Today the only transport spawns the `wb` CLI with --stdin. The step-4 server will offer
-- a long-lived process (no torch import per call). A server transport is a table with the
-- same run(request, callback) that sends the request over HTTP/WebSocket instead, installed
-- with require("wb.transport").use(t) or setup({ transport = t }). The server's pushed
-- {"type":"model", code, version} messages are not requests; they go to
-- require("wb").receive_model{ file = ..., code = ..., version = ... }, which applies them to
-- the open buffer through the same minimal-hunk apply as :Wb edits.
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

--- Install a transport (a table with run(req, cb)); nil goes back to the CLI.
function M.use(t)
  current = t
end

function M.run(req, cb)
  local t = current or config.options.transport or M.cli
  return t.run(req, cb)
end

return M
