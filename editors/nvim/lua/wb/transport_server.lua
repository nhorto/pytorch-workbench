-- Server transport: talk to a running `wb serve` for the buffer's file instead of spawning the CLI.
--
-- Discovery: `wb serve` writes <dir>/.wb/server.json = { url, pid, token, file, started } while it
-- runs. A server is used when that file exists, its pid is alive, its `file` is this buffer's
-- file and GET /api/model answers for the same file. Anything else is stale and ignored, and the
-- request goes to the CLI (transport = "auto") or fails (transport = "server").
--
-- Requests (same request/response shapes as transport.lua, all async, via curl + vim.system):
--   inspect        unmodified buffer: GET /api/model (torch is already warm in the server);
--                  modified, different code or editor model options: POST /api/describe {code}
--   inspect text   POST /api/describe {code, text = true}
--   set/add/...    POST /api/edit {op, ..., dry_run = true, code = <buffer>}: the server never
--                  writes the file; the plugin applies the result as hunks and the user saves.
--
-- Live sync: one `curl -N <url>/api/events` (Server-Sent Events) per server. Its `model` messages
-- go to require("wb").on_remote_model(...), which decides what to do with the open buffer.
-- The token (if any) is passed in a header file in Neovim's private temp dir, not on argv.
local M = {}

local config = require("wb.config")
local uv = vim.uv or vim.loop
local is_win = vim.fn.has("win32") == 1

M.servers = {} -- discovery path -> server record
M.check_timeout = 3 -- seconds for the liveness check
M.request_timeout = 120 -- seconds for describe/edit (a big model can take a while)
M.recheck_ms = 5000 -- how long a dead server stays dead before its file is looked at again

local function norm(path)
  local p = vim.fs.normalize(vim.fn.fnamemodify(path, ":p"))
  return is_win and p:lower() or p
end

local function same_file(a, b)
  return type(a) == "string" and type(b) == "string" and norm(a) == norm(b)
end

local function now()
  return uv.now()
end

--- <dir of file>/.wb/server.json
function M.discovery_path(file)
  return vim.fs.joinpath(vim.fs.dirname(vim.fs.normalize(file)), ".wb", "server.json")
end

local function read_json(path)
  local fd = uv.fs_open(path, "r", 384)
  if not fd then
    return nil
  end
  local stat = uv.fs_fstat(fd)
  local data = stat and uv.fs_read(fd, stat.size, 0)
  uv.fs_close(fd)
  if not data then
    return nil
  end
  local ok, info = pcall(vim.json.decode, data, { luanil = { object = true, array = true } })
  return ok and type(info) == "table" and info or nil
end

function M.pid_alive(pid)
  if type(pid) ~= "number" or pid <= 0 then
    return false
  end
  local ok, res = pcall(uv.kill, pid, 0)
  return ok and res == 0
end

-- curl ------------------------------------------------------------------------------------

M.curl = is_win and "curl.exe" or "curl"

local function base_args(rec)
  local args = { M.curl, "-sS", "--noproxy", "*" }
  if rec.header_file then
    vim.list_extend(args, { "-H", "@" .. rec.header_file })
  end
  return args
end

local function header_file(token)
  if type(token) ~= "string" or token == "" then
    return nil
  end
  local path = vim.fn.tempname() -- inside Neovim's per-user temp dir (mode 0700)
  local fd = uv.fs_open(path, "w", 384) -- 0600
  if not fd then
    return nil
  end
  uv.fs_write(fd, "X-WB-Token: " .. token .. "\n", 0)
  uv.fs_close(fd)
  return path
end

local function decode(body)
  if not body or not body:match("%S") then
    return nil
  end
  local ok, data = pcall(vim.json.decode, body, { luanil = { object = true, array = true } })
  return ok and type(data) == "table" and data or nil
end

local function error_text(data, status)
  if type(data) == "table" then
    if type(data.error) == "string" then
      return data.error
    end
    if type(data.detail) == "string" then
      return data.detail
    end
    if type(data.detail) == "table" and type(data.detail[1]) == "table" then
      local d = data.detail[1]
      return table.concat(vim.tbl_map(tostring, d.loc or {}), ".") .. ": " .. tostring(d.msg)
    end
  end
  return ("server answered HTTP %s"):format(tostring(status))
end

--- One HTTP request. cb(res) on the main loop with
---   res = { status = <int>, data = <decoded JSON or nil> }   -- the server answered
---       | { failed = "<curl error>" }                         -- no answer (connection refused, ...)
function M.http(rec, method, path, body, cb, timeout)
  local args = base_args(rec)
  vim.list_extend(args, { "-X", method, "--max-time", tostring(timeout or M.request_timeout),
    "-w", "\n%{http_code}" })
  local opts = { text = true }
  if body ~= nil then
    vim.list_extend(args, { "-H", "Content-Type: application/json", "--data-binary", "@-" })
    opts.stdin = vim.json.encode(body)
  end
  table.insert(args, rec.url .. path)
  local ok, err = pcall(vim.system, args, opts, function(out)
    vim.schedule(function()
      local text, status = (out.stdout or ""):match("^(.*)\n(%d%d%d)$")
      status = tonumber(status)
      if out.code ~= 0 or not status or status == 0 then
        local msg = vim.trim(out.stderr or "")
        return cb({ failed = msg ~= "" and msg or ("curl exited with code " .. tostring(out.code)) })
      end
      cb({ status = status, data = decode(text) })
    end)
  end)
  if not ok then
    vim.schedule(function()
      cb({ failed = "could not start curl: " .. tostring(err) })
    end)
  end
end

-- discovery -------------------------------------------------------------------------------

local function stop_stream(rec)
  rec.closing = true
  if rec.stream then
    pcall(function()
      rec.stream:kill(15)
    end)
    rec.stream = nil
  end
end

local function forget(rec)
  stop_stream(rec)
  if rec.header_file then
    pcall(uv.fs_unlink, rec.header_file)
    rec.header_file = nil
  end
end

--- Mark a server unusable (it stopped answering). Requests go to the CLI until its
--- discovery file changes or recheck_ms passes.
function M.mark_dead(rec, why)
  if rec.state == "dead" then
    return
  end
  rec.state, rec.checked, rec.why = "dead", now(), why
  forget(rec)
  M.notify_waiters(rec)
end

function M.notify_waiters(rec)
  local waiters = rec.waiters or {}
  rec.waiters = {}
  for _, w in ipairs(waiters) do
    w(rec.state == "live" and rec or nil)
  end
end

--- Find the live server for `file`. cb(rec | nil). Never blocks: the liveness check is an
--- async HTTP request; a missing discovery file answers right away.
function M.discover(file, cb)
  local path = M.discovery_path(file)
  local info = read_json(path)
  local rec = M.servers[path]
  if not info or type(info.url) ~= "string" or not same_file(info.file, file) then
    if rec then
      M.mark_dead(rec, "no discovery file")
      M.servers[path] = nil
    end
    return cb(nil)
  end
  local id = tostring(info.pid) .. "|" .. tostring(info.started)
  if rec and rec.id == id then
    if rec.state == "live" then
      return cb(rec)
    elseif rec.state == "checking" then
      table.insert(rec.waiters, cb)
      return
    elseif now() - (rec.checked or 0) < M.recheck_ms then
      return cb(nil)
    end
  end
  local waiters = { cb }
  if rec then
    forget(rec)
    if rec.state == "checking" then -- the file changed while it was being checked: wait for the new one
      vim.list_extend(waiters, rec.waiters)
      rec.waiters = {}
    end
  end
  rec = {
    id = id,
    path = path,
    file = file,
    info = info,
    url = (info.url:gsub("/+$", "")),
    state = "checking",
    waiters = waiters,
  }
  M.servers[path] = rec
  if not M.pid_alive(info.pid) then
    rec.state, rec.checked, rec.why = "dead", now(), "stale discovery file (pid " .. tostring(info.pid) .. " is gone)"
    return M.notify_waiters(rec)
  end
  rec.header_file = header_file(info.token)
  M.http(rec, "GET", "/api/model", nil, function(res)
    if M.servers[path] ~= rec or rec.state ~= "checking" then
      return
    end
    if res.status == 200 and res.data and same_file(res.data.file, file) then
      rec.state, rec.checked, rec.code, rec.version = "live", now(), res.data.code, res.data.version
      M.subscribe(rec)
    else
      rec.state, rec.checked = "dead", now()
      rec.why = res.failed or "the server does not answer for this file"
      forget(rec)
    end
    M.notify_waiters(rec)
  end, M.check_timeout)
end

-- live sync (SSE) ---------------------------------------------------------------------------

--- Parse one SSE block ("event: x\ndata: {...}"). Returns { event = name, data = table } or nil.
function M.parse_event(block)
  local name, data = nil, {}
  for line in (block .. "\n"):gmatch("(.-)\n") do
    if line:sub(1, 1) ~= ":" then
      local field, value = line:match("^([^:]*):?%s?(.*)$")
      if field == "event" then
        name = value
      elseif field == "data" then
        table.insert(data, value)
      end
    end
  end
  if #data == 0 then
    return nil
  end
  local decoded = decode(table.concat(data, "\n"))
  if not decoded then
    return nil
  end
  return { event = name or decoded.type or "message", data = decoded }
end

function M.on_event(rec, ev)
  local d = ev.data
  if ev.event == "hello" then
    rec.hello = true
    rec.code, rec.version = d.model and d.model.code, d.version
  elseif ev.event == "model" then
    rec.code, rec.version = d.code, d.version
    require("wb").on_remote_model({
      file = rec.info.file,
      code = d.code,
      version = d.version,
      source = d.source,
      changed_lines = d.changed_lines,
    })
  end
  if M.on_message then -- for tests and :Wb debugging
    M.on_message(rec, ev)
  end
end

--- Start the event stream for a live server (once).
function M.subscribe(rec)
  if rec.stream then
    return
  end
  rec.closing = false
  local pending = ""
  local args = base_args(rec)
  vim.list_extend(args, { "-N", "--fail", "-H", "Accept: text/event-stream", rec.url .. "/api/events" })
  local ok, handle
  ok, handle = pcall(vim.system, args, {
    text = true,
    stdout = function(_, chunk)
      if not chunk then
        return
      end
      pending = (pending .. chunk):gsub("\r\n", "\n")
      while true do
        local i = pending:find("\n\n", 1, true)
        if not i then
          break
        end
        local block = pending:sub(1, i - 1)
        pending = pending:sub(i + 2)
        vim.schedule(function()
          local ev = M.parse_event(block)
          if ev and rec.stream and not rec.closing then
            M.on_event(rec, ev)
          end
        end)
      end
    end,
  }, function(out)
    vim.schedule(function()
      if rec.closing or rec.stream ~= handle then
        return
      end
      rec.stream = nil
      -- The server went away (or refused the stream): fall back to the CLI from now on.
      M.mark_dead(rec, "event stream ended (curl exit " .. tostring(out.code) .. ")")
    end)
  end)
  if ok then
    rec.stream = handle
  else
    M.mark_dead(rec, "could not start curl: " .. tostring(handle))
  end
end

--- Stop following the server for `file` (its last buffer was wiped).
function M.release(file)
  local path = M.discovery_path(file)
  local rec = M.servers[path]
  if rec and same_file(rec.info.file, file) then
    forget(rec)
    M.servers[path] = nil
  end
end

--- Stop every stream (VimLeavePre).
function M.shutdown()
  for path, rec in pairs(M.servers) do
    forget(rec)
    M.servers[path] = nil
  end
end

-- requests --------------------------------------------------------------------------------

local function split_option(args, i)
  local a = args[i]
  local name, value = a:match("^(%-%-[%w-]+)=(.*)$")
  if name then
    return name, value, i + 1
  end
  return a, args[i + 1], i + 2
end

--- The POST /api/edit body for a CLI-style edit request, or nil if the arguments don't map
--- cleanly (then the CLI handles it and gives its usual message).
function M.edit_body(cmd, args)
  args = args or {}
  if cmd == "set" then
    local layer, param = (args[1] or ""):match("^(.+)%.([^.]+)$")
    if not layer or #args ~= 2 then
      return nil
    end
    return { op = "set", path = layer, param = param, value = args[2] }
  elseif cmd == "remove" and #args == 1 then
    return { op = "remove", path = args[1] }
  elseif cmd == "rename" and #args == 2 then
    return { op = "rename", path = args[1], new_name = args[2] }
  elseif cmd == "add" or cmd == "move" then
    local body = cmd == "add" and { op = "add", type = args[1], args = vim.empty_dict() } or { op = "move", path = args[1] }
    local i = 2
    while i <= #args do
      local name, value
      name, value, i = split_option(args, i)
      if value == nil then
        return nil
      end
      if name == "--after" then
        body.after = value
      elseif name == "--name" and cmd == "add" then
        body.name = value
      elseif name == "--arg" and cmd == "add" then
        local k, v = value:match("^([^=]*)=(.*)$")
        if not k then
          return nil
        end
        body.args[vim.trim(k)] = vim.trim(v)
      else
        return nil
      end
    end
    if not args[1] or not body.after then
      return nil
    end
    return body
  end
  return nil
end

local function normalize_code(code)
  return require("wb.apply").normalize(code)
end

--- A response in the transport's shape from a server answer.
local function response(res, rec, text)
  if res.status ~= 200 or not res.data then
    return { ok = false, error = error_text(res.data, res.status), via = "server", url = rec.url }
  end
  local d = res.data
  if text then
    return { ok = true, text = d.text or "", via = "server", url = rec.url }
  end
  if d.class == nil and type(d.error) == "table" and d.layers and #d.layers == 0 and d.forward and #d.forward == 0 then
    -- describe() itself failed (as the CLI's {"error": "..."}): one diagnostic, no shapes.
    return { ok = false, error = tostring(d.error.message), via = "server", url = rec.url }
  end
  return { ok = true, data = d, via = "server", url = rec.url }
end

--- Send `req` to a live server. cb(res) with res.failed set if the server did not answer.
function M.call(rec, req, cb)
  local options = config.options
  local function post(path, body, text)
    body.class_name = options.class or nil
    body.input = options.input and tostring(options.input) or nil
    M.http(rec, "POST", path, body, function(res)
      if res.failed then
        return cb({ failed = res.failed })
      end
      cb(response(res, rec, text))
    end)
  end
  if req.cmd == "inspect" then
    if req.json == false then
      return post("/api/describe", { code = req.code, text = true }, true)
    end
    if req.modified == false and not options.input and not options.class then
      return M.http(rec, "GET", "/api/model", nil, function(res)
        if res.failed then
          return cb({ failed = res.failed })
        end
        if res.status == 200 and res.data and normalize_code(res.data.code) == normalize_code(req.code) then
          return cb(response(res, rec))
        end
        post("/api/describe", { code = req.code }) -- the file on disk is not the buffer's text
      end)
    end
    return post("/api/describe", { code = req.code })
  end
  local body = M.edit_body(req.cmd, req.args)
  if not body then
    return cb({ unsupported = true })
  end
  body.dry_run = true
  body.code = req.code
  post("/api/edit", body)
end

--- run(req, cb) for transport = "auto" (fallback = true) or "server" (fallback = false).
function M.run(req, cb, opts)
  local fallback = not opts or opts.fallback ~= false
  local cli = require("wb.transport").cli
  local function to_cli(why)
    if fallback then
      return cli.run(req, function(res)
        res.via = "cli"
        cb(res)
      end)
    end
    cb({ ok = false, error = why or ("no wb serve found for " .. req.file), via = "server" })
  end
  M.discover(req.file, function(rec)
    if not rec then
      return to_cli()
    end
    M.call(rec, req, function(res)
      if res.failed then
        M.mark_dead(rec, res.failed)
        return to_cli("wb serve stopped answering: " .. res.failed)
      elseif res.unsupported then
        return to_cli("unsupported request for the server: " .. req.cmd)
      end
      cb(res)
    end)
  end)
end

--- One line for :Wb server.
function M.describe_status(file)
  local rec = M.servers[M.discovery_path(file)]
  if rec and rec.state == "live" then
    return ("wb: connected to %s (live sync %s)"):format(rec.url, rec.stream and "on" or "off"), rec
  end
  local why = rec and rec.why and (" — " .. rec.why) or ""
  return "wb: using the CLI (no live wb serve for " .. vim.fs.basename(file) .. why .. ")", nil
end

return M
