-- Headless tests for the wb plugin. Run with tests/run.sh or tests/run.ps1.
local M = {}

local here = vim.fs.dirname(vim.fs.normalize(debug.getinfo(1, "S").source:sub(2)))
local repo = vim.fs.dirname(vim.fs.dirname(vim.fs.dirname(here)))
local fixture = repo .. "/tests/fixtures/model.py"
local is_win = vim.fn.has("win32") == 1
local WB_CMD = vim.env.WB_CMD or (is_win and "wb.exe" or "wb")
local engine_timeout = is_win and 180000 or 60000

local wb, apply, render, config
local tests = {}
local notes = {}
local tmpdir = vim.fn.tempname()
vim.fn.mkdir(tmpdir, "p")

local function test(name, fn)
  table.insert(tests, { name = name, fn = fn })
end

local function eq(got, want, msg)
  if not vim.deep_equal(got, want) then
    error(("%s\n  expected: %s\n       got: %s"):format(msg or "not equal", vim.inspect(want), vim.inspect(got)), 2)
  end
end

local function ok(cond, msg)
  if not cond then
    error(msg or "assertion failed", 2)
  end
end

local function wait(cond, what, ms)
  if not vim.wait(ms or engine_timeout, cond, 20) then
    error("timed out waiting for " .. (what or "condition"), 2)
  end
end

local function read(path)
  return vim.fn.readfile(path)
end

--- Open a copy of `lines` as a Python file in the current window.
local function open(lines, name)
  local path = tmpdir .. "/" .. (name or "model.py")
  vim.fn.writefile(lines, path)
  vim.cmd("silent! %bwipeout!")
  vim.cmd("edit " .. vim.fn.fnameescape(path))
  local buf = vim.api.nvim_get_current_buf()
  eq(vim.bo[buf].filetype, "python", "filetype")
  return buf, path
end

local function lines(buf)
  return vim.api.nvim_buf_get_lines(buf, 0, -1, false)
end

local function inspect(buf)
  local done = false
  ok(wb.refresh(buf, { force = true, on_done = function()
    done = true
  end }), "refresh did not start")
  wait(function()
    return done
  end, "inspect")
  return wb.state(buf)
end

local function edit(buf, cmd, args)
  local result
  wb.edit(buf, cmd, args, function(success, d)
    result = { ok = success, data = d }
  end)
  wait(function()
    return result ~= nil
  end, "edit " .. cmd)
  return result
end

local function vtext(buf)
  local out = {}
  for _, m in ipairs(vim.api.nvim_buf_get_extmarks(buf, render.ns_vt, 0, -1, { details = true })) do
    local vt = m[4].virt_text
    out[m[2] + 1] = { vt[#vt][1], vt[#vt][2] }
  end
  return out
end

local function notified(pattern, level)
  for _, n in ipairs(notes) do
    if n.msg:find(pattern, 1, true) and (level == nil or n.level == level) then
      return n
    end
  end
end

local function undo(buf)
  vim.api.nvim_buf_call(buf, function()
    vim.cmd("silent undo")
  end)
end

local function seq(buf)
  return vim.api.nvim_buf_call(buf, function()
    return vim.fn.undotree().seq_last
  end)
end

-- ------------------------------------------------------------------------------- tests

test("shape and count formatting", function()
  eq(render.shape({ 32, 12, 12 }), "[32, 12, 12]")
  eq(render.shape({}), "[]")
  eq(render.shape({ { 4, 8 }, { 8 } }), "([4, 8], [8])")
  eq(render.shape(nil), "?")
  eq(render.count(11530), "11,530")
  eq(render.count(160), "160")
  eq(render.count(1234567), "1,234,567")
  eq(render.comment_shape("x = f(x)  # [32, 6, 6]"), "[32,6,6]")
  eq(render.comment_shape("x = f(x)"), nil)
end)

test("apply_code: minimal hunks, exact result, one undo step", function()
  local old = { "a", "b", "c", "d", "e", "f" }
  local buf = open(old, "plain.py")
  local new = { "top", "a", "B", "c", "e", "f", "g", "h" }
  local before = seq(buf)
  local ranges = apply.apply_code(buf, table.concat(new, "\n") .. "\n")
  eq(lines(buf), new, "buffer after apply")
  eq(seq(buf), before + 1, "undo entries added")
  eq(ranges, { { 1, 1 }, { 3, 3 }, { 7, 8 } }, "changed ranges")
  undo(buf)
  eq(lines(buf), old, "after u")
  -- no change: no undo entry
  local s = seq(buf)
  eq(apply.apply_code(buf, table.concat(old, "\n") .. "\n"), {})
  eq(seq(buf), s)
end)

test("apply_code does not join the user's last change", function()
  local buf = open({ "one", "two", "three" }, "plain.py")
  vim.api.nvim_buf_set_lines(buf, 0, 1, false, { "ONE" }) -- the user's change
  apply.apply_code(buf, "ONE\ntwo\n3\nfour\n")
  eq(lines(buf), { "ONE", "two", "3", "four" })
  undo(buf)
  eq(lines(buf), { "ONE", "two", "three" }, "first u undoes only the apply")
  undo(buf)
  eq(lines(buf), { "one", "two", "three" }, "second u undoes the user's change")
end)

test(":Wb set applies the CLI's code as one undo step; marks and cursor stay", function()
  local buf = open(read(fixture))
  local orig = lines(buf)
  vim.api.nvim_buf_set_mark(buf, "a", 20, 4, {})
  vim.api.nvim_win_set_cursor(0, { 21, 8 })
  inspect(buf)
  local before = seq(buf)
  local r = edit(buf, "set", { "conv2.out_channels", "64" })
  ok(r.ok, "edit failed")
  eq(lines(buf), apply.split(r.data.code), "buffer equals the CLI's code")
  ok(lines(buf)[10]:find("nn.Conv2d(16, 64", 1, true), "conv2 changed")
  ok(lines(buf)[12]:find("64 * 6 * 6", 1, true), "fc1 rippled")
  eq(seq(buf), before + 1, "one undo entry")
  eq(vim.api.nvim_buf_get_mark(buf, "a"), { 20, 4 }, "mark a")
  eq(vim.api.nvim_win_get_cursor(0), { 21, 8 }, "cursor")
  eq(vim.bo[buf].modified, true)
  eq(read(vim.api.nvim_buf_get_name(buf)), orig, "file on disk untouched")
  ok(notified("wb: conv2.out_channels: 32 → 64; ripple fc1.in_features: 32 * 6 * 6 → 64 * 6 * 6; "
    .. "3 shape comments updated", vim.log.levels.INFO), "one-line notes")
  ok(#vim.api.nvim_buf_get_extmarks(buf, apply.ns_flash, 0, -1, {}) > 0, "changed lines flashed")
  -- out-of-date hints on replaced lines are gone, not pushed onto the next line
  local vt = vtext(buf)
  eq(vt[10], nil, "line 10 hint")
  eq(vt[11], { "[1152] → [1152]  0 params", "WbLayer" }, "line 11 hint")
  eq(vt[12], nil, "line 12 hint")
  eq(vt[13], nil, "blank line 13")
  eq(#vim.api.nvim_buf_get_extmarks(buf, render.ns_vt, { 10, 0 }, { 10, -1 }, {}), 1, "one mark on line 11")
  undo(buf)
  eq(lines(buf), orig, "u restores the original exactly")
end)

test(":Wb add inserts lines, one undo step", function()
  local buf = open(read(fixture))
  local orig = lines(buf)
  local r = edit(buf, "add", { "BatchNorm2d", "--after", "conv1" })
  ok(r.ok, "edit failed")
  eq(lines(buf), apply.split(r.data.code))
  eq(#lines(buf), #orig + 1, "one layer line added")
  eq(lines(buf)[10], "        self.bn1 = nn.BatchNorm2d(16)")
  ok(lines(buf)[16]:find("self.bn1(self.conv1(x))", 1, true), "forward call wrapped")
  undo(buf)
  eq(lines(buf), orig)
end)

test("virtual text on the right lines for the example model", function()
  local buf = open(read(fixture))
  local st = inspect(buf)
  eq(st.status, "ok")
  eq(vtext(buf), {
    [9] = { "[1, 28, 28] → [16, 28, 28]  160 params", "WbLayer" },
    [10] = { "[16, 14, 14] → [32, 12, 12]  4,640 params", "WbLayer" },
    [11] = { "[1152] → [1152]  0 params", "WbLayer" },
    [12] = { "[1152] → [10]  11,530 params", "WbLayer" },
    [20] = { "→ [1152]", "WbShape" }, -- no comment on this line
    [22] = { "→ [10]", "WbShape" },
  })
  eq(vim.diagnostic.get(buf, { namespace = render.ns }), {})
  -- aligned: forward shapes start where the "# [..]" comments do, layer hints one column apart
  local function col(l)
    local m = vim.api.nvim_buf_get_extmarks(buf, render.ns_vt, { l - 1, 0 }, { l - 1, -1 }, { details = true })[1]
    return #lines(buf)[l] + 1 + #m[4].virt_text[1][1]
  end
  local hash = lines(buf)[15]:find("#", 1, true) - 1
  eq(col(20), hash, "forward shape column")
  eq(col(22), hash, "forward shape column")
  eq(col(9), col(12), "layer hint column")
end)

test("virtual text for every forward line without a correct comment", function()
  local src = read(fixture)
  for i, l in ipairs(src) do
    src[i] = l:gsub("%s*#%s*%[.*$", "")
  end
  src[17] = src[17] .. "  # [99, 1, 1]" -- a stale comment
  local buf = open(src)
  inspect(buf)
  local vt = vtext(buf)
  for l = 15, 22 do
    ok(vt[l], "no virtual text on line " .. l)
  end
  eq(vt[17], { "→ [32, 12, 12]", "WbShapeStale" })
  eq(vt[19], { "→ [1152]", "WbShape" })
end)

test("diagnostic for a broken model (fc1 in_features = 100)", function()
  local src = read(fixture)
  src[12] = src[12]:gsub("32 %* 6 %* 6", "100")
  local buf = open(src)
  local st = inspect(buf)
  eq(st.status, "error")
  local diags = vim.diagnostic.get(buf, { namespace = render.ns })
  local by_line = {}
  for _, dg in ipairs(diags) do
    by_line[dg.lnum + 1] = dg
    eq(dg.severity, vim.diagnostic.severity.ERROR)
    eq(dg.source, "wb")
  end
  ok(by_line[21], "diagnostic at the call line 21")
  ok(by_line[12], "diagnostic at the definition line 12")
  ok(by_line[21].message:find("fc1.in_features is 100 but its input has 1152", 1, true), by_line[21].message)
  ok(by_line[12].message:find(":Wb set fc1.in_features 1152", 1, true), by_line[12].message)
  eq(#diags, 2)
end)

test("stale results are dropped (changedtick)", function()
  local buf = open(read(fixture))
  local done = false
  wb.refresh(buf, { on_done = function()
    done = true
  end })
  vim.api.nvim_buf_set_lines(buf, 0, 0, false, { "# typed while wb was running" })
  wait(function()
    return done
  end, "inspect")
  local st = wb.state(buf)
  eq(st.dropped, 1, "dropped")
  eq(st.last, nil, "no result kept")
  eq(vtext(buf), {}, "nothing drawn")
  inspect(buf)
  ok(vtext(buf)[23], "drawn after a fresh run (line numbers shifted by one)")
end)

test("one job per buffer; debounced TextChanged runs once", function()
  local buf = open(read(fixture))
  config.options.auto = true
  config.options.debounce_ms = 50
  local ok_, err = pcall(function()
    local st = wb.state(buf)
    for i = 1, 3 do
      vim.api.nvim_buf_set_lines(buf, 0, 0, false, { "# edit " .. i })
      vim.api.nvim_exec_autocmds("TextChanged", { buffer = buf })
    end
    wait(function()
      return st.runs >= 1 and not st.busy and st.tick == vim.api.nvim_buf_get_changedtick(buf)
    end, "auto inspect")
    eq(st.runs, 1, "three quick changes, one run")
    local dropped = st.dropped
    wb.refresh(buf, { force = true })
    vim.api.nvim_buf_set_lines(buf, 0, 0, false, { "# typed while busy" })
    wb.refresh(buf, { force = true })
    eq(st.runs, 2, "second call while busy only marks pending")
    eq(st.pending, true)
    wait(function()
      return not st.busy and st.tick == vim.api.nvim_buf_get_changedtick(buf)
    end, "pending run")
    eq(st.runs, 3, "the pending run happened after the first finished")
    eq(st.dropped, dropped + 1, "the first (stale) result was dropped")
    ok(vtext(buf)[26], "drawn for the current text")
  end)
  config.options.auto = false
  wait(function()
    return not wb.state(buf).busy
  end, "idle")
  if not ok_ then
    error(err, 0)
  end
end)

test("auto: opening a model file (BufEnter) draws shapes", function()
  config.options.auto = true
  local good, err = pcall(function()
    local buf = open(read(fixture))
    wait(function()
      return vtext(buf)[22] ~= nil
    end, "shapes after BufEnter")
    eq(wb.state(buf).runs, 1)
    eq(wb.status(buf), "wb: [10] 16,330 params")
  end)
  config.options.auto = false
  wait(function()
    return not wb.state(0).busy
  end, "idle")
  if not good then
    error(err, 0)
  end
end)

test("loading message shown once", function()
  local n = 0
  for _, x in ipairs(notes) do
    if x.msg:find("wb: loading", 1, true) then
      n = n + 1
    end
  end
  eq(n, 1)
end)

test("command completion from the last inspect result", function()
  local buf = open(read(fixture))
  inspect(buf)
  local c = function(s)
    return vim.fn.getcompletion(s, "cmdline")
  end
  ok(vim.tbl_contains(c("Wb "), "set") and vim.tbl_contains(c("Wb "), "layer"), "subcommands")
  eq(c("Wb re"), { "remove", "rename", "refresh" })
  eq(c("Wb set conv2.o"), { "conv2.out_channels" })
  ok(vim.tbl_contains(c("Wb set conv1."), "conv1.stride"), "unset parameters too")
  ok(not vim.tbl_contains(c("Wb set conv1."), "conv1.device"), "no device")
  eq(c("Wb set conv2.out_channels "), { "32" })
  eq(c("Wb set fc1.in_features "), { "32 * 6 * 6" })
  eq(c("Wb set conv1.stride "), { "1" })
  eq(c("Wb remove "), { "conv1", "conv2", "dropout", "fc1" })
  eq(c("Wb rename f"), { "fc1" })
  eq(c("Wb add BatchN"), { "BatchNorm1d", "BatchNorm2d", "BatchNorm3d" })
  eq(c("Wb add BatchNorm2d --after c"), { "conv1", "conv2" })
  eq(c("Wb add BatchNorm2d -"), { "--after", "--name", "--arg" })
  eq(c("Wb add Linear --arg b"), { "bias=" })
end)

test("CLI errors become notifications, not crashes", function()
  local buf = open(read(fixture))
  local orig = lines(buf)
  vim.cmd("Wb remove nope")
  wait(function()
    return notified("no layer 'nope'", vim.log.levels.ERROR)
  end, "error notification")
  eq(lines(buf), orig)

  local saved = config.options.cmd
  config.options.cmd = { tmpdir .. "/no-such-wb" }
  local r = edit(buf, "remove", { "dropout" })
  eq(r.ok, false)
  ok(notified("could not start", vim.log.levels.ERROR), "missing executable")

  config.options.cmd = is_win
    and { "cmd.exe", "/d", "/c", "echo", "Traceback:", "boom", "1>&2", "&", "exit", "/b", "3" }
    or { "sh", "-c", "echo 'Traceback: boom' >&2; exit 3", "sh" }
  r = edit(buf, "remove", { "dropout" })
  config.options.cmd = saved
  eq(r.ok, false)
  ok(notified("wb remove: Traceback: boom", vim.log.levels.ERROR), "non-JSON output")
  eq(lines(buf), orig)
end)

test("syntax error during inspect: a diagnostic, no notification", function()
  local src = read(fixture)
  src[10] = "        self.conv2 = nn.Conv2d(16, 32, kernel_size=3"
  local buf = open(src)
  local before = #notes
  local st = inspect(buf)
  eq(st.status, "error")
  local diags = vim.diagnostic.get(buf, { namespace = render.ns })
  eq(#diags, 1)
  ok(diags[1].message:find("syntax error", 1, true), diags[1].message)
  for i = before + 1, #notes do
    ok(notes[i].level ~= vim.log.levels.ERROR, "unexpected error notification: " .. notes[i].msg)
  end
end)

test(":Wb layer float, and changing an argument from it", function()
  local buf = open(read(fixture))
  inspect(buf)
  vim.api.nvim_win_set_cursor(0, { 17, 0 }) -- forward line calling self.conv2
  local f = require("wb.layer").open(buf)
  ok(f, "float opened")
  local fl = vim.api.nvim_buf_get_lines(f.buf, 0, -1, false)
  eq(fl[1], " conv2  Conv2d")
  eq(fl[2], " in      [16, 14, 14]")
  eq(fl[3], " out     [32, 12, 12]")
  eq(fl[4], " params  4,640")
  local row
  for i, it in pairs(f.rows) do
    if it.name == "out_channels" then
      row = i
    end
  end
  ok(row, "out_channels row")
  eq(fl[row], " out_channels = 32")
  local prompt
  local saved = vim.ui.input
  vim.ui.input = function(opts, cb)
    prompt = opts
    cb("64")
  end
  vim.api.nvim_win_set_cursor(f.win, { row, 0 })
  f.change()
  vim.ui.input = saved
  ok(not vim.api.nvim_win_is_valid(f.win), "float closed")
  eq(prompt.prompt, "conv2.out_channels = ")
  eq(prompt.default, "32")
  wait(function()
    return lines(buf)[10]:find("64", 1, true) ~= nil
  end, "edit from the float")
  ok(lines(buf)[12]:find("64 * 6 * 6", 1, true), "ripple")
  wait(function()
    return not wb.state(buf).editing
  end)
end)

test(":Wb inspect opens the table in a scratch split", function()
  local buf = open(read(fixture))
  vim.cmd("Wb inspect")
  local out
  wait(function()
    out = vim.fn.bufnr("wb://inspect/model.py")
    return out ~= -1
  end, "inspect split")
  local text = table.concat(vim.api.nvim_buf_get_lines(out, 0, -1, false), "\n")
  ok(text:find("Net", 1, true) and text:find("forward", 1, true) and text:find("11,530", 1, true), text)
  eq(vim.bo[out].buftype, "nofile")
  ok(vim.fn.bufwinid(out) ~= -1, "shown in a window")
  eq(#vim.api.nvim_list_wins(), 2)
  vim.api.nvim_win_close(vim.fn.bufwinid(out), true)
  eq(vim.api.nvim_get_current_buf(), buf)
end)

test("receive_model (server seam) applies pushed code to the open buffer", function()
  local buf, path = open(read(fixture))
  local orig = lines(buf)
  local new = vim.deepcopy(orig)
  new[11] = "        self.dropout = nn.Dropout(0.5)"
  local before = seq(buf)
  eq(wb.receive_model({ file = path, code = table.concat(new, "\n") .. "\n", version = 7 }), buf)
  eq(lines(buf), new)
  eq(seq(buf), before + 1)
  eq(wb.state(buf).version, 7)
  eq(wb.receive_model({ file = tmpdir .. "/not-open.py", code = "x = 1\n" }), nil)
  undo(buf)
  eq(lines(buf), orig)
end)

test("buffers without an nn.Module are left alone", function()
  local buf = open({ "import os", "", "class Thing(object):", "    pass" }, "other.py")
  eq(wb.is_model_buffer(buf), false)
  eq(wb.refresh(buf), false)
  eq(wb.state(buf).runs, 0)
end)

test("transport argv", function()
  config.options.input = "1,28,28"
  local argv = require("wb.transport").argv({ cmd = "set", args = { "a.b", "(5, 5)" }, file = "/x/m.py" })
  config.options.input = nil
  local want = vim.list_extend(config.command(), { "set", "a.b", "(5, 5)", "--stdin", "-f", "/x/m.py", "--json", "--input", "1,28,28" })
  eq(argv, want)
  local saved = config.options.cmd
  config.options.cmd = "/venv/bin/python3"
  eq(config.command(), { "/venv/bin/python3", "-m", "wb.cli" })
  config.options.cmd = "/venv/bin/wb"
  eq(config.command(), { "/venv/bin/wb" })
  config.options.cmd = saved
end)

test("transport_server: edit bodies and SSE parsing", function()
  local ts = require("wb.transport_server")
  eq(ts.edit_body("set", { "conv2.out_channels", "64" }), { op = "set", path = "conv2", param = "out_channels", value = "64" })
  eq(ts.edit_body("set", { "features.0.out_channels", "(5, 5)" }).path, "features.0")
  eq(ts.edit_body("set", { "nodot", "1" }), nil)
  eq(ts.edit_body("remove", { "dropout" }), { op = "remove", path = "dropout" })
  eq(ts.edit_body("rename", { "fc1", "head" }), { op = "rename", path = "fc1", new_name = "head" })
  local add = ts.edit_body("add", { "BatchNorm2d", "--after", "conv1", "--name=bn", "--arg", "eps = 1e-3" })
  eq({ add.op, add.type, add.after, add.name, add.args.eps }, { "add", "BatchNorm2d", "conv1", "bn", "1e-3" })
  eq(vim.json.encode(ts.edit_body("add", { "ReLU", "--after", "conv1" }).args), "{}")
  eq(ts.edit_body("add", { "ReLU" }), nil) -- no --after: the CLI gives the usual message
  eq(ts.edit_body("move", { "dropout", "--after", "fc1" }), { op = "move", path = "dropout", after = "fc1" })
  local ev = ts.parse_event('event: model\ndata: {"type":"model","code":"x = 1\\n","version":"v"}')
  eq(ev, { event = "model", data = { type = "model", code = "x = 1\n", version = "v" } })
  eq(ts.parse_event(": ping"), nil)
end)

-- A real `wb serve` on a copy of the fixture, as a GUI would have it running ------------------

local srv = {}
local timings = {}

local function free_port()
  local tcp = vim.uv.new_tcp()
  tcp:bind("127.0.0.1", 0)
  local port = tcp:getsockname().port
  tcp:close()
  return port
end

local function start_server(extra)
  srv.dir = tmpdir .. "/served"
  vim.fn.mkdir(srv.dir, "p")
  srv.path = srv.dir .. "/model.py"
  srv.json = srv.dir .. "/.wb/server.json"
  vim.fn.writefile(read(fixture), srv.path)
  srv.port = free_port()
  srv.url = "http://127.0.0.1:" .. srv.port
  srv.log = {}
  local argv = config.command()
  vim.list_extend(argv, { "serve", "--port", tostring(srv.port), "-f", srv.path })
  vim.list_extend(argv, extra or { "--no-token" })
  local function keep(_, data)
    if data then
      table.insert(srv.log, data)
    end
  end
  local start = vim.uv.hrtime()
  srv.proc = vim.system(argv, { text = true, stdout = keep, stderr = keep })
  local started = vim.wait(math.max(120000, engine_timeout), function()
    return vim.uv.fs_stat(srv.json) ~= nil
  end, 20)
  ok(started, "timed out waiting for wb serve to write .wb/server.json\n" .. table.concat(srv.log))
  timings[#timings + 1] = ("wb serve start-up: %.0f ms"):format((vim.uv.hrtime() - start) / 1e6)
  srv.info = vim.json.decode(table.concat(vim.fn.readfile(srv.json), "\n"))
end

local function stop_server(signal)
  if srv.proc then
    if is_win and srv.info then
      -- wb.exe is a launcher on Windows. Stop the Python process that owns the server.
      vim.uv.kill(srv.info.pid, signal or 15)
    else
      srv.proc:kill(signal or 15)
    end
    srv.proc:wait(30000)
    srv.proc, srv.info = nil, nil
  end
end

--- A request from "the GUI": straight to the server with curl, not through the plugin.
local function gui(method, path, body)
  local args = { is_win and "curl.exe" or "curl", "-sS", "--noproxy", "*", "-X", method }
  local opts = { text = true }
  if srv.info.token ~= vim.NIL and srv.info.token then
    vim.list_extend(args, { "-H", "X-WB-Token: " .. srv.info.token })
  end
  if body then
    vim.list_extend(args, { "-H", "Content-Type: application/json", "--data-binary", "@-" })
    opts.stdin = vim.json.encode(body)
  end
  table.insert(args, srv.url .. path)
  local out = vim.system(args, opts):wait(60000)
  eq(out.code, 0, "curl " .. path .. ": " .. (out.stderr or ""))
  return vim.json.decode(out.stdout)
end

local function server_rec(path)
  local ts = require("wb.transport_server")
  return ts.servers[ts.discovery_path(path or srv.path)]
end

--- Open the served file and wait until the plugin has its live event stream.
local function open_served()
  for i = #notes, 1, -1 do -- each server test looks only at its own notifications
    notes[i] = nil
  end
  local buf, path = open(read(fixture), "served/model.py")
  inspect(buf)
  wait(function()
    local rec = server_rec(path)
    return rec and rec.state == "live" and rec.stream and rec.hello
  end, "the event stream's hello")
  return buf, path
end

local function timed_inspect(buf)
  local start = vim.uv.hrtime()
  local st = inspect(buf)
  return (vim.uv.hrtime() - start) / 1e6, st
end

test("server: auto transport finds wb serve; inspect is fast", function()
  start_server()
  ok(srv.info.url == srv.url and srv.info.token == vim.NIL, vim.inspect(srv.info))
  local buf = open(read(fixture), "served/model.py")
  local found
  wb.server_status(buf, function(rec, msg)
    found = { rec = rec, msg = msg }
  end)
  wait(function()
    return found ~= nil
  end, ":Wb server")
  ok(found.rec, found.msg)
  eq(found.msg, "wb: connected to " .. srv.url .. " (live sync on)")
  ok(notified("wb: connected to " .. srv.url), ":Wb server notifies")

  config.options.transport = "cli"
  local cli_ms, st = timed_inspect(buf)
  config.options.transport = "auto"
  eq(st.via, "cli")
  local cli_vt = vtext(buf)

  local saved_ms
  saved_ms, st = timed_inspect(buf) -- unmodified: GET /api/model
  eq(st.via, "server")
  eq(st.status, "ok")
  eq(vtext(buf), cli_vt, "same shapes as the CLI")

  vim.api.nvim_buf_set_lines(buf, 0, 0, false, { "# typed, not saved" })
  local typed_ms
  typed_ms, st = timed_inspect(buf) -- modified: POST /api/describe with the buffer text
  eq(st.via, "server")
  eq(vtext(buf)[23], { "→ [10]", "WbShape" }, "shapes for the unsaved text (one line down)")
  eq(vim.bo[buf].modified, true, "buffer stays modified")
  eq(read(srv.path), read(fixture), "file untouched")
  undo(buf)

  table.insert(timings, ("inspect via CLI: %.0f ms; via server: %.0f ms (saved buffer), %.0f ms (unsaved buffer)")
    :format(cli_ms, saved_ms, typed_ms))
  ok(saved_ms < cli_ms and typed_ms < cli_ms, "the server is faster than the CLI")
end)

test("server: :Wb set changes the buffer as hunks, never the file; :w reaches the server", function()
  local buf, path = open_served()
  local orig = lines(buf)
  local before = seq(buf)
  vim.cmd("Wb set conv2.out_channels 64")
  wait(function()
    return lines(buf)[10]:find("Conv2d(16, 64", 1, true) ~= nil and not wb.state(buf).editing
  end, ":Wb set via the server")
  eq(wb.state(buf).via, "server")
  ok(lines(buf)[12]:find("64 * 6 * 6", 1, true), "fc1 rippled")
  eq(seq(buf), before + 1, "one undo entry")
  eq(vim.bo[buf].modified, true)
  eq(read(path), orig, "the server did not write the file")
  ok(notified("wb: conv2.out_channels: 32 → 64; ripple fc1.in_features", vim.log.levels.INFO), "notes")

  local seen = {}
  require("wb.transport_server").on_message = function(_, ev)
    table.insert(seen, ev)
  end
  vim.cmd("silent write")
  wait(function()
    for _, ev in ipairs(seen) do
      if ev.event == "model" and apply.normalize(ev.data.code) == apply.buf_text(buf) then
        return true
      end
    end
  end, "the server to see the save")
  require("wb.transport_server").on_message = nil
  eq(gui("GET", "/api/model").code, apply.buf_text(buf))
  eq(vim.bo[buf].modified, false)
  ok(not notified("file changed outside Neovim"), "our own save is not a remote change")
  undo(buf)
  vim.cmd("silent write") -- the fixture again, for the next tests
end)

test("server: a GUI edit lands in the unmodified buffer as hunks; u restores", function()
  local buf = open_served()
  local orig = lines(buf)
  local before = seq(buf)
  vim.api.nvim_win_set_cursor(0, { 20, 4 })
  local history = #gui("GET", "/api/history")
  local version = gui("GET", "/api/model").version
  local res = gui("POST", "/api/edit", { op = "set", path = "conv1", param = "out_channels", value = 8, base_version = version })
  ok(res.written, vim.inspect(res))
  wait(function()
    return lines(buf)[9]:find("Conv2d(1, 8", 1, true) ~= nil
  end, "the GUI edit in the buffer")
  eq(lines(buf), apply.split(res.code), "buffer equals the file")
  eq(apply.normalize(table.concat(read(srv.path), "\n")), apply.normalize(res.code), "the file is the GUI's")
  vim.wait(800) -- the server's watcher would have seen a (non-identical) write from Neovim by now
  local entries = gui("GET", "/api/history")
  eq(#entries, history + 1, "only the GUI's edit in the server's history")
  eq(entries[#entries].source, "gui")
  eq(seq(buf), before + 1, "one undo step")
  eq(vim.bo[buf].modified, false, "buffer matches the file")
  eq(vim.api.nvim_win_get_cursor(0), { 20, 4 }, "cursor stays")
  ok(#vim.api.nvim_buf_get_extmarks(buf, apply.ns_flash, 0, -1, {}) > 0, "changed lines flashed")
  -- Neovim took the file's new timestamp: no W11 "changed since editing started" on :checktime.
  local fired = 0
  local id = vim.api.nvim_create_autocmd("FileChangedShell", {
    buffer = buf,
    callback = function()
      fired = fired + 1
      vim.v.fcs_choice = ""
    end,
  })
  vim.cmd("checktime " .. buf)
  vim.api.nvim_del_autocmd(id)
  eq(fired, 0, "FileChangedShell after the sync")
  ok(not notified("file changed outside Neovim"), "no warning for an unmodified buffer")
  local st = inspect(buf)
  eq(st.via, "server")
  ok(vtext(buf)[9][1]:find("→ [8, 28, 28]", 1, true), "shapes follow the GUI edit")

  undo(buf)
  eq(lines(buf), orig, "u restores the buffer")
  eq(vim.bo[buf].modified, true)
  vim.cmd("silent write") -- the user keeps the old code: the server sees that save
  wait(function()
    return gui("GET", "/api/model").code == apply.buf_text(buf)
  end, "the server to see the save")
end)

test("server: unsaved changes are not clobbered; :Wb sync takes the server's code", function()
  local buf = open_served()
  vim.api.nvim_buf_set_lines(buf, 0, 0, false, { "# my unsaved line" })
  local mine = lines(buf)
  local version = gui("GET", "/api/model").version
  local res = gui("POST", "/api/edit", { op = "set", path = "conv1", param = "out_channels", value = 8, base_version = version })
  wait(function()
    return notified("wb: file changed outside Neovim (GUI edit); :Wb sync to take it", vim.log.levels.WARN)
  end, "the warning")
  eq(lines(buf), mine, "buffer untouched")
  eq(vim.bo[buf].modified, true)

  local done
  wb.sync(buf, function(success)
    done = success
  end)
  wait(function()
    return done ~= nil
  end, ":Wb sync")
  eq(done, true)
  eq(lines(buf), apply.split(res.code), "buffer has the server's code")
  eq(vim.bo[buf].modified, false)
  undo(buf)
  eq(lines(buf), mine, "u brings the unsaved text back")
  vim.api.nvim_buf_set_lines(buf, 0, -1, false, read(fixture))
  vim.cmd("silent write")
end)

test("server: class and input shape overrides apply to inspect and edits in a CRLF buffer", function()
  local buf, path = open_served()
  vim.bo[buf].fileformat = "dos"
  vim.cmd("silent write")
  ok(table.concat(vim.fn.readfile(path, "b"), "\n"):find("\r\n", 1, true), "CRLF on disk")

  config.options.class = "NoSuchModel"
  local invalid = inspect(buf).error
  local refused = edit(buf, "set", { "conv2.out_channels", "64" })
  config.options.class = "Net"
  config.options.input = "[1, 32, 32]"
  local st = inspect(buf)
  local via, shape = st.via, st.last and st.last.input_shape
  local result = edit(buf, "set", { "conv2.out_channels", "64" })
  config.options.class, config.options.input = nil, nil

  ok(invalid and invalid:find("NoSuchModel", 1, true), "inspect uses the configured class")
  eq(refused.ok, false, "edit uses the configured class")
  eq(via, "server")
  eq(shape, { 1, 32, 32 }, "configured shape overrides the saved description")
  ok(result.ok, vim.inspect(result.data))
  ok(lines(buf)[12]:find("64 * 7 * 7", 1, true), "edit ripples with the configured shape")
  eq(vim.bo[buf].fileformat, "dos")
  eq(read(path), read(fixture), "server preview leaves the file alone")
  undo(buf)
  vim.bo[buf].fileformat = "unix"
  vim.cmd("silent write")
end)

test("server: killing wb serve falls back to the CLI", function()
  local buf, path = open_served()
  eq(wb.state(buf).via, "server")
  stop_server(15)
  if is_win then
    -- libuv terminates Windows processes outright, so the server cannot remove this file.
    ok(vim.uv.fs_stat(srv.json), "forced shutdown leaves .wb/server.json")
  else
    eq(vim.uv.fs_stat(srv.json), nil, "clean shutdown removes .wb/server.json")
  end
  wait(function()
    local rec = server_rec(path)
    return not rec or rec.state == "dead"
  end, "the plugin to notice the stream ended")
  local st = inspect(buf)
  eq(st.via, "cli")
  eq(st.status, "ok")
  local msg
  wb.server_status(buf, function(_, m)
    msg = m
  end)
  wait(function()
    return msg ~= nil
  end)
  ok(msg:find("wb: using the CLI", 1, true), msg)
  if is_win then
    ok(vim.uv.fs_unlink(srv.json), "remove stale discovery file before the next server starts")
  end
end)

test("server: with a token (header file); a stale server.json is ignored", function()
  start_server({}) -- with a token this time
  ok(type(srv.info.token) == "string" and #srv.info.token > 10, "token in server.json")
  if not is_win then
    local perm = vim.uv.fs_stat(srv.json).mode % 512
    eq(perm, tonumber("600", 8), "server.json is user-only")
  end
  local buf = open_served()
  vim.api.nvim_buf_set_lines(buf, 0, 0, false, { "# unsaved" })
  local st = inspect(buf) -- POST /api/describe needs the token
  eq(st.via, "server")
  eq(st.status, "ok")
  local r = edit(buf, "remove", { "dropout" })
  ok(r.ok, "edit with the token")
  eq(wb.state(buf).via, "server")
  local header = server_rec().header_file
  ok(header and vim.uv.fs_stat(header), "token header file")

  stop_server(9) -- no clean shutdown: server.json stays behind with a dead pid
  ok(vim.uv.fs_stat(srv.json), "stale server.json left behind")
  wait(function()
    local rec = server_rec()
    return not rec or rec.state == "dead"
  end, "stream end")
  ok(not vim.uv.fs_stat(header), "header file removed")
  require("wb.transport_server").shutdown() -- forget what we knew: rediscover from the file
  st = inspect(buf)
  eq(st.via, "cli", "a dead pid in server.json means the CLI")
  eq(st.status, "ok")
  vim.cmd("silent! %bwipeout!")
end)

-- ------------------------------------------------------------------------------ runner

function M.run()
  vim.notify = function(msg, level)
    table.insert(notes, { msg = msg, level = level or vim.log.levels.INFO })
  end
  wb = require("wb")
  apply = require("wb.apply")
  render = require("wb.render")
  config = require("wb.config")
  wb.setup({ cmd = { WB_CMD }, auto = false, flash_ms = 100000 })
  local out = io.stdout
  out:write(("wb nvim tests (%s, cmd=%s)\n"):format(tostring(vim.version()), WB_CMD))
  local failed = 0
  for _, t in ipairs(tests) do
    local start = vim.uv.hrtime()
    local good, err = xpcall(t.fn, debug.traceback)
    local ms = (vim.uv.hrtime() - start) / 1e6
    if good then
      out:write(("  ok    %s (%.0f ms)\n"):format(t.name, ms))
    else
      failed = failed + 1
      out:write(("  FAIL  %s\n%s\n"):format(t.name, err))
    end
  end
  stop_server(9)
  for _, line in ipairs(timings) do
    out:write("  " .. line .. "\n")
  end
  out:write(("%d tests, %d passed, %d failed\n"):format(#tests, #tests - failed, failed))
  vim.fn.delete(tmpdir, "rf")
  vim.cmd(failed == 0 and "qa!" or "cquit 1")
end

return M
