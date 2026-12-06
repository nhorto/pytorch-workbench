-- Headless tests for the wb plugin. Run with tests/run.sh (needs a working `wb`, see WB_CMD).
local M = {}

local here = vim.fs.dirname(vim.fs.normalize(debug.getinfo(1, "S").source:sub(2)))
local repo = vim.fs.dirname(vim.fs.dirname(vim.fs.dirname(here)))
local fixture = repo .. "/tests/fixtures/model.py"
local WB_CMD = vim.env.WB_CMD or "wb"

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
  if not vim.wait(ms or 60000, cond, 20) then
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

  config.options.cmd = { "sh", "-c", "echo 'Traceback: boom' >&2; exit 3", "sh" }
  r = edit(buf, "remove", { "dropout" })
  eq(r.ok, false)
  ok(notified("wb remove: Traceback: boom", vim.log.levels.ERROR), "non-JSON output")
  config.options.cmd = saved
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
  out:write(("%d tests, %d passed, %d failed\n"):format(#tests, #tests - failed, failed))
  vim.fn.delete(tmpdir, "rf")
  vim.cmd(failed == 0 and "qa!" or "cquit 1")
end

return M
