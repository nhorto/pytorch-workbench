-- pytorch-workbench for Neovim: inline shapes and code edits for the model.py in your buffer.
--
--   require("wb").setup({ cmd = { "wb" }, auto = true, debounce_ms = 300 })
--
-- Layout:
--   config.lua     options
--   transport.lua  how requests reach the engine (spawns `wb ... --stdin`; the server seam)
--   render.lua     shape virtual text, layer hints, diagnostics
--   apply.lua      new code -> minimal hunks in the buffer, one undo step, flash
--   layer.lua      :Wb layer float
--   complete.lua   :Wb completion
local config = require("wb.config")
local transport = require("wb.transport")
local render = require("wb.render")
local apply = require("wb.apply")

local M = {}

local states = {}
local loading_said = false

local function notify(msg, level)
  vim.notify(msg, level or vim.log.levels.INFO, { title = "wb" })
end
M.notify = notify

--- Per-buffer state.
---   busy: an inspect job is in flight     pending: another run was asked for meanwhile
---   tick: changedtick of the last drawn result     last: last good inspect result
---   status: "idle" | "loading" | "ok" | "error"     dropped: stale results thrown away
function M.state(buf)
  buf = (buf == nil or buf == 0) and vim.api.nvim_get_current_buf() or buf
  local st = states[buf]
  if not st then
    st = { busy = false, pending = false, editing = false, status = "idle", dropped = 0, runs = 0 }
    states[buf] = st
  end
  return st
end

local function bufnr(buf)
  return (buf == nil or buf == 0) and vim.api.nvim_get_current_buf() or buf
end

local function tick(buf)
  return vim.api.nvim_buf_get_changedtick(buf)
end

--- The path passed as -f (used by the engine for relative imports and error lines).
function M.file(buf)
  local name = vim.api.nvim_buf_get_name(buf)
  if name == "" then
    return vim.fs.joinpath(vim.fn.getcwd(), "untitled_model.py")
  end
  return vim.fs.normalize(vim.fn.fnamemodify(name, ":p"))
end

--- A Python buffer with an nn.Module subclass in it.
function M.is_model_buffer(buf)
  buf = bufnr(buf)
  if not vim.api.nvim_buf_is_valid(buf) or not vim.tbl_contains(config.options.filetypes, vim.bo[buf].filetype) then
    return false
  end
  local st = M.state(buf)
  local t = tick(buf)
  if st.model_tick ~= t then
    st.model_tick, st.is_model = t, false
    for _, line in ipairs(vim.api.nvim_buf_get_lines(buf, 0, -1, false)) do
      local bases = line:match("^%s*class%s+[%w_]+%s*%((.*)")
      if bases and bases:find("Module", 1, true) then
        st.is_model = true
        break
      end
    end
  end
  return st.is_model
end

--- A transport request for the buffer's current text.
function M.request(buf, cmd, args, json)
  return {
    cmd = cmd,
    args = args,
    code = apply.buf_text(buf),
    file = M.file(buf),
    buf = buf,
    modified = vim.bo[buf].modified,
    json = json,
  }
end

--- Run `wb inspect` for the buffer and draw the result. Asynchronous; at most one job per
--- buffer. A result for an older changedtick is dropped.
--- opts.force: run even if the last result is for the current text. opts.on_done(state).
function M.refresh(buf, opts)
  buf = bufnr(buf)
  opts = opts or {}
  if not M.is_model_buffer(buf) then
    render.clear(buf)
    return false
  end
  local st = M.state(buf)
  if st.busy then
    st.pending = true
    return true
  end
  local t = tick(buf)
  if st.tick == t and not opts.force then
    return true
  end
  st.busy, st.pending, st.status = true, false, "loading"
  st.runs = st.runs + 1
  if config.options.notify_loading and not loading_said then
    loading_said = true
    notify("wb: loading… (the first run imports torch, a few seconds)")
  end
  transport.run(M.request(buf, "inspect"), function(res)
    st.busy = false
    st.via = res.via
    if not vim.api.nvim_buf_is_valid(buf) then
      return
    end
    if tick(buf) ~= t then
      -- The buffer changed while the engine was working: this result describes old text.
      st.dropped = st.dropped + 1
      st.status = "idle"
      if st.pending and config.options.auto then
        M.refresh(buf)
      end
      if opts.on_done then
        opts.on_done(st)
      end
      return
    end
    st.tick = t
    if res.ok then
      st.last, st.status, st.error = res.data, (res.data.error and "error" or "ok"), nil
      render.draw(buf, res.data)
    else
      st.status, st.error = "error", res.error
      render.draw_error(buf, res.error)
    end
    if st.pending and config.options.auto then
      M.refresh(buf)
    end
    if opts.on_done then
      opts.on_done(st)
    end
  end)
  return true
end

--- Debounced refresh (TextChanged).
function M.schedule(buf)
  buf = bufnr(buf)
  local st = M.state(buf)
  if not st.timer then
    st.timer = vim.uv.new_timer()
  end
  st.timer:stop()
  st.timer:start(config.options.debounce_ms, 0, function()
    vim.schedule(function()
      if vim.api.nvim_buf_is_valid(buf) then
        M.refresh(buf)
      end
    end)
  end)
end

--- One compact message for an edit's notes.
function M.format_notes(notes)
  local parts, shapes, level = {}, 0, vim.log.levels.INFO
  for _, n in ipairs(notes or {}) do
    if n.kind == "shape" then
      shapes = shapes + 1
    elseif n.kind == "edit" then
      table.insert(parts, n.text)
    elseif n.kind == "warning" then
      level = vim.log.levels.WARN
      table.insert(parts, "warning " .. n.text)
    else -- ripple: "fc1.in_features: 32 * 6 * 6 → 64 * 6 * 6", without the "(its input ...)" tail
      table.insert(parts, n.kind .. " " .. (n.text:gsub("%s+%b()%s*$", "")))
    end
  end
  if shapes > 0 then
    table.insert(parts, ("%d shape comment%s updated"):format(shapes, shapes == 1 and "" or "s"))
  end
  -- One line: a multi-line message would stop at a hit-enter prompt with the default notify.
  return "wb: " .. table.concat(parts, "; "), level
end

--- Apply new code to a buffer (minimal hunks, one undo step) and flash the changed lines.
function M.apply(buf, code)
  buf = bufnr(buf)
  local ranges = apply.apply_code(buf, code, { clear_ns = { render.ns_vt } })
  if #ranges > 0 then
    apply.flash(buf, ranges, config.options.flash_ms)
  end
  return ranges
end

--- Run an edit command (set/add/remove/rename/move) on the buffer text and apply the result.
--- cb(ok, result) is called when done (tests use it).
function M.edit(buf, cmd, args, cb)
  buf = bufnr(buf)
  cb = cb or function() end
  local st = M.state(buf)
  if st.editing then
    notify("wb: an edit is still running", vim.log.levels.WARN)
    return cb(false)
  end
  st.editing = true
  local t = tick(buf)
  transport.run(M.request(buf, cmd, args), function(res)
    st.editing = false
    st.via = res.via
    if not vim.api.nvim_buf_is_valid(buf) then
      return cb(false)
    end
    if not res.ok then
      notify("wb " .. cmd .. ": " .. res.error, vim.log.levels.ERROR)
      return cb(false, res)
    end
    if tick(buf) ~= t then
      notify("wb: the buffer changed while wb was working; nothing applied (run it again)", vim.log.levels.WARN)
      return cb(false, res)
    end
    local d = res.data
    if d.changed then
      M.apply(buf, d.code)
    end
    local msg, level = M.format_notes(d.notes)
    notify(msg, level)
    if config.options.auto then
      M.refresh(buf)
    end
    cb(true, d)
  end)
end

--- Server seam: code pushed by the workbench server ({"type":"model", code, version}) for a
--- file that is open in a buffer lands here, through the same apply as :Wb edits.
--- msg = { file = path | buf = bufnr, code = string, version = any, on_disk = bool }.
--- on_disk = true says `code` is what the file now holds (a server push): the buffer is then
--- marked unmodified and Neovim takes the file's new timestamp, so neither :checktime nor :w
--- complains that the file changed. Returns the buffer or nil.
function M.receive_model(msg)
  local buf = msg.buf or M.find_buf(msg.file)
  if not buf or not vim.api.nvim_buf_is_valid(buf) then
    return nil
  end
  if msg.on_disk then
    -- The undo step records "modified" as the state before it, so u gives a modified buffer
    -- (its text differs from the file) rather than an unmodified one.
    vim.bo[buf].modified = true
  end
  M.apply(buf, msg.code)
  if msg.on_disk then
    M.adopt_disk(buf)
  end
  M.state(buf).version = msg.version
  if config.options.auto then
    M.refresh(buf)
  end
  return buf
end

--- The loaded buffer for a file path, or nil.
function M.find_buf(file)
  if not file then
    return nil
  end
  local want = vim.fs.normalize(vim.fn.fnamemodify(file, ":p"))
  local win = vim.fn.has("win32") == 1
  for _, b in ipairs(vim.api.nvim_list_bufs()) do
    local name = vim.api.nvim_buf_get_name(b)
    if name ~= "" and vim.api.nvim_buf_is_loaded(b) then
      local have = vim.fs.normalize(vim.fn.fnamemodify(name, ":p"))
      if have == want or (win and have:lower() == want:lower()) then
        return b
      end
    end
  end
end

--- The bytes Neovim would write for the buffer, or nil if that is hard to predict.
local function write_bytes(buf)
  local bo = vim.bo[buf]
  if bo.binary or not (bo.fileencoding == "" or bo.fileencoding:lower() == "utf-8") then
    return nil
  end
  local nl = ({ dos = "\r\n", mac = "\r" })[bo.fileformat] or "\n"
  local text = table.concat(vim.api.nvim_buf_get_lines(buf, 0, -1, false), nl)
  if bo.eol or bo.fixeol then
    text = text .. nl
  end
  return (bo.bomb and "\239\187\191" or "") .. text
end

local function file_bytes(path)
  local uv = vim.uv or vim.loop
  local fd = uv.fs_open(path, "r", 0)
  if not fd then
    return nil
  end
  local stat = uv.fs_fstat(fd)
  local data = stat and uv.fs_read(fd, stat.size, 0)
  uv.fs_close(fd)
  return data
end

--- The buffer now holds what is on disk: clear 'modified' and make Neovim treat the file as
--- freshly read, so neither :checktime (W11) nor a later :w ("changed since reading it") asks.
--- Neovim only refreshes its read timestamp on a read or a write, so when the file's bytes are
--- exactly what Neovim would write, it writes them (noautocmd, same bytes: a no-op for the
--- server). Otherwise it only takes the new timestamp, which at least avoids W11.
function M.adopt_disk(buf)
  vim.bo[buf].modified = false
  local name = vim.api.nvim_buf_get_name(buf)
  local want = write_bytes(buf)
  if want and name ~= "" and file_bytes(name) == want then
    local wrote = pcall(vim.api.nvim_buf_call, buf, function()
      vim.cmd("noautocmd silent keepalt keepjumps write!")
    end)
    if wrote then
      return
    end
  end
  local id = vim.api.nvim_create_autocmd("FileChangedShell", {
    buffer = buf,
    callback = function()
      vim.v.fcs_choice = "" -- nothing to do: the buffer already has the new text
    end,
  })
  vim.api.nvim_buf_call(buf, function()
    vim.cmd("setlocal noautoread")
    pcall(vim.cmd, "checktime " .. buf)
    vim.cmd("set autoread<")
  end)
  pcall(vim.api.nvim_del_autocmd, id)
end

local sources = {
  gui = "GUI edit",
  restore = "undo/restore in the workbench",
  code = "code saved through the server",
  external = "saved by another program",
}

--- A `model` message from the server's live stream (the file changed on disk).
---   msg = { file, code, version, source }
--- Returns the buffer (or nil if the file isn't open) and what happened:
---   "same"      the buffer already has this text (e.g. Neovim's own save)
---   "applied"   the buffer had no unsaved changes: the new code went in as hunks (u undoes it)
---   "kept"      the buffer has unsaved changes: they are kept, with a warning (:Wb sync)
function M.on_remote_model(msg)
  local buf = M.find_buf(msg.file)
  if not buf or not M.is_model_buffer(buf) then
    return nil
  end
  local st = M.state(buf)
  local code = apply.normalize(msg.code)
  if code == apply.buf_text(buf) or code == st.saved_code then
    -- Nothing new for this buffer: our own save (maybe typed on since), or already synced.
    st.version, st.remote = msg.version, nil
    return buf, "same"
  end
  if not vim.bo[buf].modified then
    st.remote, st.saved_code = nil, code
    M.receive_model({ buf = buf, code = msg.code, version = msg.version, on_disk = true })
    return buf, "applied"
  end
  st.remote = msg
  if st.warned ~= msg.version then
    st.warned = msg.version
    notify(("wb: file changed outside Neovim (%s); :Wb sync to take it"):format(sources[msg.source] or "saved elsewhere"),
      vim.log.levels.WARN)
  end
  return buf, "kept"
end

--- :Wb sync — take the server's current code into the buffer, unsaved changes or not
--- (they stay in the undo history: u brings them back). cb(ok) for tests.
function M.sync(buf, cb)
  buf = bufnr(buf)
  cb = cb or function() end
  local server = require("wb.transport_server")
  local file = M.file(buf)
  server.discover(file, function(rec)
    if not rec then
      notify("wb: no live wb serve for " .. vim.fs.basename(file) .. "; nothing to sync", vim.log.levels.WARN)
      return cb(false)
    end
    server.http(rec, "GET", "/api/model", nil, function(res)
      if res.failed or res.status ~= 200 or not res.data or type(res.data.code) ~= "string" then
        notify("wb sync: " .. (res.failed or ("HTTP " .. tostring(res.status))), vim.log.levels.ERROR)
        return cb(false)
      end
      if not vim.api.nvim_buf_is_valid(buf) then
        return cb(false)
      end
      local st = M.state(buf)
      local same = apply.normalize(res.data.code) == apply.buf_text(buf)
      st.remote, st.saved_code = nil, apply.normalize(res.data.code)
      M.receive_model({ buf = buf, code = res.data.code, version = res.data.version, on_disk = true })
      notify("wb: synced with " .. rec.url .. (same and " (no changes)" or ""))
      cb(true)
    end)
  end)
end

--- :Wb server — which transport this buffer uses.
function M.server_status(buf, cb)
  buf = bufnr(buf)
  cb = cb or function() end
  local file = M.file(buf)
  if transport.mode() == "cli" then
    notify('wb: using the CLI (transport = "cli")')
    return cb(nil)
  elseif type(transport.mode()) == "table" then
    notify("wb: using a custom transport")
    return cb(nil)
  end
  local server = require("wb.transport_server")
  server.discover(file, function(rec)
    local msg = server.describe_status(file)
    notify(msg)
    cb(rec, msg)
  end)
end

--- The human `wb inspect` table in a scratch split.
function M.inspect_split(buf)
  buf = bufnr(buf)
  local file = M.file(buf)
  transport.run(M.request(buf, "inspect", nil, false), function(res)
    if not res.ok then
      return notify("wb inspect: " .. res.error, vim.log.levels.ERROR)
    end
    local name = "wb://inspect/" .. vim.fs.basename(file)
    local out = vim.fn.bufnr(name)
    if out == -1 or not vim.api.nvim_buf_is_valid(out) then
      out = vim.api.nvim_create_buf(false, true)
      vim.api.nvim_buf_set_name(out, name)
      vim.bo[out].bufhidden = "wipe"
      vim.bo[out].filetype = "wbinspect"
      vim.keymap.set("n", "q", "<cmd>close<cr>", { buffer = out, nowait = true })
    end
    local win = vim.fn.bufwinid(out)
    if win == -1 then
      vim.cmd("botright split")
      vim.api.nvim_win_set_buf(0, out)
      win = vim.api.nvim_get_current_win()
    end
    vim.bo[out].modifiable = true
    vim.api.nvim_buf_set_lines(out, 0, -1, false, apply.split(res.text))
    vim.bo[out].modifiable = false
    vim.wo[win].wrap = false
    local h = math.min(vim.api.nvim_buf_line_count(out) + 1, math.floor(vim.o.lines / 2))
    vim.api.nvim_win_set_height(win, h)
  end)
end

function M.status(buf)
  local st = states[bufnr(buf)]
  if not st or st.status == "idle" and not st.last then
    return ""
  end
  if st.status == "loading" then
    return "wb: loading…"
  end
  if st.status == "error" then
    return "wb: error"
  end
  local d = st.last
  if d and d.output_shape then
    return "wb: " .. render.shape(d.output_shape) .. " " .. render.count(d.total_params or 0) .. " params"
  end
  return "wb"
end

-- :Wb ------------------------------------------------------------------------------------

M.subcommands = { "set", "add", "remove", "rename", "move", "layer", "inspect", "refresh", "toggle", "server", "sync" }

local usage = {
  set = ":Wb set conv2.out_channels 64",
  add = ":Wb add BatchNorm2d --after conv1 [--name bn1] [--arg k=v]",
  remove = ":Wb remove dropout",
  rename = ":Wb rename fc1 head",
  move = ":Wb move dropout --after fc1",
}

function M.command(fargs)
  local sub = fargs[1]
  local rest = vim.list_slice(fargs, 2)
  local buf = vim.api.nvim_get_current_buf()
  if sub == nil or sub == "inspect" then
    return M.inspect_split(buf)
  elseif sub == "refresh" then
    return M.refresh(buf, { force = true })
  elseif sub == "toggle" then
    config.options.auto = not config.options.auto
    if config.options.auto then
      M.refresh(buf, { force = true })
    else
      render.clear(buf)
    end
    return notify("wb: auto " .. (config.options.auto and "on" or "off"))
  elseif sub == "layer" then
    return require("wb.layer").open(buf)
  elseif sub == "server" then
    return M.server_status(buf)
  elseif sub == "sync" then
    return M.sync(buf)
  elseif sub == "set" then
    if #rest < 2 then
      return notify("usage: " .. usage.set, vim.log.levels.WARN)
    end
    return M.edit(buf, "set", { rest[1], table.concat(vim.list_slice(rest, 2), " ") })
  elseif sub == "add" or sub == "remove" or sub == "rename" or sub == "move" then
    local need = ({ add = 1, remove = 1, rename = 2, move = 3 })[sub]
    if #rest < need then
      return notify("usage: " .. usage[sub], vim.log.levels.WARN)
    end
    return M.edit(buf, sub, rest)
  end
  notify("wb: unknown command " .. sub .. " (" .. table.concat(M.subcommands, ", ") .. ")", vim.log.levels.WARN)
end

local function highlights()
  local set = function(name, link)
    vim.api.nvim_set_hl(0, name, { link = link, default = true })
  end
  set("WbShape", "Comment")
  set("WbShapeStale", "DiagnosticVirtualTextWarn")
  set("WbLayer", "Comment")
  set("WbFlash", "IncSearch")
  set("WbFloatTitle", "Title")
  set("WbFloatLabel", "Comment")
  set("WbFloatDefault", "Comment")
end

function M.setup(opts)
  config.setup(opts)
  highlights()

  vim.api.nvim_create_user_command("Wb", function(o)
    M.command(o.fargs)
  end, {
    nargs = "*",
    desc = "pytorch-workbench",
    complete = function(arglead, cmdline, pos)
      return require("wb.complete").complete(arglead, cmdline, pos)
    end,
  })

  local group = vim.api.nvim_create_augroup("wb", { clear = true })
  vim.api.nvim_create_autocmd("ColorScheme", { group = group, callback = highlights })
  vim.api.nvim_create_autocmd("BufWritePost", {
    group = group,
    callback = function(a)
      if states[a.buf] then
        -- What the server's watcher will report back: not a change from somewhere else.
        local st = states[a.buf]
        st.saved_code, st.remote = apply.buf_text(a.buf), nil
      end
    end,
  })
  vim.api.nvim_create_autocmd({ "BufEnter", "BufWritePost" }, {
    group = group,
    callback = function(a)
      if config.options.auto then
        M.refresh(a.buf)
      end
    end,
  })
  vim.api.nvim_create_autocmd("VimLeavePre", {
    group = group,
    callback = function()
      require("wb.transport_server").shutdown()
    end,
  })
  vim.api.nvim_create_autocmd({ "TextChanged", "TextChangedI" }, {
    group = group,
    callback = function(a)
      if config.options.auto and M.is_model_buffer(a.buf) then
        M.schedule(a.buf)
      end
    end,
  })
  vim.api.nvim_create_autocmd("BufWipeout", {
    group = group,
    callback = function(a)
      local st = states[a.buf]
      if st and st.timer then
        st.timer:stop()
        st.timer:close()
      end
      states[a.buf] = nil
      -- Its file's event stream is no longer needed (one buffer per file in Neovim).
      local name = vim.api.nvim_buf_get_name(a.buf)
      if name ~= "" then
        require("wb.transport_server").release(M.file(a.buf))
      end
    end,
  })
  if config.options.auto and vim.v.vim_did_enter == 1 then
    M.refresh(vim.api.nvim_get_current_buf())
  end
end

-- for tests
function M._reset()
  for b, st in pairs(states) do
    if st.timer then
      st.timer:stop()
      st.timer:close()
    end
    render.clear(b)
  end
  states = {}
  loading_said = false
end

return M
