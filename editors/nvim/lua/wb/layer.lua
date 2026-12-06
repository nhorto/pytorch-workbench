-- :Wb layer: a small float for the layer on the cursor line. <CR> (or e) on an argument asks
-- for a new value and runs :Wb set for it.
local config = require("wb.config")
local render = require("wb.render")

local M = {}

M.ns = vim.api.nvim_create_namespace("wb_float")

--- The layer defined on (or called from) line `lnum`; the innermost one if they nest.
function M.layer_at(d, lnum)
  local best
  for _, l in ipairs(d and d.layers or {}) do
    local last = l.end_line or l.line
    if l.line and l.line <= lnum and lnum <= last then
      if not best or (last - l.line) < ((best.end_line or best.line) - best.line) or
          ((last - l.line) == ((best.end_line or best.line) - best.line) and l.line > best.line) then
        best = l
      end
    end
  end
  if best then
    return best
  end
  for _, l in ipairs(d and d.layers or {}) do
    for _, c in ipairs(l.calls or {}) do
      if c == lnum then
        return l
      end
    end
  end
end

--- Lines of the float and, per line, the argument it edits: { lines, rows = { [i] = arg }, hls }.
function M.content(l)
  local lines, rows, hls = {}, {}, {}
  local function add(text, arg, hl)
    table.insert(lines, text)
    rows[#lines] = arg
    if hl then
      table.insert(hls, { #lines - 1, hl[1], hl[2], hl[3] })
    end
  end
  add((" %s  %s"):format(l.path, l.type), nil, { "WbFloatTitle", 0, -1 })
  if l["in"] ~= nil or l.out ~= nil then
    add(" in      " .. render.shape(l["in"]), nil, { "WbFloatLabel", 0, 8 })
    add(" out     " .. render.shape(l.out), nil, { "WbFloatLabel", 0, 8 })
  end
  if l.params ~= nil then
    add(" params  " .. render.count(l.params), nil, { "WbFloatLabel", 0, 8 })
  end
  if not l.known or l.container then
    add(l.container and " (container)" or " (not a torch.nn layer)", nil, { "WbFloatLabel", 0, -1 })
    return { lines = lines, rows = rows, hls = hls }
  end
  local items, seen, width = {}, {}, 0
  for _, a in ipairs(l.args or {}) do
    seen[a.name] = true
    table.insert(items, { name = a.name, code = a.code, set = true })
  end
  for _, s in ipairs(l.signature or {}) do
    if not seen[s.name] and s.name ~= "device" and s.name ~= "dtype" then
      table.insert(items, { name = s.name, code = s.default or "", set = false })
    end
  end
  for _, it in ipairs(items) do
    width = math.max(width, #it.name)
  end
  add("", nil)
  for _, it in ipairs(items) do
    local text = (" %-" .. width .. "s = %s"):format(it.name, it.code)
    add(text, it, not it.set and { "WbFloatDefault", 0, -1 } or { "WbFloatLabel", width + 2, width + 3 })
  end
  add("", nil)
  add(" <CR> change   q close", nil, { "WbFloatLabel", 0, -1 })
  return { lines = lines, rows = rows, hls = hls }
end

local function ask(src, l, it)
  vim.ui.input({ prompt = ("%s.%s = "):format(l.path, it.name), default = it.code }, function(v)
    if v == nil then
      return
    end
    v = vim.trim(v)
    if v == "" or v == it.code then
      return
    end
    require("wb").edit(src, "set", { l.path .. "." .. it.name, v })
  end)
end

function M.open(buf)
  local wb = require("wb")
  local d = wb.state(buf).last
  if not d then
    wb.notify("wb: no inspect result yet (:Wb refresh)", vim.log.levels.WARN)
    return
  end
  local lnum = vim.api.nvim_win_get_cursor(0)[1]
  local l = M.layer_at(d, lnum)
  if not l then
    wb.notify("wb: no layer on this line", vim.log.levels.WARN)
    return
  end
  local c = M.content(l)
  local fbuf = vim.api.nvim_create_buf(false, true)
  vim.api.nvim_buf_set_lines(fbuf, 0, -1, false, c.lines)
  for _, h in ipairs(c.hls) do
    vim.api.nvim_buf_set_extmark(fbuf, M.ns, h[1], h[3], {
      end_col = h[4] == -1 and #c.lines[h[1] + 1] or math.min(h[4], #c.lines[h[1] + 1]),
      hl_group = h[2],
    })
  end
  vim.bo[fbuf].modifiable = false
  vim.bo[fbuf].bufhidden = "wipe"
  local width = 0
  for _, line in ipairs(c.lines) do
    width = math.max(width, vim.fn.strdisplaywidth(line))
  end
  local win = vim.api.nvim_open_win(fbuf, true, {
    relative = "cursor",
    row = 1,
    col = 0,
    width = width + 1,
    height = #c.lines,
    style = "minimal",
    border = config.options.float.border,
  })
  local first = 1
  for i = 1, #c.lines do
    if c.rows[i] then
      first = i
      break
    end
  end
  vim.api.nvim_win_set_cursor(win, { first, 0 })
  local function close()
    if vim.api.nvim_win_is_valid(win) then
      vim.api.nvim_win_close(win, true)
    end
  end
  local function change()
    local it = c.rows[vim.api.nvim_win_get_cursor(win)[1]]
    if not it then
      return
    end
    close()
    ask(buf, l, it)
  end
  for _, key in ipairs({ "<CR>", "e" }) do
    vim.keymap.set("n", key, change, { buffer = fbuf, nowait = true })
  end
  for _, key in ipairs({ "q", "<Esc>" }) do
    vim.keymap.set("n", key, close, { buffer = fbuf, nowait = true })
  end
  vim.api.nvim_create_autocmd("WinLeave", { buffer = fbuf, once = true, callback = close })
  return { win = win, buf = fbuf, layer = l, rows = c.rows, change = change }
end

return M
