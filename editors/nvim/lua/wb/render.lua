-- Draw an inspect result: shape virtual text, layer hints and diagnostics.
local config = require("wb.config")

local M = {}

M.ns = vim.api.nvim_create_namespace("wb") -- diagnostics
M.ns_vt = vim.api.nvim_create_namespace("wb_shapes") -- virtual text

local function is_dims(s)
  if type(s) ~= "table" then
    return false
  end
  for _, d in ipairs(s) do
    if type(d) ~= "number" then
      return false
    end
  end
  return true
end

--- [32, 12, 12] for a tensor; (…, …) for a tuple of them; "?" when unknown.
function M.shape(s)
  if s == nil then
    return "?"
  end
  if type(s) ~= "table" then
    return tostring(s)
  end
  if is_dims(s) then
    local parts = {}
    for _, d in ipairs(s) do
      parts[#parts + 1] = ("%d"):format(d)
    end
    return "[" .. table.concat(parts, ", ") .. "]"
  end
  local parts = {}
  for _, x in ipairs(s) do
    parts[#parts + 1] = M.shape(x)
  end
  return "(" .. table.concat(parts, ", ") .. ")"
end

--- 11530 -> "11,530"
function M.count(n)
  local s = ("%d"):format(n)
  local out = s:reverse():gsub("(%d%d%d)", "%1,"):reverse()
  return (out:gsub("^,", ""))
end

local function squash(s)
  return (s:gsub("%s", ""))
end

--- The shape written in a trailing "# [..]" comment, without spaces, or nil.
function M.comment_shape(line)
  local c = line:match("#%s*(%b[])%s*$") or line:match("#%s*(%b())%s*$")
  return c and squash(c)
end

local function layer_hint(l)
  local parts = {}
  if l["in"] ~= nil or l.out ~= nil then
    parts[#parts + 1] = M.shape(l["in"]) .. " " .. config.options.arrow .. " " .. M.shape(l.out)
  end
  if l.params ~= nil then
    parts[#parts + 1] = M.count(l.params) .. " params"
  end
  return table.concat(parts, "  ")
end

local width = vim.fn.strdisplaywidth

--- Spaces that put end-of-line virtual text at display column `target` (0 if past it).
local function pad(line, target)
  return math.max(0, target - width(line) - 1)
end

--- What to draw, as plain data (also what the tests look at).
--- Returns { [line] = { text, hl, pad } } for virtual text and a list of diagnostics.
function M.plan(d, lines)
  local vt = {}
  local o = config.options
  if o.virtual_text then
    -- Line the shapes up with the "# [..]" comments already there, or just past the longest line.
    local target
    for _, f in ipairs(d.forward or {}) do
      local line = lines[f.line]
      local c = line and line:find("#%s*[%[(]")
      if c then
        target = math.max(target or 0, width(line:sub(1, c - 1)))
      end
    end
    if not target then
      target = 0
      for _, f in ipairs(d.forward or {}) do
        if lines[f.line] then
          target = math.max(target, width(lines[f.line]) + 2)
        end
      end
    end
    for _, f in ipairs(d.forward or {}) do
      local line = lines[f.line]
      if f.shape ~= nil and line then
        local want = M.shape(f.shape)
        local have = M.comment_shape(line)
        if have ~= squash(want) then
          vt[f.line] = { o.arrow .. " " .. want, have and "WbShapeStale" or "WbShape", pad(line, target) }
        end
      end
    end
  end
  if o.layer_hints then
    local by_line = {}
    for _, l in ipairs(d.layers or {}) do
      local hint = layer_hint(l)
      if hint ~= "" and l.line then
        by_line[l.line] = by_line[l.line] or {}
        table.insert(by_line[l.line], { l.path, hint })
      end
    end
    local target = 0
    for line in pairs(by_line) do
      local w = lines[line] and width(lines[line]) or 0
      if w <= 98 then
        target = math.max(target, w + 2)
      end
    end
    for line, items in pairs(by_line) do
      if lines[line] and not vt[line] then
        local text
        if #items == 1 then
          text = items[1][2]
        else
          local parts = {}
          for _, it in ipairs(items) do
            parts[#parts + 1] = it[1] .. ": " .. it[2]
          end
          text = table.concat(parts, " │ ")
        end
        vt[line] = { text, "WbLayer", pad(lines[line], target) }
      end
    end
  end

  local diags = {}
  if o.diagnostics then
    local seen = {}
    local function add(line, msg, sev)
      if not line or not lines[line] then
        line = d.class_line or 1
      end
      local key = line .. "\0" .. msg
      if seen[key] then
        return
      end
      seen[key] = true
      table.insert(diags, {
        lnum = line - 1,
        col = 0,
        severity = sev or vim.diagnostic.severity.ERROR,
        message = msg,
        source = "wb",
      })
    end
    local layer_line = {}
    for _, l in ipairs(d.layers or {}) do
      layer_line[l.path] = l.line
    end
    local messages = {}
    for _, m in ipairs(d.mismatches or {}) do
      local fix = ("%s  (:Wb set %s.%s %s)"):format(m.message, m.path, m.param, tostring(m.needed))
      messages[m.message] = true
      add(m.line, fix)
      local def = layer_line[m.path] or layer_line[(m.path or ""):match("^[^.]+") or ""]
      if def and def ~= m.line then
        add(def, fix)
      end
    end
    if type(d.error) == "table" and d.error.message and not messages[d.error.message] then
      add(d.error.line, d.error.message)
    end
  end
  return vt, diags
end

function M.draw(buf, d)
  local lines = vim.api.nvim_buf_get_lines(buf, 0, -1, false)
  local vt, diags = M.plan(d, lines)
  vim.api.nvim_buf_clear_namespace(buf, M.ns_vt, 0, -1)
  for line, v in pairs(vt) do
    vim.api.nvim_buf_set_extmark(buf, M.ns_vt, line - 1, 0, {
      virt_text = { { (" "):rep(v[3] or 0), "" }, { v[1], v[2] } },
      virt_text_pos = "eol",
      hl_mode = "combine",
      priority = 90,
    })
  end
  vim.diagnostic.set(M.ns, buf, diags)
end

--- A CLI failure during automatic inspect (usually a syntax error mid-typing): one diagnostic,
--- shapes from the last good run are left in place (their extmarks follow the text).
function M.draw_error(buf, msg)
  if not config.options.diagnostics then
    return
  end
  local line = tonumber(msg:match("error at (%d+):") or msg:match("line (%d+)") or msg:match("@ (%d+):")) or 1
  local count = vim.api.nvim_buf_line_count(buf)
  line = math.max(1, math.min(line, count))
  local first = msg:match("^[^\n]+") or msg
  vim.diagnostic.set(M.ns, buf, {
    { lnum = line - 1, col = 0, severity = vim.diagnostic.severity.ERROR, message = first, source = "wb" },
  })
end

function M.clear(buf)
  if vim.api.nvim_buf_is_valid(buf) then
    vim.api.nvim_buf_clear_namespace(buf, M.ns_vt, 0, -1)
    vim.diagnostic.reset(M.ns, buf)
  end
end

return M
