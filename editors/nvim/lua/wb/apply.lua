-- Put new code into a buffer as minimal line hunks, as one undo step.
--
-- This is the only way the plugin changes a buffer: :Wb edits, the layer float, and (later)
-- code pushed by the workbench server all come through apply_code(). The file is never
-- written; the user saves.
local M = {}

M.ns_flash = vim.api.nvim_create_namespace("wb_flash")

local diff = (vim.text and vim.text.diff) or vim.diff

--- Split code into buffer lines (no trailing empty line for the final newline).
function M.split(code)
  local lines = vim.split((code:gsub("\r\n", "\n")), "\n", { plain = true })
  if lines[#lines] == "" then
    table.remove(lines)
  end
  return lines
end

--- Code as buf_text() would give it once applied (LF, exactly one final newline).
function M.normalize(code)
  return table.concat(M.split(code or ""), "\n") .. "\n"
end

--- The buffer as the text the engine sees.
function M.buf_text(buf)
  return table.concat(vim.api.nvim_buf_get_lines(buf, 0, -1, false), "\n") .. "\n"
end

--- Line hunks from old to new: { {start_a, count_a, start_b, count_b}, ... } (1-based).
function M.hunks(old_lines, new_lines)
  local a = table.concat(old_lines, "\n") .. "\n"
  local b = table.concat(new_lines, "\n") .. "\n"
  if a == b then
    return {}
  end
  return diff(a, b, { result_type = "indices" })
end

--- Start a new undo block, so that what follows is not joined to the user's last change.
local function break_undo(buf)
  vim.api.nvim_buf_call(buf, function()
    -- Setting the global 'undolevels' (even to itself) syncs undo for the current buffer.
    vim.go.undolevels = vim.go.undolevels
  end)
end

--- Replace the buffer's text with `code`, touching only the lines that differ.
--- All hunks are applied bottom-up in one go, so they form a single undo step and marks,
--- extmarks and the cursor outside the changed lines stay put.
--- opts.clear_ns: namespaces whose extmarks on replaced lines are removed first (the shape
--- hints there are out of date, and nvim_buf_set_lines would push them onto the next line).
--- Returns the changed line ranges in the new buffer: { {first, last}, ... } (1-based).
function M.apply_code(buf, code, opts)
  opts = opts or {}
  local old_lines = vim.api.nvim_buf_get_lines(buf, 0, -1, false)
  local new_lines = M.split(code)
  local hunks = M.hunks(old_lines, new_lines)
  if #hunks == 0 then
    return {}
  end
  break_undo(buf)
  local ranges = {}
  for i = #hunks, 1, -1 do
    local sa, ca, sb, cb = unpack(hunks[i])
    local repl = vim.list_slice(new_lines, sb, sb + cb - 1)
    -- With count_a == 0 the hunk is an insertion *after* line start_a.
    local first = ca == 0 and sa or sa - 1
    if ca > 0 then
      for _, ns in ipairs(opts.clear_ns or {}) do
        vim.api.nvim_buf_clear_namespace(buf, ns, first, first + ca)
      end
    end
    vim.api.nvim_buf_set_lines(buf, first, first + ca, false, repl)
    if cb > 0 then
      table.insert(ranges, 1, { sb, sb + cb - 1 })
    end
  end
  return ranges
end

local generation = {}

--- Highlight line ranges for `ms` milliseconds.
function M.flash(buf, ranges, ms)
  vim.api.nvim_buf_clear_namespace(buf, M.ns_flash, 0, -1)
  local count = vim.api.nvim_buf_line_count(buf)
  for _, r in ipairs(ranges) do
    for l = r[1], math.min(r[2], count) do
      vim.api.nvim_buf_set_extmark(buf, M.ns_flash, l - 1, 0, { line_hl_group = "WbFlash", priority = 250 })
    end
  end
  local gen = (generation[buf] or 0) + 1
  generation[buf] = gen
  vim.defer_fn(function()
    if generation[buf] == gen and vim.api.nvim_buf_is_valid(buf) then
      vim.api.nvim_buf_clear_namespace(buf, M.ns_flash, 0, -1)
    end
  end, ms or 1500)
end

return M
