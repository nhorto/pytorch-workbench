-- :Wb completion, from the last inspect result of the current buffer.
local M = {}

-- torch.nn classes offered by :Wb add (plus every type already in the model).
M.nn_types = {
  "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AvgPool1d", "AvgPool2d", "BatchNorm1d", "BatchNorm2d",
  "BatchNorm3d", "Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "Dropout",
  "Dropout1d", "Dropout2d", "ELU", "Embedding", "Flatten", "GELU", "GRU", "GroupNorm", "Identity",
  "InstanceNorm2d", "LSTM", "LayerNorm", "LeakyReLU", "Linear", "MaxPool1d", "MaxPool2d", "Mish",
  "MultiheadAttention", "PReLU", "RNN", "ReLU", "ReLU6", "SiLU", "Sigmoid", "Softmax", "Tanh",
  "TransformerEncoderLayer", "Unflatten", "Upsample",
}

local function last()
  return require("wb").state(0).last
end

local function layers()
  local d = last()
  return d and d.layers or {}
end

local function layer(path)
  for _, l in ipairs(layers()) do
    if l.path == path then
      return l
    end
  end
end

--- Parameter names of a layer: its full constructor signature, or the arguments it has.
function M.params(l)
  local names, seen = {}, {}
  local function add(n)
    if n and not seen[n] and n ~= "device" and n ~= "dtype" then
      seen[n] = true
      table.insert(names, n)
    end
  end
  for _, a in ipairs(l.args or {}) do
    add(a.name)
  end
  for _, s in ipairs(l.signature or {}) do
    add(s.name)
  end
  return names
end

local function paths(editable_only)
  local out = {}
  for _, l in ipairs(layers()) do
    if not editable_only or (l.known and not l.container) then
      table.insert(out, l.path)
    end
  end
  return out
end

local function filter(items, lead)
  local out = {}
  for _, it in ipairs(items) do
    if vim.startswith(it, lead) then
      table.insert(out, it)
    end
  end
  return out
end

function M.complete(arglead, cmdline, pos)
  local before = cmdline:sub(1, pos)
  local words = vim.split(before, "%s+", { trimempty = false })
  if words[1] == "" then
    table.remove(words, 1)
  end
  local n = #words -- the word being completed (arglead), counting the command itself as 1
  local sub = words[2]
  if n <= 2 then
    return filter(require("wb").subcommands, arglead)
  end
  local prev = words[n - 1]

  if sub == "set" then
    if n == 3 then
      local out = {}
      for _, l in ipairs(layers()) do
        if l.known and not l.container then
          for _, p in ipairs(M.params(l)) do
            table.insert(out, l.path .. "." .. p)
          end
        end
      end
      return filter(out, arglead)
    elseif n == 4 then
      local path, param = words[3]:match("^(.*)%.([^.]+)$")
      local l = path and layer(path)
      if not l then
        return {}
      end
      for _, a in ipairs(l.args or {}) do
        if a.name == param then
          return filter({ a.code }, arglead)
        end
      end
      for _, s in ipairs(l.signature or {}) do
        if s.name == param and s.default then
          return filter({ s.default }, arglead)
        end
      end
    end
    return {}
  elseif sub == "remove" or sub == "rename" then
    if n == 3 then
      return filter(paths(false), arglead)
    end
    return {}
  elseif sub == "move" then
    if n == 3 or prev == "--after" then
      return filter(paths(false), arglead)
    end
    return filter({ "--after" }, arglead)
  elseif sub == "add" then
    if n == 3 then
      local types, seen = {}, {}
      for _, t in ipairs(M.nn_types) do
        seen[t] = true
        table.insert(types, t)
      end
      for _, l in ipairs(layers()) do
        if l.known and not seen[l.type] then
          seen[l.type] = true
          table.insert(types, l.type)
        end
      end
      table.sort(types)
      return filter(types, arglead)
    end
    if prev == "--after" then
      return filter(paths(false), arglead)
    end
    if prev == "--arg" then
      for _, l in ipairs(layers()) do
        if l.type == words[3] then
          return filter(vim.tbl_map(function(p)
            return p .. "="
          end, M.params(l)), arglead)
        end
      end
      return {}
    end
    if prev == "--name" then
      return {}
    end
    return filter({ "--after", "--name", "--arg" }, arglead)
  end
  return {}
end

return M
