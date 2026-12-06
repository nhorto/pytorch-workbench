/** tests/fixtures/model.py and the server's answers about it (trimmed from real responses). */
import type { HistoryEntry, ModelResponse } from "../api/types";

export const MODEL = `import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(32 * 6 * 6, 10)

    def forward(self, x):          # x: [1, 28, 28]
        x = F.relu(self.conv1(x))  # [16, 28, 28]
        x = F.max_pool2d(x, 2)     # [16, 14, 14]
        x = F.relu(self.conv2(x))  # [32, 12, 12]
        x = F.max_pool2d(x, 2)     # [32, 6, 6]
        x = torch.flatten(x, 1)    # [1152]
        x = self.dropout(x)
        x = self.fc1(x)            # [10]
        return x
`;

/** POST /api/edit {op: "set", path: "conv2", param: "out_channels", value: 64}: the code. */
export const SET_CONV2_64 = MODEL
  .replace("nn.Conv2d(16, 32, kernel_size=3)", "nn.Conv2d(16, 64, kernel_size=3)")
  .replace("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(64 * 6 * 6, 10)")
  .replace("# [32, 12, 12]", "# [64, 12, 12]")
  .replace("# [32, 6, 6]", "# [64, 6, 6]")
  .replace("# [1152]", "# [2304]");

export const V1 = "sha256:cd7c9d87746a8bf2486c963799e165e104c2edcb4c0662b3222dbb79ea8d2654";
export const V2 = "sha256:35ebe3edbdbf1c94a38a99431eefe406bf96a1d28a6dc21f6daaa0397646e0b4";
export const V3 = "sha256:773502f54557a0d871524b178277741012af5835db8723f973866eb5277e810f";

const layer = (path: string, type: string, line: number, call: number, out: number[]) => ({
  path, type, qualname: `torch.nn.${type}`, known: true, container: false, code: "", line, end_line: line,
  args: [], signature: [], calls: [call], in: null, out, params: 0,
});

export function modelResponse(code = MODEL, version = V1): ModelResponse {
  return {
    class: "Net",
    class_line: 6,
    classes: ["Net"],
    input_shape: [1, 28, 28],
    inputs: [{ name: "x", shape: [1, 28, 28], dtype: "float32" }],
    output_shape: [10],
    total_params: 16330,
    layers: [
      layer("conv1", "Conv2d", 9, 15, [16, 28, 28]),
      layer("conv2", "Conv2d", 10, 17, [32, 12, 12]),
      layer("dropout", "Dropout", 11, 20, [1152]),
      layer("fc1", "Linear", 12, 21, [10]),
    ],
    forward: [
      { line: 15, code: "x = F.relu(self.conv1(x))", shape: [16, 28, 28] },
      { line: 20, code: "x = self.dropout(x)", shape: [1152] },
    ],
    mismatches: [],
    skipped: [],
    error: null,
    file: "C:\\tmp\\model.py",
    code,
    version,
  };
}

export function entry(id: string, source: string, summary: string, before: string, after: string): HistoryEntry {
  return { id, time: "2026-12-06T09:16:44-05:00", source, summary, before, after };
}

/** A fetch that answers from a list of handlers, in order, and records the requests. */
export function fakeFetch(handlers: Array<(url: string, body: any) => { status?: number; json: unknown }>) {
  const calls: Array<{ method: string; url: string; body: any; headers: Record<string, string> }> = [];
  const fn = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ method: init?.method ?? "GET", url, body, headers: (init?.headers ?? {}) as Record<string, string> });
    const handler = handlers.shift();
    if (!handler) throw new Error(`unexpected request ${url}`);
    const { status = 200, json } = handler(url, body);
    return new Response(JSON.stringify(json), { status, headers: { "Content-Type": "application/json" } });
  };
  return { fetch: fn as typeof fetch, calls };
}
