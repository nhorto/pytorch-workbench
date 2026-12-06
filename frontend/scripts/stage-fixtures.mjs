// Regenerates the stage's dev fixtures (frontend/src/stage/fixtures/) with the real `wb` CLI.
//
//   node scripts/stage-fixtures.mjs            # uses ../.venv's wb, or WB=/path/to/wb
//
// For each test model: `wb inspect --json` (describe + graph) and `wb probe --json` (real
// activations, small size budget). Plus a 60-layer CNN probed under a tight budget (so some
// tensors are dropped) and three probe snapshots of a short `wb train --dataset fake` run.
// Absolute paths in the output are made relative so the fixtures don't depend on this machine.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync, copyFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, "..", "..");
const out = join(repo, "frontend", "src", "stage", "fixtures");
const models = join(repo, "tests", "fixtures");
const wb = process.env.WB || [join(repo, ".venv", "Scripts", "wb.exe"), join(repo, ".venv", "bin", "wb")].find(existsSync);
if (!wb) throw new Error("wb not found: create the venv (see README) or set WB");

function run(args) {
  return execFileSync(wb, args, { encoding: "utf8", maxBuffer: 64 << 20 });
}

/** Compact JSON with machine-specific absolute paths made relative to `root`. */
function clean(text, root) {
  const prefix = root.replace(/\\/g, "/").toLowerCase() + "/";
  const fix = (v) => {
    if (typeof v === "string") {
      const s = v.replace(/\\/g, "/");
      return s.toLowerCase().startsWith(prefix) ? s.slice(prefix.length) : v;
    }
    if (Array.isArray(v)) return v.map(fix);
    if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, fix(x)]));
    return v;
  };
  return JSON.stringify(fix(JSON.parse(text))) + "\n";
}

function save(name, text, root = repo) {
  writeFileSync(join(out, name), clean(text, root));
  console.log("wrote", name);
}

mkdirSync(out, { recursive: true });

const fixtures = [
  ["model", "model.py", []],
  ["resnet_tiny", "resnet_tiny.py", []],
  ["tiny_transformer", "tiny_transformer.py", []],
  ["tiny_gpt", "tiny_transformer.py", ["--class", "TinyTransformer"]],
  ["masked_tokens", "masked_tokens.py", []],
  // the other test models, so the stage is checked against every one of them
  ["twobranch", "twobranch.py", []],
  ["seqnet", "seqnet.py", []],
  ["rgbnet", "rgbnet.py", []],
  ["notebook", "notebook.py", []],
];
for (const [name, file, extra] of fixtures) {
  const f = join(models, file);
  save(`${name}.describe.json`, run(["inspect", "-f", f, "--json", ...extra]));
  save(`${name}.probe.json`, run(["probe", "-f", f, "--json", "--max-bytes", "200k", ...extra]));
}

// A 60-layer plain CNN (the same model as tests/test_probe.py's deep_model) under a tight
// budget, so the stage has to show "values hidden to save space".
const tmp = mkdtempSync(join(tmpdir(), "wb-stage-"));
try {
  const lines = ["import torch.nn as nn", "import torch.nn.functional as F", "", "", "class Deep(nn.Module):",
    "    def __init__(self):", "        super().__init__()", "        self.c0 = nn.Conv2d(1, 16, 3, padding=1)"];
  for (let i = 1; i < 60; i++) lines.push(`        self.c${i} = nn.Conv2d(16, 16, 3, padding=1)`);
  lines.push("        self.fc = nn.Linear(16, 10)", "", "    def forward(self, x):  # x: [1, 32, 32]");
  for (let i = 0; i < 60; i++) lines.push(`        x = F.relu(self.c${i}(x))`);
  lines.push("        x = x.mean((2, 3))", "        return self.fc(x)", "");
  const deep = join(tmp, "deep.py");
  writeFileSync(deep, lines.join("\n"));
  save("deep60.describe.json", run(["inspect", "-f", deep, "--json"]), tmp);
  save("deep60.probe.json", run(["probe", "-f", deep, "--json", "--max-bytes", "120k"]), tmp);

  // Training snapshots: step 0, 20 and 40 of a short run on offline fake data.
  const model = join(tmp, "model.py");
  copyFileSync(join(models, "model.py"), model);
  run(["train", "-f", model, "--dataset", "fake", "--max-steps", "40", "--checkpoint-every", "20",
    "--eval-every", "20", "--name", "scrub", "--probe-max-bytes", "200k"]);
  const probes = join(tmp, "runs", "scrub", "probes");
  for (const f of readdirSync(probes).filter((f) => /^step-\d+\.json$/.test(f)).sort()) {
    save(`train.${f}`, readFileSync(join(probes, f), "utf8"), tmp);
  }
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
