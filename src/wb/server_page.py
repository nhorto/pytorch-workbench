"""Self-contained UI for exercising the workbench API."""

DEBUG_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyTorch Workbench</title>
<style>
  :root { color-scheme: dark; font: 15px system-ui, sans-serif; background: #17191e; color: #e7eaf0; }
  body { max-width: 75rem; margin: 2rem auto; padding: 0 1rem; }
  header, .controls, form, #maps { display: flex; flex-wrap: wrap; align-items: end; gap: .75rem; }
  header { justify-content: space-between; align-items: center; }
  section { margin: 1rem 0; border: 1px solid #424753; border-radius: .5rem; padding: 1rem; overflow: auto; }
  h1, h2 { margin: 0 0 .6rem; }
  h2 { font-size: 1.15rem; }
  pre { background: #111318; padding: 1rem; overflow: auto; }
  table { border-collapse: collapse; min-width: 50%; }
  th, td { padding: .3rem .65rem; border-bottom: 1px solid #424753; text-align: left; }
  label { display: grid; gap: .25rem; }
  input, select, button { font: inherit; padding: .35rem .55rem; }
  button { cursor: pointer; }
  #message { color: #ffd091; white-space: pre-wrap; }
  #maps { margin-top: .75rem; }
  canvas { width: 5rem; image-rendering: pixelated; }
  [hidden] { display: none; }
</style>
</head>
<body>
<header><h1>PyTorch Workbench</h1><output id="connection">Connecting…</output></header>
<p id="file"></p>
<p id="message" role="status"></p>
<section>
  <h2>Layers</h2>
  <table><thead><tr><th>Line</th><th>Layer</th><th>Type</th><th>Input</th><th>Output</th></tr></thead>
  <tbody id="layers"></tbody></table>
  <h2>Model code</h2><pre id="code"></pre>
</section>
<section>
  <h2>Edit model</h2>
  <form id="edit">
    <label>Operation <select name="op">
      <option value="set">Set argument</option><option value="add">Add layer</option>
      <option value="remove">Remove layer</option><option value="rename">Rename layer</option><option value="move">Move layer</option>
    </select></label>
    <label data-ops="set remove rename move">Layer path <input name="path" value="conv2"></label>
    <label data-ops="set">Parameter <input name="param" value="out_channels"></label>
    <label data-ops="set">Python value <input name="value" value="64"></label>
    <label data-ops="add move">After layer <input name="after" value="conv1"></label>
    <label data-ops="add">Layer type <input name="type_name" value="BatchNorm2d"></label>
    <label data-ops="add">Arguments (JSON) <input name="args" placeholder='{"eps": "1e-5"}'></label>
    <label data-ops="add">Name (optional) <input name="name"></label>
    <label data-ops="rename">New name <input name="new_name" value="head"></label>
    <button>Apply</button>
  </form>
</section>
<section>
  <h2>History</h2>
  <div class="controls"><button id="undo">Undo</button><button id="redo">Redo</button></div>
  <ol id="history" reversed></ol>
</section>
<section>
  <h2>Runs</h2>
  <div class="controls"><button id="train">Train 200 steps on fake data</button><output id="loss"></output></div>
  <ul id="runs"></ul>
</section>
<section>
  <h2>Feature maps</h2>
  <button id="probe">Probe digit 7</button>
  <div id="maps"></div>
</section>
<script>
const token = __WB_TOKEN__;
const byId = id => document.getElementById(id);
const history = new Map();
const runs = new Map();
let version;

async function request(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json", ...(token ? {"X-WB-Token": token} : {})},
    body: JSON.stringify(body)
  };
  const response = await fetch("/api/" + path, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error || (typeof result.detail === "string" ? result.detail : JSON.stringify(result.detail)));
  }
  return result;
}

async function action(fn) {
  byId("message").textContent = "";
  try { await fn(); }
  catch (error) { byId("message").textContent = error.message; }
}

function showModel(model, code, nextVersion) {
  version = nextVersion;
  byId("file").textContent = model.file;
  byId("message").textContent = model.error?.message || "";
  byId("code").textContent = code;
  byId("layers").replaceChildren(...model.layers.map(layer => {
    const row = document.createElement("tr");
    for (const value of [layer.line, layer.path, layer.type, layer.in, layer.out]) {
      row.insertCell().textContent = Array.isArray(value) ? value.join(" × ") : value ?? "–";
    }
    return row;
  }));
}

function showHistory() {
  byId("history").replaceChildren(...[...history.values()].sort((a, b) => b.time.localeCompare(a.time)).map(entry => {
    const li = document.createElement("li");
    li.textContent = entry.source + " · " + entry.summary + " ";
    const button = document.createElement("button");
    button.textContent = "Revert";
    button.onclick = () => action(() => request("revert/" + entry.id, {base_version: version}));
    li.append(button);
    return li;
  }));
}

function showRuns() {
  byId("runs").replaceChildren(...Array.from(runs, ([name, status]) => {
    const li = document.createElement("li");
    li.textContent = name + " · " + status;
    return li;
  }).reverse());
}

function connect() {
  const url = new URL("/api/live", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  if (token) url.searchParams.set("token", token);
  const socket = new WebSocket(url);
  socket.onmessage = ({data}) => {
    const event = JSON.parse(data);
    if (event.type === "hello") {
      byId("connection").textContent = "Live";
      showModel(event.model, event.model.code, event.version);
      action(async () => {
        const [entries, listing] = await Promise.all([request("history"), request("runs")]);
        entries.forEach(entry => history.set(entry.id, entry));
        listing.runs.forEach(run => runs.set(run.name, run.status));
        showHistory();
        showRuns();
      });
    } else if (event.type === "model") {
      showModel(event.model, event.code, event.version);
    } else if (event.type === "history") {
      history.set(event.entry.id, event.entry);
      showHistory();
    } else if (event.type === "run") {
      runs.set(event.run, event.status);
      showRuns();
    } else if (event.type === "metrics") {
      const last = event.rows.filter(row => row["train/loss"] != null).at(-1);
      if (last) byId("loss").textContent = event.run + " · step " + last.step + " · loss " + last["train/loss"];
    }
  };
  socket.onclose = () => {
    byId("connection").textContent = "Reconnecting…";
    setTimeout(connect, 1000);
  };
}

const form = byId("edit");
function editFields() {
  for (const field of form.querySelectorAll("[data-ops]")) {
    field.hidden = !field.dataset.ops.split(" ").includes(form.elements.op.value);
    field.querySelector("input").disabled = field.hidden;
  }
}
form.elements.op.onchange = editFields;
form.onsubmit = event => {
  event.preventDefault();
  action(async () => {
    const body = Object.fromEntries(new FormData(form));
    if ("args" in body) body.args = JSON.parse(body.args || "{}");
    await request("edit", {...body, base_version: version});
  });
};
editFields();
for (const op of ["undo", "redo"]) {
  byId(op).onclick = () => action(() => request(op, {base_version: version}));
}
byId("train").onclick = () => action(async () => {
  const button = byId("train");
  button.disabled = true;
  try { await request("train", {dataset: "fake", max_steps: 200, log_every: 5}); }
  finally { button.disabled = false; }
});
byId("probe").onclick = () => action(async () => {
  const result = await request("probe?digit=7");
  if (result.error) throw new Error(result.error.message);
  const layer = result.steps.find(step => step.kind === "module");
  const tensor = layer?.outputs.map(id => result.tensors[id]).find(t => t.kind === "maps");
  const maps = byId("maps");
  maps.replaceChildren();
  if (!tensor?.data) { maps.textContent = "No feature maps on the first layer."; return; }
  const [count, height, width] = tensor.data.shape;
  const pixels = atob(tensor.data.b64);
  for (let i = 0; i < count; i++) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.setAttribute("aria-label", layer.path + " channel " + tensor.channels_shown[i]);
    const ctx = canvas.getContext("2d");
    const frame = ctx.createImageData(width, height);
    for (let j = 0; j < width * height; j++) {
      const value = pixels.charCodeAt(i * width * height + j);
      frame.data.set([value, value, value, 255], j * 4);
    }
    ctx.putImageData(frame, 0, 0);
    maps.append(canvas);
  }
});
connect();
</script>
</body>
</html>
"""
