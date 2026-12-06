// probeMismatch on real engine output: a snapshot is drawn only on the model it was made from.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { probeMismatch } from "./compat";
import type { Describe, Probe } from "./types";

const dir = join(__dirname, "fixtures");
const read = <T>(name: string): T => JSON.parse(readFileSync(join(dir, `${name}.json`), "utf8")) as T;
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T;

describe("probeMismatch", () => {
  it("accepts a training snapshot of the same model, and every model's own probe", () => {
    expect(probeMismatch(read("model.describe"), read("train.step-000040"))).toBeNull();
    for (const name of ["model", "resnet_tiny", "tiny_transformer", "tiny_gpt", "masked_tokens", "deep60", "twobranch", "seqnet", "rgbnet", "notebook"]) {
      expect(probeMismatch(read(`${name}.describe`), read(`${name}.probe`)), name).toBeNull();
    }
    expect(probeMismatch(null, read("model.probe"))).toBeNull();
    expect(probeMismatch(read("model.describe"), null)).toBeNull();
  });

  it("refuses another class", () => {
    expect(probeMismatch(read("resnet_tiny.describe"), read("model.probe"))).toMatch(/class Net, but the code now defines ResNetTiny/);
  });

  it("names the layers whose shapes changed since the snapshot", () => {
    const desc = clone(read<Describe>("model.describe"));
    for (const n of desc.graph!.nodes) if (n.module === "conv2") n.shape = [64, 12, 12];
    expect(probeMismatch(desc, read<Probe>("train.step-000000"))).toBe(
      "The model changed since this snapshot: conv2 was 32×12×12, now 64×12×12.");
  });

  it("notices layers added or removed, and a changed input", () => {
    const desc = clone(read<Describe>("model.describe"));
    const g = desc.graph!;
    g.nodes = g.nodes.filter((n) => n.module !== "dropout");
    g.nodes.push({ ...g.nodes.find((n) => n.module === "conv1")!, id: "n99", name: "bn1", module: "bn1", type: "BatchNorm2d" });
    g.inputs = [{ name: "x", shape: [1, 32, 32], dtype: "float32" }];
    const msg = probeMismatch(desc, read<Probe>("model.probe"))!;
    expect(msg).toContain("input x was 1×28×28, now 1×32×32");
    expect(msg).toContain("dropout is no longer in the code");
    expect(msg).toContain("bn1 is new since this snapshot");
  });
});
