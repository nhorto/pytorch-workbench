// The 3D feature-map view. Framework-agnostic: mount it on any element.
//
//   const stage = createStage(el, { onSelect: (path) => ... });
//   stage.setModel(describeJson);   // `wb inspect --json` / GET /api/model (needs its `graph`)
//   stage.setProbe(probeJson);      // `wb probe --json` / GET /api/probe / a training snapshot; null = shapes only
//   stage.select("conv2");          // highlight (yellow) and frame a layer; null clears
//   stage.resize(); stage.dispose();
//
// onSelect gets a module path ("conv1", "block2.shortcut"), or "line:N" for an op that is not
// a module (F.max_pool2d on forward() line N), or null for a click on empty space. select()
// takes the same strings, plus block paths ("block1") and members of a collapsed repeat.
export { createStage } from "./stage";
export type { Stage, StageOptions } from "./stage";
