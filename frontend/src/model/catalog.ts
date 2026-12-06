/**
 * Layer types offered by "Add layer". Input sizes (in_channels, num_features, in_features,
 * normalized_shape, ...) and a missing kernel_size are filled in by the engine from the
 * previous layer's output (src/wb/edits.py build_call), so a type alone is usually enough.
 * `params` are the arguments worth offering as fields; any other parameter can be typed in.
 * A type already used in the model also gets its full signature from describe().
 */
export interface CatalogEntry {
  type: string;
  group: string;
  params: string[];
}

export const LAYER_CATALOG: CatalogEntry[] = [
  { type: "Conv2d", group: "Convolution", params: ["out_channels", "kernel_size", "stride", "padding"] },
  { type: "Conv1d", group: "Convolution", params: ["out_channels", "kernel_size", "stride", "padding"] },
  { type: "ConvTranspose2d", group: "Convolution", params: ["out_channels", "kernel_size", "stride"] },
  { type: "MaxPool2d", group: "Pooling", params: ["kernel_size", "stride"] },
  { type: "AvgPool2d", group: "Pooling", params: ["kernel_size", "stride"] },
  { type: "AdaptiveAvgPool2d", group: "Pooling", params: ["output_size"] },
  { type: "BatchNorm2d", group: "Normalization", params: ["eps", "momentum"] },
  { type: "BatchNorm1d", group: "Normalization", params: ["eps", "momentum"] },
  { type: "LayerNorm", group: "Normalization", params: ["eps"] },
  { type: "GroupNorm", group: "Normalization", params: ["num_groups"] },
  { type: "ReLU", group: "Activation", params: [] },
  { type: "GELU", group: "Activation", params: [] },
  { type: "SiLU", group: "Activation", params: [] },
  { type: "LeakyReLU", group: "Activation", params: ["negative_slope"] },
  { type: "Sigmoid", group: "Activation", params: [] },
  { type: "Tanh", group: "Activation", params: [] },
  { type: "Dropout", group: "Regularization", params: ["p"] },
  { type: "Dropout2d", group: "Regularization", params: ["p"] },
  { type: "Linear", group: "Dense", params: ["out_features", "bias"] },
  { type: "Flatten", group: "Shape", params: [] },
  { type: "Identity", group: "Shape", params: [] },
];
