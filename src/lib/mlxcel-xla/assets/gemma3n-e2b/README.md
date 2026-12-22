# Gemma 3n E2B config fixture (#4247)

`config.json` is the config of `mlx-community/gemma-3n-E2B-it-4bit`, trimmed to the text model and its affine 4-bit `group_size` / `bits`. No value was changed. It lets `gemma3n_cuda_decode_compiles` (`src/iree_decode_flags_tests.rs`) compile the full-width CUDA decode graph on a host without the checkpoint. The emitted graph was byte-identical to the one from the checkpoint directory.

The trimmed file omits the audio and vision configs, the per-tensor quantization flags and the generation defaults. When the emitter starts to read one of those, add it here. Set `GEMMA3N_MODEL_DIR` to run the test on a real checkpoint directory.
