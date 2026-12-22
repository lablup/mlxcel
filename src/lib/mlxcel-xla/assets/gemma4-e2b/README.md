# Gemma 4 E2B config fixture (#4247)

`config.json` is the config of the MLX 4-bit conversion `gemma-4-e2b-it-4bit`, trimmed to the text model and its affine 4-bit quantization block. No value was changed. It lets `gemma4_e2b_cuda_decode_compiles` (`src/iree_decode_flags_tests.rs`) compile the full-width CUDA decode graphs on a host without the checkpoint; the tiny `gemma4-e2b-tiny` fixture compiles either way, so it cannot catch the failure. The emitted graphs were byte-identical to the ones from the checkpoint directory.

The trimmed file omits the audio and vision configs and the generation defaults. When the emitter starts to read one of those, add it here. Set `GEMMA4_E2B_MODEL_DIR` to run the test on a real checkpoint directory.
