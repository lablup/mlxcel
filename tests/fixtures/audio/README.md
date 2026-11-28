# Audio fixtures

| File | Content | Source | License |
|---|---|---|---|
| `tone.flac`, `tone.mp3`, `tone.wav` | One 0.25 s 440 Hz tone, encoded three ways, for the container decoders (#1523) | Generated for this repository | Apache-2.0 (this repository) |
| `speech.flac` | 10.4 s English read speech, 16 kHz mono 16-bit FLAC | `1.flac` of the Hugging Face dataset [`Narsil/asr_dummy`](https://huggingface.co/datasets/Narsil/asr_dummy), the clip the `LiquidAI/d1-omni-600M` README uses; an utterance from the [LibriSpeech ASR corpus](https://www.openslr.org/12) (V. Panayotov, G. Chen, D. Povey, S. Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

`speech.flac` is committed unmodified. The d1-omni speech parity tests (`src/decision/d1_omni/`) and `tests/fixtures/decision/generate_d1_omni_fixture.py` read it.

SHA-256:

```text
30885601173f96b0d8ddd020dc959b055c6c1582b85a33e3fcab8c4b08ed94c2  speech.flac
```
