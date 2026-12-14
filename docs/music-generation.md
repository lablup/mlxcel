# Music generation

`mlxcel generate-music` and `POST /v1/audio/music` turn a description, and lyrics if you have them, into a 48 kHz stereo WAV file. One model family is supported: ACE-Music-V1-Flash.

The checkpoint holds three models that run one after another. A language model writes a plan, then a score in ABC notation, then music tokens, 25 for each second. A diffusion transformer turns the tokens into latents in one pass over the whole song, and a decoder turns the latents into audio. The file is written when the song is complete.

**License.** The weights have their own license, the [ACE Music v1 Flash Community License Agreement](https://huggingface.co/mlx-community/ACE-Music-V1-Flash-8bit/blob/main/LICENSE). Whoever runs or serves them must check it. mlxcel contains no weights, and downloads them only when you name the repository.

## Checkpoints

| Repository | Language models |
|------------|-----------------|
| [`mlx-community/ACE-Music-V1-Flash-8bit`](https://huggingface.co/mlx-community/ACE-Music-V1-Flash-8bit) | `lm` (8-bit) |
| `ACE-Music/ACE-Music-V1-Flash` | `lm` (bfloat16), `lm-mlx-8bit`, `lm-mlx-4bit` |

`lm` is the default; `--lm-variant` selects another. The directories `lm-int8`, `lm-int4`, `lm-fp8` and `lm-mxfp8` are vLLM formats that mlxcel does not read. The two text encoders of the diffusion transformer run at the precision of the language model. The `drafter/` directory is not used.

Only the 8-bit conversion has been run. Every file that is missing from a checkpoint is named in one error before anything is loaded.

## Command line

```bash
# An instrumental.
mlxcel generate-music -m mlx-community/ACE-Music-V1-Flash-8bit \
  -p "a warm instrumental jazz trio with piano, upright bass and brushed drums" \
  --duration 60 --seed 42 -o trio.wav

# A song with lyrics.
mlxcel generate-music -m mlx-community/ACE-Music-V1-Flash-8bit \
  -p "a calm folk song with acoustic guitar and a soft female voice" \
  --lyrics-file lyrics.txt --language en --duration 60 -o folk.wav
```

| Option | Meaning |
|--------|---------|
| `-m, --model` | Checkpoint directory or repository id. |
| `-p, --prompt` | Description of the song. Required. |
| `--lyrics`, `--lyrics-file` | Lyrics, with section tags such as `[Verse]`. Without lyrics the song is an instrumental. Prompt and lyrics together may have 4,096 characters. |
| `--duration` | Seconds, 0.08 to 600. The model decides when omitted. |
| `--bpm` | 0.08 to 300. |
| `--key`, `--time-signature` | For example `"F# minor"` and `3`. |
| `--language` | Language code of the lyrics, such as `en`. Taken from the plan when omitted. |
| `--seed` | Drawn at random, and printed before the work starts, when omitted. |
| `--no-score` | Skip the score. |
| `--score-file` | Use this ABC score, at most 256 KiB, instead of one the model writes. |
| `--steps` | Solver intervals of the diffusion transformer, 1 to 100, default 15. |
| `--loop-depth` | How often the language model repeats its middle layers: 1, 2 or 3. Defaults to the checkpoint's setting, 2. |
| `--lm-variant` | Language model directory. |
| `-o, --output` | WAV path, by default `outputs/music-<seed>.wav`. |
| `--estimate-memory`, `--force` | Estimate the memory first and stop when the song does not fit; `--force` continues anyway. |

The command prints the seed, the plan, the score, the number of music tokens, the time of each stage, the loudness of the decoded audio with the gain applied to it, and the peak memory.

Good to know:

- The song has `music tokens * 1920` samples per channel. It can be shorter than requested, because the model may end it early.
- The values you give are written into the plan. The model writes the rest of the plan itself.
- The language model reads at most 4,096 characters of the block that holds the description, the lyrics and their headings, as the original does. A request close to the limit therefore loses its last characters there.
- If neither the request nor the plan names the language of the lyrics, the command stops with an error that asks for `--language`.
- The same request, seed and checkpoint give the same music tokens on the same machine, on the command line and through the server.

## Server

```bash
# Next to a chat model.
mlxcel-server -m <chat model> --music-model mlx-community/ACE-Music-V1-Flash-8bit

# Alone.
mlxcel serve --music-model mlx-community/ACE-Music-V1-Flash-8bit --port 8080
```

Without `-m` the music checkpoint is the served model, under the same rules as [image-only serving](image-generation.md#image-only-mode): chat, completion and tokenizer routes answer `501`, and `/v1/models` lists the id with the `music` capability. A checkpoint that does not load stops the server at startup.

| Flag | Variable | Default | Meaning |
|------|----------|---------|---------|
| `--music-model` | `MLXCEL_MUSIC_MODEL` | unset | Checkpoint directory or repository id. |
| `--music-lm-variant` | | `lm` | Language model directory. |
| `--music-loop-depth` | | checkpoint | 1, 2 or 3. It fixes the cache layout, so it is not a request field. |
| `--music-request-timeout-secs` | `MLXCEL_MUSIC_REQUEST_TIMEOUT_SECS` | `1800` | Longest time from request to reply, waiting included. |
| `--audio-queue-depth` | `MLXCEL_AUDIO_QUEUE_DEPTH` | `8` | Requests that may wait. |

`mlxcel serve --estimate-memory` includes the music model, sized for the longest song.

### `POST /v1/audio/music`

`/audio/music` is an alias. The body is JSON; a field that is not in this table is an error.

| Field | Type | Meaning |
|-------|------|---------|
| `prompt` | string | Required. |
| `lyrics` | string | As `--lyrics`. |
| `duration`, `bpm` | number | As the options, with the same limits. |
| `key`, `time_signature`, `language` | string | As the options. |
| `seed` | integer | Random when omitted. |
| `use_score` | boolean | `false` skips the score. Default `true`. |
| `score` | string | An ABC score, at most 256 KiB. |
| `steps` | integer | 1 to 100, default 15. |
| `model` | string | When given, it must be the served model id. |

```bash
curl http://localhost:8080/v1/audio/music -H 'Content-Type: application/json' -D - -o trio.wav \
  -d '{"prompt": "a warm instrumental jazz trio", "duration": 60, "seed": 42}'
```

The reply is `audio/wav`. `x-mlxcel-seed` holds the seed, and `x-mlxcel-music-tokens` the number of music tokens.

| Status | Reason |
|--------|--------|
| 400 | A field is missing, unknown or out of range. All of these are found before any model work, except lyrics whose language is not known after the plan. |
| 413 | The body is larger than 2 MiB. |
| 500 | The model failed. |
| 501 | No music model is loaded. |
| 503 | The queue is full, or the server is shutting down. |
| 504 | The timeout passed. |

Songs are made one at a time. A client that disconnects, and a request that times out, cancel their song: the work stops before the next token, solver evaluation, or chunk of the decoder or the loudness stage, and a request that was still waiting never starts. When the queue is full, a request that was cancelled while it waited makes room for a new one, which waits behind the others. The log has one line for each, with the stage it stopped in.

When the model's score is cut or left out, or a plan has to be written again, the song is still made. The command prints a warning after the song; the server writes it to its log and not to the reply.

## Loudness

A finished song is brought to -16 LUFS, as the original does it. The integrated loudness of the decoded audio is measured as ITU-R BS.1770 describes, and one gain for the whole song moves it to -16 LUFS. A soft clip at four times the sample rate then bends what is above -2 dB of full scale towards -0.01 dB. It only lowers peaks, so a song with many of them can end a little under -16 LUFS. The resampling around the clip also removes what is above about 22.8 kHz.

A song with nothing above -70 LUFS is taken as silent and gets no gain. The command then prints `measured loudness: below -70 LUFS, gain: 1.0000`. There is no option to turn this step off.

The file has 16-bit samples, where the original writes 24-bit ones.

## Time and memory

Measured on a Mac Studio (M3 Ultra, 512 GB) with the 8-bit checkpoint and the default settings:

| | 60 s instrumental | 600 s instrumental |
|---|---|---|
| Music tokens | 1,475 (59.0 s) | 15,000 (600.0 s) |
| Plan | 1.8 s | 1.8 s |
| Score | 8.1 s | 66.8 s |
| Music | 10.8 s | 114.4 s |
| Diffusion transformer | 4.2 s | 51.1 s |
| Decoder | 4.3 s | 42.1 s |
| Peak memory (MLX) | 8.9 GiB | 9.8 GiB |
| `--estimate-memory` | 10.2 GiB | 11.6 GiB |

The server's default timeout of 1,800 s is more than six times what the longest song took here. Raise `--music-request-timeout-secs` on a slower machine, or when several songs wait for each other: the time in the queue counts.

The models stay loaded between songs.

**Whole-song mode holds the reply in memory.** The server builds the whole WAV before it sends the first byte, so a finished reply stays in memory until the client has read it: 115 MB for a 600 s song (600 s at 48 kHz, two channels, 16 bits), 11.5 MB for 60 s. While the WAV is encoded, the 230 MB of 32-bit samples it comes from exist too, for a moment. This is separate from the model memory above and counts once for each reply that is waiting to be read, so many slow clients can hold many songs. The queue limit does not cover it, because a request leaves the queue when its song starts. Streaming the audio while it is decoded would remove this limit; the whole-song mode does not.

## Code

| Module | Content |
|--------|---------|
| `src/musicgen/{pipeline,registry,probe,run}.rs` | Request, result, family trait and table, detection, checks. They name no model. |
| `src/musicgen/ace_music/` | The ACE-Music family: checkpoint layout, language model stages, diffusion transformer, decoder, memory estimate. |
| `src/commands/generate_music.rs` | The command. |
| `src/audio/loudness.rs`, `src/audio/soft_clip.rs` | Loudness measurement and soft clip. They name no model. |
| `src/server/music_model.rs`, `src/server/routes/music.rs` | The server's model and route, on the audio worker (`src/server/audio_worker.rs`). |

To add a family, implement `MusicGenerationModel`, add a row to `FAMILIES` in `src/musicgen/registry.rs`, and add the family to `STANDALONE_ARCHITECTURE_FAMILIES` in `src/models/registry.rs`.
