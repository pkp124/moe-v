# The weights file

`tools/olmoe/convert.py` writes all weights of a model into one file. A program maps it into memory and uses the weights where they are ([ADR 0020](adr/0020-olmoe-outside-experts.md)).

```mermaid
flowchart LR
    h["Header<br/>72 bytes"] --> e["Embeddings"] --> r["Cosines<br/>and sines"] --> l["Layer 0, 1, ..."] --> n["Last<br/>normalization"] --> o["Output<br/>matrix"]
```

All numbers are little-endian. There is no table of contents: the sizes in the header decide where everything is. Every array starts at the next multiple of 64 bytes, and so does the end of the file. The space between is zero.

## Header

| Offset | Type | Field | OLMoE-1B-7B |
| --- | --- | --- | --- |
| 0 | 8 characters | `MOEVOLMO` | |
| 8 | uint32 | Version | 1 |
| 12 | uint32 | Outputs in a panel | 64 |
| 16 | uint32 | `width`: values for each token | 2048 |
| 20 | uint32 | `hidden`: values inside an expert | 1024 |
| 24 | uint32 | `layers` | 16 |
| 28 | uint32 | `heads` | 16 |
| 32 | uint32 | `experts` | 64 |
| 36 | uint32 | Experts for each token | 8 |
| 40 | uint32 | `words`: size of the vocabulary | 50304 |
| 44 | uint32 | `positions`: most tokens in a text | 4096 |
| 48 | uint32 | The token that ends a text | 50279 |
| 52 | uint32 | Zero | 0 |
| 56 | float | Added to the mean of squares in normalization | 0.00001 |
| 60 | 4 bytes | Zero | 0 |
| 64 | uint64 | Size of the file in bytes | |

## Arrays

In this order. A **matrix** is two arrays: its scales, `float[outputs]`, and its int8 panels, `[panel][input][64]`, as in `moev/panels.h`. The last panel is filled up with zeros.

| Array | Shape |
| --- | --- |
| Embeddings | `float[words][width]` |
| Cosines | `float[positions][width / heads / 2]` |
| Sines | the same |
| **For each layer:** | |
| Normalization before attention | `float[width]` |
| Matrices q, k, v, o | `width` outputs, `width` inputs |
| Normalization of q | `float[width]` |
| Normalization of k | `float[width]` |
| Normalization before the experts | `float[width]` |
| Router | `float[width][experts]` |
| For each expert, matrices gate and up | `hidden` outputs, `width` inputs |
| and matrix down | `width` outputs, `hidden` inputs |
| **After the last layer:** | |
| Normalization | `float[width]` |
| Output matrix | `words` outputs, `width` inputs |

The cosine and sine at `[p][i]` are those of the angle p / theta^(2i / head width). They rotate values i and i + half of a head.

## Loading it

`moev_model_load()` in `moev/model.h` gets the address and the size of a file in memory, which must be aligned to 64 bytes. It reads only the header and sets pointers into the file, so a large model loads as fast as a small one. The caller provides a little memory that describes the layers and experts: about 100 kB for OLMoE.

| Result | When |
| --- | --- |
| `MOEV_ERR_FILE` | The address is not aligned, the first characters, version, panel width or a zero field are wrong, or the arrays don't end exactly where the file ends |
| `MOEV_ERR_SHAPE` | The sizes don't make a model: one is 0 or too large, `width` can't be divided into pairs for each head, a token uses more experts than there are, the end token isn't in the vocabulary, or the number added in normalization isn't above 0 |

It doesn't look at the weights or the zeros between arrays, because that would read the whole file. To find damage there, compare the SHA-256 that the converter prints.

A loaded model runs with `moev_model_forward()`. `tests/next_tokens.c` is a program that does so for given texts.

## Making it

```sh
pip install numpy safetensors
tools/olmoe/convert.py <folder with the published files> olmoe-int8.moev
tools/olmoe/convert.py random small.moev    # a small random model, for tests
```

The converter reads one matrix at a time, so it needs little memory. It refuses models that MoeV would compute wrongly, tensors that don't fit the config, and values that are infinite or not a number.
