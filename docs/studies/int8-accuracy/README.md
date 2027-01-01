# How accurate OLMoE is in int8

[ADR 0020](../../adr/0020-olmoe-outside-experts.md) makes OLMoE's matrices int8, with one scale for each output and one for each token's input. This compares that model with [the published one](https://huggingface.co/allenai/OLMoE-1B-7B-0125), before attention is written.

## Result

8,192 tokens of the [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) test text, in 32 pieces of 256:

| Model | Loss | Next token right | Same choice as published | Same, where published wins by over 1 |
| --- | --- | --- | --- | --- |
| Published, 32-bit float | 2.443 | 50.0% | | |
| Experts in int8 | 2.459 | 50.0% | 95.1% | 99.7% |
| Experts, attention and output in int8 | 2.471 | 49.6% | 92.8% | 99.6% |

The last column counts the 53% of tokens where the best score is more than 1 above the second.

**int8 is accurate enough.** The loss goes up by 1.1%, and the models mostly differ where the published one is unsure itself. Attention and the output matrix cost less than the experts, so keeping them in float would win back less than half of it.

## How unevenly experts are used

The same run counts how many tokens choose each expert. The busiest one of a layer gets 3.5 times the average, over the 16 layers, from 2.2 to 5.2. The busiest 8 of 64 do 21% to 33% of the work. Every expert was used in every layer. This is for 8,192 tokens of one kind of text; shorter prompts are more uneven.

## The reference run

`tools/olmoe/reference.py` records which tokens the int8 model chooses: 16 after each of 8 prompts, in `tests/olmoe_reference.json`. MoeV has to choose the same ones, but its float parts round differently. That matters more than expected:

- A different rounding moves some int8 values to the next step, that changes the input of the next layer, and so on. After 16 layers it no longer matters how small the first difference was. Random errors of 1e-7 and of 1e-6 change by how much a choice wins by the same amount, 0.2 to 0.3, and so does computing all tokens at once instead of one by one.
- In the recorded runs the largest change is 1.6. A choice counts as **clear** if it wins by twice that, 3.2. That holds for 63 of the 128 choices.
- Where two scores are close, a correct program can choose the other token. With changes of 0.2 to 0.25, about 3 or 4 of the 128 choices should differ, and more than 8 in well under 1% of cases.

So MoeV is given the tokens of the reference, one after the other, and its choice after each is compared. **It passes if all clear choices are the same, and at most 8 of the 128 differ.**

**Result:** at VLEN 256 and at VLEN 1024, MoeV makes the same choice in all 63 clear cases and in 125 of all 128. That is as many different ones as expected. The reference won those three by 0.014, 0.206 and 0.014. The margins differ from the recorded ones by 0.86 at most. The two vector lengths print exactly the same numbers.

`mistakes.py` puts mistakes into the reference model, to see which ones this finds:

| Mistake | Clear choices that differ, of 63 | All that differ, of 128 | Found |
| --- | --- | --- | --- |
| None | 0 | 1 | |
| Attention scores not scaled | 40 | 78 | Yes |
| Scores of the chosen experts add up to 1 | 36 | 78 | Yes |
| Rotated the other way | 46 | 94 | Yes |
| No rotation | 34 | 68 | Yes |
| q not normalized | 53 | 99 | Yes |
| All experts of one layer left out | 0 | 10 | Barely |
| Weakest of the 8 experts left out | 0 | 6 | **No** |

Small mistakes need the small random model. Its runs are in `tests/olmoe_small_reference.json`. With 2 layers, rounding changes its margins by 0.008 at most, and 62 of its 64 choices are clear.

## To repeat it

```sh
pip install torch transformers safetensors pyarrow
tools/olmoe/accuracy.py <folder with the published files> <test-00000-of-00001.parquet> --rows 32 --tokens 256
tools/olmoe/convert.py <folder> olmoe-int8.moev
tools/olmoe/reference.py <folder> tools/olmoe/prompts.json olmoe-int8.moev tests/olmoe_reference.json
docs/studies/int8-accuracy/mistakes.py <folder>
```

The published files take 28 GB of disk. Each command takes 1 to 5 minutes on 4 cores, and the last two need about 9 GB of memory. For the small model, use `random` as the folder and `tools/olmoe/small_prompts.json`. The versions used were PyTorch 2.15.0 and transformers 5.27.1, with revision `9b0c1aa8` of the model and `b08601e0` of the text. The layers come from transformers, and only the matrices and their inputs are rounded.
