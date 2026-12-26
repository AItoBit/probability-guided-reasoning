# How the controller works

The section and equation numbers refer to [Wang et al., arXiv:2612.29759v1](https://arxiv.org/abs/2612.29759v1).

## Readouts

A session holds a question and its current token prefix. Each readout appends a short query to a temporary copy of the key/value cache and scores single-token option letters. The generation cache and random generator remain untouched. This implementation copies the cache separately for each query. Copying can be expensive on long prefixes.

- The answer query maps candidates and a final "None of the above" option to distinct labels. A softmax over the corresponding next-token logits yields an answer distribution. Only explicit candidates can trigger early success.
- The path query asks if continuation will succeed and normalizes over the two letters for yes and no. The query contains no candidate list. For closed questions the original question prefix still contains the offered options.
- The initial read uses up to four distinct cyclic orders, later reads up to two. Closed options retain their letters. Open options receive positional letters. Each read is mapped back to answer identity before averaging logits and applying a final softmax. This equals averaging log probabilities and renormalizing because each log normalizer is common to all candidates.

## Candidate preparation

Closed questions accept up to 25 different uppercase letters. The extra letter is reserved for missing answers. For open questions the model completes a short answer prefix at temperature 1.0, up to 32 tokens per sample by default. Boxed answers are clustered by exact stripped string. No numeric equivalence, unit conversion or symbolic algebra is applied.

Before the first path, return the highest-probability candidate if it reaches the success threshold. Otherwise retain the shortest descending prefix whose probabilities sum to at least $\rho$ (Eq. 4). When the missing-answer mass makes this impossible, keep all explicit options. Ties follow input order.

For closed questions the next prompt contains only retained options. Open candidates are shown in readouts and the model reasons from the question. Finished open answers update the retained cluster counts for subsequent reads. If the pool is full, an infrequent new answer may fall outside the next readout but still receive fusion credit on the path that discovered it.

## Budget and stopping

The default checkpoint offsets are 256, 512, 768, 1024, 1536, 2048, 2560, 3072 and 3584. The default sampling temperature is 0.7 with top-p 0.8 and top-k 20. Greedy generation uses a temperature of zero.

At each unfinished checkpoint, apply Eq. 5 in order.

1. If any explicit answer has probability at least 0.70, record the path and stop it.
2. Otherwise, if path probability is below 0.20, drop that path and allow a retry.
3. Otherwise continue, or use the current distribution if the total budget has run out.

At EOS or the per-path limit, parse the last complete boxed expression. A matching option letter takes precedence over unique exact option text. If parsing fails and budget remains, prefill a forced answer prefix and make one short greedy completion. Record the terminal probabilities even if the answer is still missing. A natural end is a completed path, so intervention thresholds apply only while the path is unfinished.

A sampled EOS costs one token. Readout queries, question prefills and the forced prefix are not sampled. The global budget includes all sampled tokens. A retry limit of four times the requested path count protects a run from repeated failures. Both limits are configurable.

## Fusion

For a candidate $c$, use the raw score from Eq. 6.

$$
q(c) = \sum_{i \in \mathrm{valid}} p_i^{\mathrm{path}} \, p_i^{\mathrm{ans}}(c)
$$

Each valid path contributes exactly once, at its final read. If a parsed terminal answer is absent from that path's candidate list, it receives the path's missing-answer probability. Unassigned missing-answer mass is left unused. Scores are weighted sums and need not sum to one. The largest score wins, with ties resolved by first appearance. If every path failed or all scores are zero, return the initial best explicit candidate, or abstain when none exists.

## Calibration

The collection command runs complete paths with the reader off. For open questions it pools quick and completed answers for each question. Training uses the saved prompt and re-tokenizes sampled text. Each trace records two independent labels.

- The gold candidate letter, or null if absent, supervises the answer distribution. With probability 0.1 the training code hides the gold candidate from the answer query and targets the missing-answer label.
- A Boolean marks whether the completed path reached the reference answer. This supervises the path distribution at every position.

The trainer uses the start, two random interior token positions and the end, or all positions on shorter paths. At each position it sums categorical answer cross-entropy and binary path cross-entropy (Eq. 9). With no explicit candidates the answer loss is zero. It averages over positions and paths, with sequential gradient accumulation and random sampling with replacement.

The reader attaches low-rank updates to supported attention and MLP linear projections. Its gate opens only during temporary query forwards. The backbone stays frozen and generation uses the original weights. Default settings follow Section 5.1 with rank 32, alpha 128, AdamW, learning rate 0.0001, batch size 32 and 600 steps. Saved safetensors files contain the adapter and its projection layout. Use the same model and tokenizer for collection, training and inference.

## Extending the backend

Implement the Backend and Session protocols in [types.py](../src/pgr/types.py). A query must return finite logits in the requested label order without changing generation state. A generation chunk must report its exact token count, filling its allocation unless it hit a stop condition. Optional format_prompt and native_query_logits methods support chat templates and adapter-free baseline verification.

The provided backend targets single-device, full-attention causal text models with a copyable Transformers KV cache and distinct single-token option letters. Check the target projection names in [lora.py](../src/pgr/lora.py) before calibrating a new architecture. Sharded, quantized and multimodal models have not been validated.
