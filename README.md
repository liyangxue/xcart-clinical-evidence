# Clinical evidence selection in longitudinal records

This repository contains the research code for two related questions. In X-CART, does the answer describe the patient's state on the requested date? In EHRNote-ChatQA, what happens to answer and source accuracy when a model reads fewer words from the same selected sections?

## Run the example

From the repository root, use Python 3.11 or 3.12. The example and tests use the Python standard library. They require no accounts, model downloads or clinical data.

```sh
python3 -B example.py
python3 -B -m unittest discover -s tests
```

The example asks about a multicolored notebook. It uses invented scores and counts characters so that the entire example runs on a CPU without a tokenizer. It prints the whole and shortened inputs, then scores two illustrative sets of answers. In the second set the source choice changes from correct to incorrect. One pair is lost even though the answer to the content question stays correct.

## The fixed-section comparison

The unit of analysis is a content question followed by a question about its source. A pair is correct only if both choices match the original answer key. The primary comparison uses 341 pairs from 40 complete conversations, with two rankings for each of four readers. The separate 180-patient analyses use 1,465 pairs and two readers.

1. **Rank sections.** Hybrid (C) combines a BM25 lexical ranking and a MedCPT embedding ranking. Hybrid plus reranking (CR_RRF) combines the hybrid ranking with the Qwen reranker ranking. Each fusion sums reciprocal ranks with an offset of 60. Ties resolve in document order.
2. **Choose whole sections.** Add sections in rank order and measure the rendered evidence after each proposed addition. Preserve the selected content sections for the source turn. Display sections in chart order.
3. **Trim within the same sections.** Score sentences with BM25. Retain the best matching sentence and its immediate neighbors. Keep a section whole if it contains at most three sentences or has no positive match. The source turn also keeps the preceding content spans from its own condition. Leave freed space unused. The paired comparison verifies parent identities, original offsets and reconstruction. It requires a change on each studied turn.
4. **Ask and score.** The reader sees the current evidence, previous questions and its own earlier answers. Each condition has its own history. The constrained response is one uppercase letter from A through E. Missing or invalid answers remain in the denominator. Answer keys enter only in offline scoring.

The 4,096-token cap applies to rendered **evidence** counted by the reference Qwen tokenizer without special tokens. Complete input uses the reader's native template and includes the question, options, instructions and history. Equal evidence caps can produce different total input costs. See [budget accounting](rag_compare/budget.py).

### Interfaces for authorized local data

[The example](example.py) shows the exact input dictionaries. Convert each complete conversation to the fields checked by [validate_sample](chatqa/adapter.py). Keep the original note order, dates, text and character offsets. Keep the answer key separate. Use opaque sample and source identifiers unique within the run.

| Step | Entry point |
| --- | --- |
| Plan retrieval | `chatqa.auxiliary.build_auxiliary_plan` takes an answer-free document with a `samples` list and the three tokenizers keyed by `PINS`. |
| Score sections | `runtime.auxiliary` tokenizes each item and evaluates preloaded local encoders or a reranker. `rag_compare.assets.build_ranking_inputs` combines saved embeddings and reranker scores for one sample and turn. |
| Build matched inputs | `comparison.fixed_sections` takes one sample, score rows keyed by turn ID, a reference token-count function and the ranking name. |
| Run one conversation | `engine.inference.prepare` opens a local tokenizer. `run_arm` runs one condition on CUDA, with a fresh history and no repair pass. A generation failure stops that conversation. |
| Compare | `paired.compare` takes samples, a separate key and two output dictionaries. It counts rescues and harms and bootstraps mean within-patient changes in percentage points. The pair-count difference and mean patient change use different denominators. |
| Inspect spans | `audit.py` implements outcome-stratified selection for the original 40 conversations and computes intersections using half-open character offsets. A visible sentence still requires a judgment of whether it supports the answer. |

For the study token count, pass a function equivalent to `lambda text: len(reference_tokenizer.encode(text, add_special_tokens=False))`. The ranking input for each turn includes the sample and turn IDs and a complete score map keyed by section ID for each retrieval channel in use. Section IDs come from `chatqa.views.build_units`.

The reader profiles in [config/profiles](config/profiles) give model IDs, revisions, package versions and decoding settings. The four keys are `QWEN3_4B`, `LLAMA31_8B`, `GRANITE8B` and `MISTRAL7B`. Use the recorded CUDA environment and verified local snapshots named for the pinned revisions. A directory name alone cannot verify weight contents. The Mistral path uses its pinned fast tokenizer. Check model access terms separately.

## X-CART and secondary analyses

[X-CART](xcart.py) prepares a query and selected records, checks patient identity and record availability, and builds the structured response schema. The date the question concerns and the cutoff for information available to the reader are distinct. Validate the output against its schema before calling `strict_state_equal`. The state comparison accounts for polarity, alternatives and uncertainty. The historical task identifier in the system prompt is preserved for input fidelity. The schema and constrained decoder are in [config](config) and [reader_match](reader_match).

[rag_compare](rag_compare) implements ranking, selection and input accounting. [eb_r01](eb_r01) handles dependencies between sections, [identity_pack_v2](identity_pack_v2) assembles sections with source identity, and [supplements](supplements) implements additional span selection. These modules expose the study algorithms. Local cluster launchers, run ledgers, restricted cohort mappings and model predictions are excluded. Reproducing patient-level estimates requires authorized inputs, the same cohort assignments and reader outputs.

## Figures

The two scripts read only the cohort table and aggregate results in [figures](figures). They write figures alongside the scripts. The study diagram uses Pillow and ReportLab. The supplementary plots use Matplotlib and Pillow. Install Arial locally. If the macOS default does not apply, set `FIGURE_ARIAL_DIR` to the directory containing `Arial.ttf` and `Arial Bold.ttf` and make Arial visible to Matplotlib.

```sh
python3 figures/plot_study_design.py
python3 figures/plot_supplementary_figures.py
```

## Data access and provenance

[EHRNote-ChatQA v1.0.0](https://physionet.org/content/ehrnote-chatqa/1.0.0/) is a credentialed PhysioNet dataset. Follow the applicable access agreement and institutional data-handling requirements. Direct requests for the synthetic X-CART benchmark to the corresponding author. Keep clinical data, prompts containing records, predictions and access credentials outside this checkout.

The multiple-choice template follows the [EHRNote-ChatQA authors' implementation](https://github.com/ji-youn-kim/EHRNote-ChatQA/tree/aa33511d43601ddca949d66a7b6f12c573640610). Its [MIT license notice](NOTICE-EHRNote-ChatQA.txt) applies to that material. Model weights, tokenizers and benchmark records are distributed separately by their respective providers.
