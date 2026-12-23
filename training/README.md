# Local model development

> **Release note:** This guide describes local experiments, not application defaults. The downloaded documents, annotated datasets, checkpoints, and many result files used by the recorded runs live under Git-ignored local paths and are not shipped in a clean clone. Those historical measurements cannot all be reproduced from this repository alone. The application remains on BM25 unless an experimental checkpoint is configured. Install requirements-test.txt to run the optional PyTorch unit tests.

The reviewer defaults to BM25 and extractive evidence. This experiment trains a small supervised topic encoder from random initialization.

## Starter labels

Use the included `synthetic.jsonl` to check the dataset format. Keep your own PDFs, labels and predictions in the ignored `training_data/` directory.

Each record in the schema has a unique ID, split, stable document group and ID, source and license, physical-page text, task, instruction, expected status, answer phrases and exact page excerpts. Keep related editions, templates and paraphrases within one split. Confirm reuse permission and retain required notices for any future real material. The validator checks group, document and exact-content overlap, citation bounds and excerpts. Near duplicates require separate review.

~~~powershell
.\.venv\Scripts\python.exe -m training.dataset validate .\training\synthetic.jsonl
~~~

## Grounded examples

The local `training_data/grounded_sources.json` records source URLs, PDF SHA-256 digests, credits, reuse terms, document groups and reviewed labels. `training_data/grounded_examples.jsonl` holds 34 expanded examples across five document groups. It includes 28 supported examples, 6 abstentions and 11 examples with checked distractors. Paraphrases share their answer and evidence labels within one split.

For retrieval, use `instruction` with `citations` as positives and `distractors` as negatives. For question understanding, use `interpretation` with its intent, subject, attribute and qualifiers. For grounded generation, use `answer`, `status` and the cited excerpts. Keep full `pages` available for provenance and verification. Pass bounded excerpts to the model. An abstention has an empty answer and no gold citations.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.dataset validate .\training_data\grounded_examples.jsonl
.\.venv\Scripts\python.exe -B -m training.prepare_grounded .\training_data\grounded_sources.json .\training_data\grounded_rebuilt.jsonl
~~~

The dataset is a workflow check, and the test documents are familiar to the rule-based reviewer.

## Extractive QA corpus

Phase 41 produced 10,883 validated rows from 353 PDFs in 34 document groups. The earlier decoder answered 0 of 5 natural questions exactly and abstained correctly on 0 of 5 missing cases. The selector made 12 unsupported assertions on 12 cases. This dataset gives a span extractor explicit answer spans and separates misleading context from information absent from the whole PDF.

| Split | PDFs | Supported | Misleading passage | Missing information | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 230 | 5,750 | 1,080 | 648 | 7,478 |
| Validation | 61 | 1,212 | 301 | 182 | 1,695 |
| Test | 62 | 1,224 | 302 | 184 | 1,710 |
| **All** | **353** | **8,186** | **1,683** | **1,014** | **10,883** |

The 336 original synthetic PDFs cover reports, invoices, policies, forms, manuals and tables. Their 9,408 rows are expanded with authored question patterns. The 17 public PDFs add 1,475 rows, mostly from USGS commodity tables. All 14 chapters of that series are in training. Validation reserves the National Archives essential records guide. Test reserves the Census data tools guide and the unrelated USGS Maine elevation fact sheet. The two public test PDFs contribute 30 rows. This is a small public test, and most of the corpus is synthetic. [USGS reuse terms](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits) · [NARA reuse terms](https://www.archives.gov/global-pages/privacy.html) · [Census public-access policy](https://www2.census.gov/foia/ds_policies/ds027.pdf)

Read the local split files under `training_data/phase41_qa/`. Each row includes the question, passage, one-based physical page, SHA-256 document ID, document group and answerability labels. A supported row has an `answer_span` with exact text and zero-based character offsets `start` and `end` within the passage. The end is exclusive. `passage_start` is the offset into the saved source view. The plain view collapses whitespace. The layout view keeps column spacing. Every negative row has a null span. A misleading row has `answerable=false` and `document_answerable=true` and links to its supported counterpart. A missing-information row has both labels set to false.

The split plan is written before question generation. Related revisions and fixture families share a split. Validation re-extracts the copied PDFs, checks every passage and span at its recorded offsets, compares PDF digests, checks the paired negative labels, and rejects exact duplicates and cross-split group, content, question and passage overlap. It also checks recorded absence phrases against all readable pages. That phrase test does not prove unrestricted semantic absence. The 8,186 positives refer to 4,093 distinct source spans. The 95th-percentile passage is 79 words and the longest is 910 words. The reviewed sources, split hashes and exact counts are in `sources.json`, `split_plan.json` and `validation_report.json`. The final test file is frozen for evaluation. Phase 41 did not fit a tokenizer or train a model.

Verify the saved version from the project root.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.prepare_extractive training_data/phase41_qa --verify
~~~

Build a new copy from the cached, pinned public PDFs. Use a fresh output directory.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.prepare_extractive training_data/phase41_qa_rebuild --public-cache data/phase41_public
~~~

To populate an empty public cache, load the declared URLs and download the named PDFs. The builder rejects bytes that differ from `training/extractive_source_hashes.json`.

~~~powershell
New-Item -ItemType Directory -Force data/phase41_public | Out-Null
$phase41SourceMap = .\.venv\Scripts\python.exe -B -c "import json; from training.extractive_public import public_sources; print(json.dumps({key: meta['url'] for key, meta in public_sources()}))" | ConvertFrom-Json
foreach ($phase41Source in $phase41SourceMap.PSObject.Properties) {
    Invoke-WebRequest -Uri $phase41Source.Value -OutFile "data/phase41_public/$($phase41Source.Name).pdf"
}
~~~

## Extractive QA pilot

The span model starts from random weights. It uses two Transformer encoder layers with width 48, four attention heads and a 96-wide feed-forward layer. The measured model has 124,707 parameters. It scores start and end tokens and makes a separate answerability prediction. The vocabulary comes from the training split. Question and padding tokens cannot become answer spans. The tokenizer keeps original character offsets, so an accepted span can be copied verbatim with its physical page and source offset.

Each input has up to 48 question tokens and 144 passage tokens, plus two delimiters. Passage windows move by 96 tokens. Their overlap preserves eligible spans of up to 36 tokens. A window with no complete gold answer is negative. This also gives separate training cases for misleading passages and missing information. AdamW trains the span and answerability losses together with clipping, length-grouped batches and early stopping. Checkpoint selection and abstention use the validation split. The test files do not enter the training command.

The full run selected epoch 10 of 10. Train loss fell from 4.000 to 0.689. Validation loss was 4.366 at the selected epoch and had reached 3.037 at epoch 3. The validation selection score reached 0.601 using an equal mix of positive span quality and negative abstention. The run took 204 seconds and peaked at 645 MiB of process RAM. Windows detected the GTX 1650 Ti with 4 GB. The installed PyTorch build was CPU-only, so CUDA speed and memory were unmeasured. A two-epoch CPU resume check matched uninterrupted weights and threshold exactly.

### Held-out results

Exact match and token F1 here use answerable cases as the denominator. Unsupported counts include wrong spans on answerable cases and any assertion on missing cases. For the model, a copied string must also match the gold source position. The report includes overall scores with abstentions separately.

| Evaluation | Source | Exact match | Token F1 | Correct abstentions | Unsupported | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Model, supplied passage | Public | 0/24 | 8.43% | 6/6 | 13 | 19.9 ms |
| Model, supplied passage | Synthetic | 374/1,200 | 42.87% | 377/480 | 549 | 2.5 ms |
| Model, full PDF | Public | 0/24 | 0% | 4/4 | 6 | 40.1 ms |
| Reviewer, full PDF | Public | 0/24 | 0% | 4/4 | 0 | 347.9 ms |
| Model, full PDF | Synthetic | 252/1,200 | 32.96% | 180/180 | 638 | 3.2 ms |
| Reviewer, full PDF | Synthetic | 0/1,200 | 0% | 180/180 | 0 | 16.6 ms |

The supplied-passage run scored all 1,710 frozen rows, including all 30 public rows. Full-PDF comparison used the same 1,408 unique document/question pairs for both systems. A misleading passage with an answer elsewhere becomes the same full-document question as its linked positive. The model abstained on all 184 genuinely missing supplied-passage cases and 199 of 302 misleading passages. The full-PDF reviewer could show related excerpts even when it supplied no answer. The model timing starts with extracted text in memory. The reviewer timing includes the signed-in HTTP request and PDF re-extraction. These timings describe different stages. The combined evaluator peaked at 272 MiB of process RAM.

The public whole-PDF model returned a classroom testimonial on physical page 2 for a question about a program named on page 1. This is a copied span with the wrong evidence. The model stays offline. The regular reviewer still uses its extractive rules.

~~~powershell
.\data\torch-cpu-env\Scripts\python.exe -B -m training.train_span_qa training_data/phase41_qa checkpoints/phase42_span_rerun --epochs 10
.\data\torch-cpu-env\Scripts\python.exe -B -m training.train_span_qa training_data/phase41_qa checkpoints/phase42_span_rerun --epochs 10 --resume
.\data\torch-cpu-env\Scripts\python.exe -B -m evaluation.span_qa training_data/phase41_qa checkpoints/phase42_span/best.pt checkpoints/phase43_span_replay
~~~

Use the resume command after an interruption and preserve the original device and training arguments. The default device selection uses CUDA when PyTorch reports it available and uses CPU otherwise. The locally saved `best.pt`, `latest.pt`, training history and per-case evaluation reports are Git-ignored. Load project-owned checkpoints.

## Span transfer follow-up

The Phase 41 source verifier passed again. The original tokenizer represented every gold span within at least one window. No question exceeded 48 tokens. The main failures were transfer and evidence selection. Phase 43 got 0 of 24 public answers exactly right with the supporting passage supplied, even with abstention disabled. Public test vocabulary misses were 45.6% of question tokens, 50.6% of passage tokens and 50.0% of gold-answer tokens. Its standalone answerability head called 222 of 300 synthetic misleading passages answerable at zero logit. It rejected all 180 synthetic missing-information passages at that cutoff. Train loss kept falling after validation loss bottomed out at epoch 3.

The original public train split had 1,430 supported rows from one USGS table series. It used two authored question forms and had no public negatives. The original public validation set had 15 cases from one guide, alongside 1,680 template-derived synthetic cases. The original data did not give the model enough varied public prose, question forms or near-miss examples to establish transfer.

The follow-up keeps exact source offsets. It lets the model use question-to-passage term matches before vocabulary lookup, hashed prefix and suffix features, and passage-relative positions. A separate head scores whether the selected span is correct. Validation gives equal weight to public and synthetic results and penalizes unsupported assertions. The three data diets each have 1,440 training rows with 960 supported, 320 misleading and 160 missing cases. The mixed diet is split evenly by origin within each class. Architecture and training settings match across diets. Each diet fits its own vocabulary. Public data adds checked wrong passages and absent table years to earlier agency text and includes the previous grounded NASA training labels. Validation uses 21 public cases from NARA and Yellowstone and 1,680 synthetic cases.

### Fresh public evidence

The EPA showerhead technical sheet and USGS ShakeAlert fact sheet were pinned before fitting. This evaluation supplies the annotated passage directly. It includes 26 answerable, four misleading and six missing-information cases. The saved validation decision precedes the test run. [EPA technical sheet](https://www.epa.gov/system/files/documents/2023-08/ws-homes-TRM-4-ShowerheadsTechSheet.pdf) · [USGS ShakeAlert fact sheet](https://pubs.usgs.gov/publication/fs20143083)

| Fit | Exact | Answerable token F1 | Correct abstentions | Unsupported assertions |
| --- | ---: | ---: | ---: | ---: |
| Phase 43 checkpoint | 0/26 | 2.91% | 10/10 | 6 |
| Public-source only | 0/26 | 0% | 10/10 | 0 |
| Synthetic only | 0/26 | 0% | 10/10 | 0 |
| Balanced mixture | 0/26 | 0% | 10/10 | 0 |

All three follow-up models abstained on every fresh example. None got an exact answer with the abstention threshold disabled. The lower unsupported count came from lower coverage. Validation kept the synthetic-only checkpoint at epoch 4 with a score of 0.50308. The public-only and mixed scores were 0.50001 and 0.50000. An all-abstain model scores 0.50000 under this validation objective. The selected model also abstained on every historical supplied-passage test case. The evidence does not support serving the model.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.prepare_span_comparison freeze training_data/phase44_fresh
.\.venv\Scripts\python.exe -B -m training.prepare_span_comparison diets training_data/phase44_diets
.\data\torch-cpu-env\Scripts\python.exe -B -m training.span_qa_comparison train training_data/phase44_diets checkpoints/phase44_comparison
.\data\torch-cpu-env\Scripts\python.exe -B -m training.span_qa_comparison test training_data/phase44_fresh checkpoints/phase44_comparison
~~~

The commands create new directories. Use fresh destinations for a rebuild. The retained checkpoint is `checkpoints/phase44_comparison/synthetic/best.pt`. The selection manifest, fresh report and per-case predictions are in that comparison directory.

## Human QA and byte-level BPE

The new corpus uses human questions and spans from SQuAD 2.0 and AdversarialQA v1.0. SQuAD also supplies human-written unanswerable questions. The sampled corpus has 7,200 training and 600 validation rows. No synthetic question templates enter this fit. The source URLs, release hashes, credits and reuse terms are in the ignored corpus manifest. [SQuAD 2.0, CC BY-SA 4.0](https://rajpurkar.github.io/SQuAD-explorer/) · [AdversarialQA, CC BY-SA 3.0](https://adversarialqa.github.io/)

Wikipedia article groups and exact passages are disjoint between development splits. The builder excludes articles and passages from AdversarialQA’s publisher test before sampling either release. This removed 7,639 candidate rows after an initial audit found publisher test articles in the draft development sample. The final sample has no publisher-test article overlap or exact 12-word overlap with the fresh PDFs.

The tokenizer learns 2,600 BPE merges only from the sampled training questions and passages. Its 2,861 token IDs include all 256 bytes and five reserved IDs. It preserves the original string and stores character offsets while merging bytes. Decoding masks boundaries inside a UTF-8 character. Validation emitted 134,709 tokens with zero unknowns. The span limits represented 388 of 390 primary validation answers. The remaining cases still count in evaluation. All 28 labeled public answers on the fresh PDFs were representable, with zero unknowns across 3,850 emitted test tokens.

### Training and validation

The random-init encoder has three 64-wide layers, four attention heads, a 128-wide feed-forward layer and 342,404 parameters. It predicts start and end positions, passage answerability and proposed-span correctness. Each input is capped at 202 tokens. The tiny control memorized all 10 training spans and rejected all 10 negatives in 6.05 seconds. The full fit started again from random weights.

The measured CPU pilot used 4,179 of 4,200 sampled human rows after excluding 21 training rows whose exact spans did not fit. Three epochs took 220.5 seconds and peaked at 909 MiB of process RAM. The installed PyTorch build is CPU-only. This run gives no measured CUDA memory result.

Validation selected epoch 2 and a maximum decoded span of 40 tokens. The diagnostic threshold gave 27.7% coverage and one source-exact answer across 166 assertions. It made 165 unsupported assertions and abstained correctly on 151 of 210 unanswerable cases. Its validation utility was 0.0166. The always-abstain policy gets 0.25 under the same rule, so the checkpoint failed the usefulness gate. This threshold is preserved for diagnosis.

### Fresh public PDF comparison

The EPA backyard composting guide and USGS Landsat 9 fact sheet were pinned before fitting. The supplied-passage comparison has 38 rows. The whole-PDF comparison has 34 unique questions because a misleading passage can share a question with a supported case elsewhere in the PDF. The three learned systems use the same top three BM25 candidates. The existing reviewer uses its normal signed-in full-PDF route. Exact match and token F1 here use the 28 answerable cases as their denominator. An assertion with the wrong annotated source span or no supported answer counts as unsupported. [EPA composting guide](https://www3.epa.gov/recyclecity/pdf/compost-guide.pdf) · [USGS Landsat 9 fact sheet](https://pubs.usgs.gov/publication/fs20193008)

| System | Input | Exact | Token F1 | Answer coverage | Correct abstentions | Unsupported |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Byte BPE | Supplied passage | 0/28 | 2.73% | 7/38 | 7/10 | 7 |
| Phase 43 | Supplied passage | 0/28 | 3.70% | 10/38 | 9/10 | 10 |
| Phase 44 | Supplied passage | 0/28 | 0% | 0/38 | 10/10 | 0 |
| Byte BPE | BM25 PDF retrieval | 0/28 | 0% | 13/34 | 5/6 | 13 |
| Phase 43 | BM25 PDF retrieval | 0/28 | 1.28% | 4/34 | 6/6 | 4 |
| Phase 44 | BM25 PDF retrieval | 0/28 | 0% | 0/34 | 6/6 | 0 |
| Existing reviewer | Full PDF | 0/28 | 0% | 0/34 | 6/6 | 0 |

BM25 retrieved the gold span for 25 of 28 answerable questions. The byte model still scored 0/28 with the supporting passages supplied, even before abstention. It copied an unrelated fragment from page 2 when asked what causes an ammonia smell. The supported answer is “Too much nitrogen” on that page. This is an evidence-selection failure. Phase 44’s all-abstain result also failed answer utility. The existing reviewer remains the default and the byte model stays offline.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.prepare_human_qa data/phase45_corpora training_data/phase45_human_rebuild
.\.venv\Scripts\python.exe -B -m evaluation.prepare_phase46 data/phase46_public training_data/phase46_fresh_rebuild
.\data\torch-cpu-env\Scripts\python.exe -B -m training.train_bpe_qa training_data/phase45_human_v1 checkpoints/phase46_bpe_rebuild --epochs 3
.\data\torch-cpu-env\Scripts\python.exe -B -m training.calibrate_bpe_qa training_data/phase45_human_v1 checkpoints/phase46_bpe_rebuild
.\data\torch-cpu-env\Scripts\python.exe -B -m evaluation.bpe_qa training_data/phase46_fresh checkpoints/phase46_bpe_v1/selected.pt checkpoints/phase46_fresh_replay
~~~

The measured tokenizer, selected checkpoint, training log and validation selection are in `checkpoints/phase46_bpe_v1/`. Per-case frozen results are in `checkpoints/phase46_fresh_verified/`. Reuse the evaluator on these PDFs as a regression check. Use different held-out documents for future model selection studies.

## Dual encoder for the next retrieval experiment

The tokenizer preserves token order, punctuation and decimal values. It removes thousands separators in numbers, normalizes Unicode variants and fits at most 8,192 terms on training questions and labeled passages. Padding uses ID 0 and unknown tokens use ID 1. Questions are padded or truncated to 64 tokens and passages to 192. The saved JSON fixes the token IDs across runs.

The model has separate randomly initialized 64-wide embedding tables for questions and passages. Each encoder averages its non-padding tokens, projects to 32 dimensions, and normalizes the vector. There are `128 × vocabulary_size + 4096` parameters, including 22,400 for the current 143-token vocabulary. Similarity is a dot product. The loss compares the positive passage with one negative at a time. The batch size starts at four. Separate averages discard word order, so support for negation and exact numbers still comes from the reviewer's evidence checks.

The current training split gives 4 pairs with annotated distractors and 20 pairs with weaker negatives from a different training document. BM25 ranks those fallback negatives. Missing-answer rows have no positive pair and stay available for abstention evaluation. The checkpoint stores the vocabulary and model weights. The optional ranker returns the usual score, page and excerpt entries.

Install PyTorch only for the training experiment. Use one of these commands in the project virtual environment. The CUDA 12.6 build was selected for the local NVIDIA driver. Set `TEMP` and `TMP` to a directory on a drive with several GB free before installing that build. [Official PyTorch builds](https://pytorch.org/get-started/previous-versions/)

~~~powershell
# CPU
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
# NVIDIA CUDA 12.6
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
~~~

Run the smoke check with a fresh output directory. Use `--device cuda` with the CUDA build.

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retrieval_inputs.py
.\.venv\Scripts\python.exe -B -m training.dual_encoder_smoke .\training_data\grounded_examples.jsonl --device cpu --output .\checkpoints\dual_encoder_smoke
~~~

The CPU smoke check verified one batch loss, finite gradients, and matching scores after checkpoint reload. It took zero optimizer steps. The CUDA smoke remains pending because the CUDA wheel download timed out on the local connection.

## Train and evaluate the local pilot

The trainer uses AdamW, seed 42 and batch size four. It learns from the 24 train pairs. It ranks full chunks from each selected validation PDF and selects the best epoch by validation retrieval performance, with validation loss as the last tie-breaker. Validation loss compares annotated positive chunks with the other chunks from the same selected document. The trainer stops after eight epochs without a better validation result. It tunes reciprocal rank fusion on validation, then opens the test PDFs and scores BM25, the initial model, the trained model and the hybrid on identical queries.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.train_dual_encoder .\training_data\grounded_examples.jsonl .\training_data\grounded_sources.json --device auto --output .\checkpoints\dual_encoder_pilot
~~~

The CPU pilot selected epoch 2 and stopped at epoch 10. Training took 2.39 seconds and process peak working set was 353 MiB. At the selected epoch, train loss was 0.0743 and validation loss was 3.7373. The seed replay reproduced the checkpoint tensors, loss history and scores. The report includes all epochs and per-question rankings.

| Test ranker | Recall@1 | Recall@3 | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 8/9 | 8/9 | 0.889 |
| Untrained dual encoder | 0/9 | 0/9 | 0.061 |
| Trained dual encoder | 0/9 | 0/9 | 0.081 |
| Trained hybrid | 8/9 | 8/9 | 0.889 |

One gold evidence span was absent as a complete chunk and stayed in the denominator. All four rankers returned a candidate on each of the three missing-information cases. These are two familiar test documents. A larger set of unseen document groups is needed for a model-quality estimate.

The reviewer uses BM25 by default. The trained hybrid can be selected locally. It ranks related excerpts while the existing evidence rules still decide whether to assert an answer.

~~~powershell
$env:REVIEWER_TRAINED_RETRIEVER = (Resolve-Path .\checkpoints\dual_encoder_pilot\hybrid.json).Path
.\.venv\Scripts\python.exe -m backend.app.server
~~~

Use a virtual environment with PyTorch when enabling this option. The signed-in regression can also run directly.

~~~powershell
.\.venv\Scripts\python.exe -B -m evaluation.trained_hybrid_check .\training_data\grounded_examples.jsonl .\training_data\grounded_sources.json .\checkpoints\dual_encoder_pilot\hybrid.json --output .\checkpoints\trained_hybrid_check.json
~~~

## Retrieval pilot

`retrieval_pilot.json` is an authored synthetic benchmark. The train split has 30 labeled texts in ten groups. Validation has five passage groups, ten answerable questions and four missing-information questions. Test has six passage groups, twelve answerable questions and five missing-information questions. The topics overlap intentionally, while the scenario documents are independently written. No pretrained weights, third-party corpus, or hosted model is used.

The model learns one short vector of topic logits per training token using cross-entropy and seeded stochastic gradient descent. At inference, it averages known token weights and applies softmax. Query and passage scores are the dot product of those topic probabilities. It abstains if query vocabulary coverage or a passage score is too low. The hybrid uses weighted reciprocal rank fusion of the gated lexical and semantic lists. The search grid selects thresholds and fusion weight using validation reciprocal rank penalized for missing cases with candidates. The test split supplies no fitting or tuning signal.

~~~powershell
.\.venv\Scripts\python.exe -m training.retrieval_pilot
.\.venv\Scripts\python.exe -m training.retrieval_pilot --evaluate-only
~~~

The report at `checkpoints/retrieval_report.json` includes each query's expected document, first result, and relevant rank for BM25, semantic, and hybrid retrieval. The checkpoint records the benchmark digest and the chosen policies. A rank of zero means the expected passage was absent from the returned results. The pilot measures rankings for five supervised topics in a small synthetic setting.

## Local decoder pilot

The decoder has **96,576 parameters**, an 85-entry UTF-8 vocabulary fitted on train rows, a 384-token context, 64-wide embeddings and two causal attention blocks with four heads each. It uses learned positions, feed-forward layers and a tied token output projection. Answer bytes and end-of-answer are the next-token targets. Prompt and padding tokens are masked out of the loss. AdamW accumulates gradients over two microbatches of four and normalizes by the number of answer tokens.

The local corpus has 415 derived passage questions across 27 documents and six topic groups. Train has 346 examples, validation has 16, and test has 53. NASA and NOAA text covers planets, ocean processes, coastal habitats, coastal hazards, geodesy and hydrography. Questions ask for a span from a supplied passage. Distractors come from a different paragraph of the same source. Related series stay in one split, and duplicate question-passage pairs and cross-split passages are removed. Source URLs, credits, reuse terms and snapshot hashes are recorded in the ignored corpus directory. The ten separate natural test questions were frozen before training. [NASA reuse guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/) · [NOAA reuse guidelines](https://oceanservice.noaa.gov/about/faq.html)

The recorded CPU run used seed 42 and selected epoch 8 by validation loss. It ran 12 epochs before early stopping, with 528 optimizer steps. At the selected epoch, train loss was 1.9033, validation loss was 2.5025 and answer-token perplexity was 12.21. Training and validation took 65.7 seconds, excluding checkpoint writes, with a 288 MiB peak process working set. Auto selected CPU in the installed PyTorch build. The small context and microbatch are intended for the 4 GB GPU, and CUDA memory is still unverified.

The reviewer continues to answer with evidence rules. The decoder is a standalone training experiment. On unseen passages, it scored 0/5 exact natural answers and 0/5 correct natural abstentions. On derived test questions it scored 0/34 exact answers and 0/19 correct abstentions. No generated reply was a verbatim supported span. The next experiment needs more natural training questions and stronger copy and abstention supervision before a fresh unseen evaluation.

Use a PyTorch-enabled environment. The build command collects public snapshots and writes new files. Preserve the existing ignored snapshot and JSONL files to reproduce the recorded training run.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.prepare_language_corpus .\training_data\language_rebuild
.\.venv\Scripts\python.exe -B -m training.train_language_model .\training_data\language_pilot\examples.jsonl --device auto --epochs 12 --output .\checkpoints\decoder_rerun
.\.venv\Scripts\python.exe -B -m training.language_inference .\checkpoints\decoder_rerun\best.pt --cases .\training_data\language_pilot\unseen_natural.jsonl --output .\checkpoints\decoder_natural_rerun.json
.\.venv\Scripts\python.exe -B -m training.language_inference .\checkpoints\decoder_rerun\best.pt --passage 'The valve opens at 20 psi.' --question 'At what pressure does the valve open?'
~~~

For an interrupted run, reuse the dataset and settings and set the total epoch limit above the saved epoch. Resume from `latest.pt` in a new directory. An early-stopped run is already finished. Use `best.pt` for inference.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.train_language_model .\training_data\language_pilot\examples.jsonl --resume .\checkpoints\decoder_interrupted\latest.pt --epochs 12 --output .\checkpoints\decoder_resumed
~~~

The existing scorer accepts prediction JSONL with `id`, `status`, `answer`, and citations containing document ID, physical page and exact excerpt. It measures status, expected phrases and evidence independently. Human review is needed for semantic correctness and unsupported claims.

## Source selection and abstention pilot

The free decoder learned to predict some characters but produced no supported spans or correct abstentions. The follow-up experiment starts with random weights and trains the same small decoder architecture on a two-way support decision. It adds 256 synthetic rows with natural paraphrases and misleading nearby durations. The selector copies a retrieved sentence when its score passes a threshold selected on validation. The evaluator opens its physical-page citation and checks the requested detail separately.

On 12 held-out regression cases, the selector copied an irrelevant excerpt on every case. It supported 0/9 answerable cases and abstained on 0/3 missing cases. The extractive reviewer supported 4/9 and abstained on 3/3, with zero unsupported assertions. The selector remains offline.

~~~powershell
.\data\torch-cpu-env\Scripts\python.exe -B -m training.grounded_selector .\training_data\language_pilot\examples.jsonl --output .\checkpoints\selector_rerun
.\data\torch-cpu-env\Scripts\python.exe -B -m evaluation.grounded_selector_check .\checkpoints\selector_rerun\best.pt .\training_data\grounded_examples.jsonl .\training_data\grounded_sources.json --output .\checkpoints\selector_rerun_eval.json
~~~

## Experimental scanned-page preview

The OCR pilot learns uppercase Latin letters, digits and four punctuation marks using a 38,240-parameter glyph CNN. Synthetic glyphs vary in font, size, blur, brightness and noise. The review server rasterizes a selected unreadable physical page on demand. It separates lines and character columns, then shows a tentative transcription under that page. Unsupported reading conditions include handwriting, lowercase print, rotated layouts and touching characters.

On 120 lines in reserved font families, CER was 26.05% and WER was 147.71%. Word insertions from spurious spaces can push WER above 100%. Confidence was unreliable. The signed-in scan for “ROOM 14 WIDTH: 315.” showed “ROOM 1 Z WI DT H : 3 1 5 .” at 0.951 mean glyph confidence. The preview has no path into search, evidence or citations.

Use an environment with PyTorch and the standard app dependencies, then install the optional image libraries. Supply the Windows font directory or a directory with the same named fonts. The report records font hashes and splits.

~~~powershell
.\data\torch-cpu-env\Scripts\python.exe -m pip install Pillow==13.0.0 pypdfium2==5.15.2
.\data\torch-cpu-env\Scripts\python.exe -B -m training.ocr_pilot --fonts $env:WINDIR\Fonts --output .\checkpoints\ocr_rerun
.\data\torch-cpu-env\Scripts\python.exe -B -m evaluation.ocr_preview_check .\checkpoints\ocr_rerun\best.pt --fonts $env:WINDIR\Fonts --output .\checkpoints\ocr_preview_rerun
$env:REVIEWER_OCR_CHECKPOINT = (Resolve-Path .\checkpoints\ocr_rerun\best.pt).Path
.\data\torch-cpu-env\Scripts\python.exe -m backend.app.server
~~~


## Release dependency check

The base reviewer and Docker image have no PyTorch dependency. The Phase 38 optional CPU replay used PyTorch 2.10.0. OSV flagged two advisories against that version. Run new experiments with an updated PyTorch build for the target platform. Load only your own experiment checkpoints. The reviewer keeps the experimental model paths disabled unless configured. [PyTorch advisory](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) · [PyPA advisory](https://github.com/pypa/advisory-database/blob/main/vulns/torch/PYSEC-2026-139.yaml)

## Masked token pretraining

Phase 48 trained the span encoder from random weights. A tied token prediction head learns from 15% of each 128-token block. Fine-tuning uses the existing span offsets and answerability head. The QA comparison starts both arms with the same randomly initialized heads and shared encoder seed, then transfers only the pretrained encoder weights into one arm.

The corpus has 10,002,688 byte-BPE training tokens across 1,919 articles and 320,256 reserved tokens across 60 articles. The tokenizer was fitted on 500 training articles and has 3,261 tokens. The local manifest pins the downloads and license, records article boundaries, and excludes exact title and paragraph matches from the human QA sources. This is encyclopedic text across different subjects. The overlap checks cannot rule out paraphrases or shared facts. [WikiText and reuse terms](https://huggingface.co/datasets/Salesforce/wikitext)

The 325,565-parameter model completed one CPU pass in 2,443 updates. It used about 500 MiB peak process memory and took 869 seconds of training time. On all 48,332 reserved masked targets, loss fell from 8.250 to 6.167 and accuracy rose from 5.39% to 11.95%. A smoothed training-token frequency baseline had a loss of 6.658 on the same targets.

The GTX 1650 Ti later completed a 300-update benchmark at about 198,000 tokens/s with batch 32 and 318,000 tokens/s with batch 64. Batch 64 peaked at 175 MiB of allocated GPU memory and gave a 31-second estimate for the corpus pass, excluding validation, startup and checkpointing. The completed training and QA comparison used CPU.

Use local PyTorch and PyArrow for corpus preparation. Put the pinned train and validation Parquet files in `data/phase48`, as listed in `training/prepare_mlm.py`. The preparation script also needs the publisher QA archives already used for Phase 45. Use new output directories for new runs.

~~~powershell
.\data\torch-cpu-env\Scripts\python.exe -B -m training.prepare_mlm data/phase48 data/phase45_corpora data/phase48/corpus_rerun
.\data\torch-cpu-env\Scripts\python.exe -B -m training.train_mlm train data/phase48/corpus_rerun checkpoints/phase48_mlm_rerun --device cpu --width 64 --batch 32 --steps 250
.\data\torch-cpu-env\Scripts\python.exe -B -m training.train_mlm train data/phase48/corpus_rerun checkpoints/phase48_mlm_rerun --device cpu --width 64 --batch 32 --resume
.\data\torch-cpu-env\Scripts\python.exe -B -m training.mlm_qa_comparison training_data/phase45_human_v1 checkpoints/phase48_mlm_rerun/best.pt checkpoints/phase48_qa_rerun --device cpu --batch 32
~~~

Resume MLM with the same settings and a larger total step budget. Resume the QA comparison with the same command and `--resume`. It skips finished arms and resumes a partial arm from its most recent saved epoch. Only load local checkpoints you trust.

Both QA arms used the same 4,179 training rows, 393 updates, batch size 32, and 0.0014 learning rate. They fitted thresholds on 199 human QA examples and were compared on the same 401 separate examples with their passages supplied. At epoch 3 both got 0/260 exact matches and 0% token F1. Both abstained on every case, giving 141/401 correct answerability decisions and zero unsupported assertions. At epoch 2 the self-pretrained arm made 198 unsupported assertions and still had zero exact matches. Pretraining lowered the final QA loss from 5.755 to 5.687, with no gain in usable answers.

The random arm took 221.65 seconds with a 908 MiB process peak. The self-pretrained arm took 188.94 seconds with a 911 MiB peak in a later process. Those timings are separate observations. Environment load varied. The model stays offline. Before increasing pretraining, check span ranking and answerability on the supplied-passage cases where the model and the lexical selector disagree.

## Document domains for future datasets

`training/extractive_dataset.py` accepts the existing general categories plus `resume` and `blood_report`. New QA rows record `document_domain`, and older datasets infer it from `document_type`. The optional `field` tag distinguishes résumé identity, skills, education and experience, blood test names, results, units and printed reference ranges, and general fields, dates, amounts, table cells and findings. The validation report counts the three domains per split.

Use the existing source manifest and document-group split plan. Record permission and the exact source revision. Verify each answer against its physical-page offset. Use explicit missing-information and misleading-passage labels where the evidence supports them. Prefer synthetic or separately authorized résumé and blood-report examples. Keep uploads and private training sources separate. This work prepares the schema and validation. Dataset collection and large training runs are separate steps. Future learned components start from random weights or our own locally trained weights, and serve only after validation.
