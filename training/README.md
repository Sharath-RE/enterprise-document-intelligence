# Local model development

The reviewer defaults to BM25 and extractive evidence. This experiment trains a small supervised topic encoder from random initialization.

## Starter labels

Use the included `synthetic.jsonl` to check the dataset format. Keep your own PDFs, labels and predictions in the ignored `training_data/` directory.

Each record in the schema has a unique ID, split, stable document group and ID, source and license, physical-page text, task, instruction, expected status, answer phrases and exact page excerpts. Keep related editions, templates and paraphrases within one split. Confirm reuse permission and retain required notices for any future real material. The validator checks group, document and exact-content overlap, citation bounds and excerpts. Near duplicates require separate review.

~~~powershell
.\.venv\Scripts\python.exe -m training.dataset validate .\training\synthetic.jsonl
~~~

## Retrieval pilot

`retrieval_pilot.json` is an authored synthetic benchmark. The train split has 30 labeled texts in ten groups. Validation has five passage groups, ten answerable questions and four missing-information questions. Test has six passage groups, twelve answerable questions and five missing-information questions. The topics overlap intentionally, while the scenario documents are independently written. No pretrained weights, third-party corpus, or hosted model is used.

The model learns one short vector of topic logits per training token using cross-entropy and seeded stochastic gradient descent. At inference, it averages known token weights and applies softmax. Query and passage scores are the dot product of those topic probabilities. It abstains if query vocabulary coverage or a passage score is too low. The hybrid uses weighted reciprocal rank fusion of the gated lexical and semantic lists. The search grid selects thresholds and fusion weight using validation reciprocal rank penalized for missing cases with candidates. The test split supplies no fitting or tuning signal.

~~~powershell
.\.venv\Scripts\python.exe -m training.retrieval_pilot
.\.venv\Scripts\python.exe -m training.retrieval_pilot --evaluate-only
~~~

The report at `checkpoints/retrieval_report.json` includes each query's expected document, first result, and relevant rank for BM25, semantic, and hybrid retrieval. The checkpoint records the benchmark digest and the chosen policies. A rank of zero means the expected passage was absent from the returned results. The pilot measures rankings for five supervised topics in a small synthetic setting.

## Answer evaluation and future generation

The application has three sentence templates for certain capacities, return instructions, and clock times. Other exact source sentences can still be cited. Plain-language generalization and free-form generation would require more varied, licensed evidence-conditioned data and independent scoring. One possible future experiment is a randomly initialized byte-level decoder-only Transformer with four blocks, width 128, four heads, and a 256-token context. CPU training on a tiny sample would only check the mechanics. Record hardware, token counts, random seed, elapsed time and held-out results before drawing quality conclusions.

The existing scorer accepts prediction JSONL with `id`, `status`, `answer`, and citations containing document ID, physical page and exact excerpt. It measures status, expected phrases and evidence independently. Human review is needed for semantic correctness and unsupported claims.

