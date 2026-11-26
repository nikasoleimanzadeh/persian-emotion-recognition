# Persian Emotion Classification — Human Annotation Audit

## Source and method

- 105 examples sampled from the v2 **validation split**, 15 from each original dataset emotion label. This is **not** a representative random sample of the complete dataset.
- An annotator labeled emotion in a blind CSV, without original dataset labels and model predictions shown in that file.
- Capitalization in human labels was normalized (e.g., `Anger` -> `anger`).
- Fragment flags and notes were left blank; fragmentation **has not been evaluated** using these annotations.
- This is a **single-annotator diagnostic**; human annotations are not an independently verified gold standard. Texts may be ambiguous or multi-emotional.

## Agreement on 105 examples

| Comparison | Count | Share |
|---|---:|---:|
| Original dataset agrees with human | 27/105 | 25.7% |
| ParsBERT prediction agrees with human | 35/105 | 33.3% |
| Both agree | 12/105 | 11.4% |
| Original only agrees | 15/105 | 14.3% |
| ParsBERT only agrees | 23/105 | 21.9% |
| Neither agrees | 55/105 | 52.4% |

The model agrees with the human label 8 more times than the original dataset does. However, the paired discordance counts (23 vs 15) yield an exact McNemar-style binomial p-value of approximately 0.256; this sample does **not** establish a statistically reliable model advantage. As another caution, always predicting the most frequent human label (`anger`, 32/105) would match 30.5% of this **diagnostic sample**, compared with 33.3% for ParsBERT.

## Interpretations and limits

1. **Possible label-quality or label-definition issue:** Original labels agree with one blind Persian-speaking annotator only 25.7% of the time. That merits a dataset-provenance and annotation-guideline review, **not** an automatic declaration that 78 labels are wrong.
2. **Model still weak:** Agreement with human labels is 33.3% and 55 of 105 examples are unmatched by either original labels or ParsBERT. Improving model generalization requires more than additional epochs.
3. **No evidence yet about fragments:** `human_fragment` is unfilled; punctuation heuristics cannot validate sentence completeness. Speech segmentation should be tested on actual transcript pairs.
4. **No fair comparison with teammate's Polish RoBERTa:** Different languages, data domains and label sources. Any direct comparison needs the same Persian evaluation examples and a justified emotion mapping.
5. **Validation audit, not a new test-set result:** The checkpoint was selected using this validation split. This 105-example audit cannot be called independent hold-out performance and should not be used for training if it is retained for evaluation.

## Next reproducible actions

1. Preserve the current ParsBERT checkpoint, its training config and original validation/test metrics as v2 weighted baseline.
2. Review a small subset of the 55 `neither` cases with a written annotation rubric, allowing ambiguous/uncertain/multiple emotions. Ideally obtain a second independent rater.
3. Audit the source dataset and train/validation split before any relabeling or retraining. Check conflicts, topic shifts and class definitions.
4. If exploring Persian→English→English classifier, evaluate on exactly the same reviewed Persian examples with a documented class mapping; compare macro-F1 and per-class errors, not different projects' headline accuracies.
5. Use actual segmented transcripts with human-marked sentence boundaries for the chunking hypothesis; do not infer fragmentation from missing punctuation.

Generated from the user's answered blind-review CSV and the prior model audit CSV. The attached comparison CSV retains all 105 individual texts and labels for inspection.
