# Corpus data-quality profile

Source: `dataflare/egypt-legal-corpus`

## Shape

- Documents: **2,434**
- Total tokens (dataset-reported, cl100k_base): **25,054,372**
- Distinct `law_name` values: **1,997**
- Exact-duplicate texts: **349**
- Documents under 200 chars: **4**
- Mean characters per document: **15,116**
- Documents containing *any* newline character: **0** of 2,434

That last row is not a typo. Every document is a single unbroken run of text with no line structure whatsoever, so nothing can be segmented by layout — all structure must be recovered from inline Arabic markers.

## Genre mix

| genre signal | % of docs |
|---|---|
| carries ≥3 article headings (`مادة N`) | 5.3% |
| carries ≥2 ruling citations (`الطعن رقم N لسنة Y`) | 70.7% |
| both | 0.1% |
| neither (unstructured prose) | 24.2% |

The corpus is **two genres in one dataset**: codified statutes organised into numbered articles, and Court of Cassation rulings organised into numbered appeals. They need different segmentation rules, and a meaningful fraction of documents contain both.

## Tokens per document

| min | p25 | median | mean | p75 | p95 | max |
|---|---|---|---|---|---|---|
| 112 | 714 | 2,358 | 10,293 | 8,540 | 50,944 | 235,109 |

**This is the single most important number in the report.** A document is a whole law, not an article. Naive fixed-token chunking therefore cuts straight through article boundaries, which is exactly the unit a legal question asks about.

## Structural marker coverage

| marker | % of docs containing | total occurrences |
|---|---|---|
| `mada_bare_num` | 6.6% | 19,111 |
| `mada_bracketed` | 0.6% | 1,997 |
| `mada_mukarrar` | 1.4% | 306 |
| `almada_ref` | 67.8% | 21,989 |
| `almada_ref_min` | 61.1% | 13,395 |
| `taan_ruling` | 86.4% | 39,107 |
| `bab` | 14.0% | 4,870 |
| `fasl` | 11.2% | 4,593 |
| `far3` | 2.4% | 805 |
| `kitab` | 7.8% | 1,231 |

## Categories

| category | documents |
|---|---|
| النقض و المحكمة الادارية | 2051 |
| نقض مدني جزء اول | 1293 |
| نقض جنائي جزء الاول | 415 |
| اداريا عليا جزء اول | 343 |
| إيجار | 182 |
| حكم | 119 |
| القوانين والتشريعات | 113 |
| إستئناف | 85 |
| أحوال شخصية للمسلمين | 82 |
| إثبات | 81 |
| إختصاص | 71 |
| دعوى | 71 |
| المشرع الدستوري | 50 |
| تعويض | 50 |
| أحوال شخصية غير المسلمين | 49 |
| حجز | 49 |
| حراسة | 48 |
| أحوال شخصية لغير المسلمين | 47 |
| النقل البحرى | 46 |
| اتفاقيات واعلانات دولية | 40 |
| إجراءات المحاكمة | 35 |
| إعلان | 35 |
| أسباب كسب الملكية | 35 |
| إرث | 34 |
| تنفيذ | 34 |
