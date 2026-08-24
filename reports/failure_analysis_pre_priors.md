# Failure analysis — where retrieval still loses

Configuration: `improved`, scored on `eval_set_current.jsonl` (197 answerable questions).

## Outcome distribution

| outcome | n | share |
|---|---|---|
| answer at rank 1 | 145 | 74% |
| answer at rank 2-10 | 40 | 20% |
| not retrieved at all | 12 | 6% |

## Miss rate by question style

| style | questions | misses | miss rate |
|---|---|---|---|
| natural | 153 | 11 | 7% |
| lookup | 44 | 1 | 2% |

## Miss rate by law

| law | questions | misses | miss rate |
|---|---|---|---|
| القانون المدني | 25 | 0 | 0% |
| قانون الإثبات | 24 | 4 | 17% |
| قوانين_الأحوال_الشخصية | 19 | 2 | 11% |
| قانون الإجراءات الجنائية | 17 | 1 | 6% |
| قانون العقوبات طبقا لأحدث التعديلا | 16 | 0 | 0% |
| قانون المرافعات | 9 | 1 | 11% |
| تعديل قانون المرافعات بالقانون رقم | 8 | 0 | 0% |
| قانون المرافعات المدنية والتجارية  | 8 | 1 | 12% |
| العمل | 7 | 0 | 0% |
| قانون رقم 12 لسنة 2003بإصدار قانو | 7 | 0 | 0% |
| الاسماء التجاريه | 6 | 0 | 0% |
| الأسماء التجارية | 6 | 0 | 0% |
| العلامات والبيانات التجارية | 6 | 0 | 0% |
| قانون الاسماء التجارية | 6 | 0 | 0% |
| قانون العمل الموحد | 6 | 1 | 17% |
| عمل | 5 | 1 | 20% |
| إيجار وبيع الأماكن | 5 | 0 | 0% |
| قانون ايجار وبيع الاماكن | 5 | 0 | 0% |
| ألايجارات والبيوع | 4 | 1 | 25% |
| إيجار وبيع | 4 | 0 | 0% |
| قانون الايجارات | 4 | 0 | 0% |

## What outranks the answer when it is retrieved but not first

37 questions have gold at ranks 2–5: the answer *is* in the candidate set, it is simply ordered below something else. That makes them a ranking problem rather than a retrieval one, and the only way to attack a ranking problem is to know what is winning. Each row is the rank-1 chunk, classified against the gold reference.

| what beat gold at rank 1 | n | share |
|---|---|---|
| the same law, a wrong (usually adjacent) article | 15 | 40.5% |
| a different law, often sharing the article number | 9 | 24.3% |
| a court ruling or preamble, not a statute article | 8 | 21.6% |
| the same article, a different edition | 5 | 13.5% |

The first two buckets are what `retrieval/priors.py` targets: `citation_match` for cross-law collisions, `edition_currency` for superseded text, `article_kind` for rulings displacing statutes. The "wrong adjacent article" bucket has no countermeasure in the pipeline and is the largest remaining one.

## Recoverable losses — misses that another configuration retrieves

The cheapest available wins: the answer *is* reachable with machinery already built, just not by the shipped combination.

| qid | style | retrieved by | at rank |
|---|---|---|---|
| `dq_035` | lookup | `improved_gate` | 2 |
| `dq_084` | natural | `baseline` | 6 |
| `dq_088` | natural | `improved_gate` | 3 |
| `dq_106` | natural | `ablation_hybrid_only` | 1 |
| `dq_129` | natural | `improved_contextual` | 2 |
| `dq_167` | natural | `baseline` | 1 |

## Rank-1 losses — another configuration ranks it first, this one does not

| qid | style | shipped rank | ranks 1st under |
|---|---|---|---|
| `dq_001` | lookup | 2 | `ablation_bm25_only`, `ablation_hybrid_only`, `baseline` |
| `dq_005` | lookup | 2 | `ablation_article_hybrid_norerank`, `ablation_hybrid_only`, `baseline`, `demo`, `improved_hyde`, `improved_multiquery`, `improved_priors`, `improved_score_only` |
| `dq_008` | lookup | 2 | `ablation_bm25_only`, `improved_gate` |
| `dq_013` | lookup | 10 | `demo`, `improved_hyde`, `improved_multiquery`, `improved_priors` |
| `dq_015` | lookup | 2 | `ablation_article_hybrid_norerank`, `ablation_bm25_only`, `ablation_hybrid_only`, `demo`, `improved_hyde`, `improved_multiquery`, `improved_namaa`, `improved_priors`, `improved_score_only` |
| `dq_017` | lookup | 2 | `ablation_hybrid_only` |
| `dq_034` | lookup | 3 | `ablation_hybrid_only`, `improved_namaa` |
| `dq_051` | natural | 3 | `ablation_hybrid_only`, `baseline` |
| `dq_054` | natural | 3 | `ablation_hybrid_only` |
| `dq_057` | natural | 4 | `improved_contextual` |
| `dq_069` | natural | 4 | `improved_contextual` |
| `dq_072` | natural | 3 | `ablation_hybrid_only` |
| `dq_080` | natural | 4 | `ablation_bm25_only`, `ablation_hybrid_only`, `baseline`, `improved_hyde` |
| `dq_083` | natural | 3 | `ablation_article_hybrid_norerank`, `ablation_bm25_only`, `baseline`, `improved_score_only` |
| `dq_085` | natural | 2 | `ablation_article_hybrid_norerank`, `ablation_bm25_only`, `ablation_hybrid_only`, `demo`, `improved_contextual`, `improved_hyde`, `improved_multiquery`, `improved_priors`, `improved_score_only` |
| `dq_086` | natural | 2 | `improved_contextual` |
| `dq_092` | natural | 3 | `ablation_hybrid_only`, `baseline` |
| `dq_102` | natural | 3 | `ablation_article_hybrid_norerank`, `ablation_hybrid_only`, `baseline`, `demo`, `improved_multiquery`, `improved_namaa`, `improved_priors`, `improved_score_only` |
| `dq_104` | natural | 2 | `ablation_article_chunk_only`, `ablation_hybrid_only`, `baseline` |
| `dq_106` | natural | miss | `ablation_hybrid_only` |
| `dq_110` | natural | 2 | `ablation_bm25_only`, `ablation_hybrid_only`, `baseline` |
| `dq_111` | natural | 5 | `ablation_hybrid_only` |
| `dq_112` | natural | 2 | `improved_namaa` |
| `dq_114` | natural | 2 | `demo`, `improved_hyde`, `improved_multiquery`, `improved_namaa`, `improved_priors` |
| `dq_115` | natural | 3 | `demo` |
| `dq_130` | natural | 2 | `baseline` |
| `dq_131` | natural | 2 | `ablation_bm25_only`, `improved_contextual` |
| `dq_139` | natural | 3 | `baseline` |
| `dq_166` | natural | 2 | `ablation_hybrid_only`, `demo`, `improved_hyde`, `improved_multiquery`, `improved_namaa`, `improved_priors` |
| `dq_167` | natural | miss | `baseline` |
| `dq_170` | natural | 2 | `ablation_article_chunk_only`, `ablation_article_hybrid_norerank`, `ablation_hybrid_only`, `demo`, `improved_hyde`, `improved_multiquery`, `improved_priors`, `improved_score_only` |
| `q_002` | lookup | 2 | `improved_gate`, `improved_hyde`, `improved_multiquery`, `improved_priors` |
| `q_007` | lookup | 2 | `ablation_bm25_only`, `demo`, `improved_hyde`, `improved_multiquery`, `improved_namaa`, `improved_priors` |
| `q_008` | lookup | 2 | `ablation_bm25_only`, `demo`, `improved_hyde`, `improved_multiquery`, `improved_priors` |
| `q_014` | natural | 5 | `baseline` |
| `q_016` | natural | 9 | `improved_contextual` |

## The questions that miss entirely

**`q_011`** (natural) — إذا كنت متهمًا وتم تنفيذ أمر الإحضار علي، ولكنني لم أكن أعلم بالأمر حتى اللحظة الأخيرة، فهل يمكنني أن أطلب تأخير المحاكمة؟ وما هي الخطوات التي ستعمل بها المحكمة في هذه الحالة؟

- gold: قانون الإجراءات الجنائية, article 330
- retrieved instead:
    - إصدار الحكم — الطعن رقم 19 لسنة 05 (score -1.98)
    - الإجراءات أمام المحكمة — الطعن رقم 1023 لسنة 21 (score -2.65)
    - قانون المرافعات — مادة 98–مادة 99 (score -3.00)

**`dq_035`** (lookup) — اشرح لي مضمون المادة رقم 64 من قانون المرافعات.

- gold: قانون المرافعات, article 64
- retrieved instead:
    - قانون المرافعات المدنية والتجارية وفقاً لأحدث التعديلات — قسم 2 — الكتاب الاو (score -0.70)
    - قانون المرافعات — مادة 71–مادة 72 (score -0.80)
    - قانون العمل الموحد — قسم 2 — الكتاب الثاني › الباب الخامس › الفصل الثاني — ماد (score -1.46)

**`dq_047`** (natural) — إذا خسر شخص دعوى، هل يمكن أن يُحكم عليه بغرامة؟ وما هي حدود الغرامة؟

- gold: قانون المرافعات المدنية والتجارية , article 315
- retrieved instead:
    - قانون المرافعات المدنية والتجارية وفقاً لأحدث التعديلات — قسم 3 — الكتاب الاو (score 3.60)
    - قانون المرافعات — الكتاب الثاني › الباب الاول › الفصل السادس — مادة 313–مادة 3 (score 3.18)
    - قانون المرافعات — الكتاب الثاني › الباب الثالث › الفصل الاول — مادة 396–مادة 3 (score 2.75)

**`dq_082`** (natural) — إذا كنت مواطناً وجدت أن مستند قانوني مقدم في دعوى قضائية مزور، فهل يمكن للمحكمة أن تقرر بطلان هذا المستند دون أن يتم تقديم دعوى بالتزوير؟ وما هي الإجراءات التي يجب على المحكمة اتباعها في هذه الحالة؟

- gold: قانون الإثبات, article 58
- retrieved instead:
    - القرائن — الطعن رقم 537 لسنة 40 (score 3.42)
    - الإدعاء بالتزوير — الطعن رقم 222 لسنة 36 (score 2.44)
    - دعوى التزوير الفرعية — الطعن رقم 52 لسنة 8 (score 2.34)

**`dq_084`** (natural) — إذا طلبت المحكمة مني أن أشهد في قضية معينة، هل يمكنها أن تستدعي شهوداً آخرين دون طلب مني؟

- gold: قانون الإثبات, article 70
- retrieved instead:
    - الاجراءات امام محكمة الجنايات — الطعن رقم 499 لسنة 37 (score 1.09)
    - قانون الإجراءات الجنائية — الكتاب الثاني › الفصل السابع — مادة 277 (score 0.40)
    - كود قانون الأجراءات الجنائية — الكتاب الاول › الباب الرابع › الفصل الرابع —  (score 0.12)

**`dq_088`** (natural) — إذا حكمت المحكمة الجنائية على شخص، هل يجب أن يأخذ القاضي المدني في اعتباره هذا الحكم عند صدور حكمه المدني؟

- gold: قانون الإثبات, article 102
- retrieved instead:
    - حجية الحكم — الطعن رقم 583 لسنة 47 (score 2.35)
    - دعوى مدنية نظرها — الطعن رقم 222 لسنة 45 (score 2.21)
    - دعوى جنائية نظرها — الطعن رقم 960 لسنة 39 (score 2.05)

**`dq_094`** (natural) — إذا طلبت من المحكمة ردًا على دعواي في وقت قصير، هل يمكن الطعن في حكمها بشأن هذا الطلب؟ وما هي العقوبة إذا رفضت المحكمة طلب الرد؟

- gold: قانون الإثبات, article 145
- retrieved instead:
    - قانون المرافعات المدنية والتجارية وفقاً لأحدث التعديلات — قسم 2 — الكتاب الاو (score 1.78)
    - قانون المرافعات المدنية والتجارية وفقاً لأحدث التعديلات — قسم 2 — الكتاب الاو (score 1.52)
    - قانون المرافعات — الفصل الثالث — مادة 246–مادة 247 (score 1.51)

**`dq_106`** (natural) — ما هي الخطوات القانونية اللازمة لإبرام اتفاقية جماعية بين النقابة والشركة، وكيف يتم التعامل مع أي اعتراضات محتملة؟

- gold: عمل, article 158
- retrieved instead:
    - قانون رقم 12 لسنة 2003بإصدار قانون العمل المصرى 1 — الكتاب الرابع › الباب الث (score 2.18)
    - العمل — الباب السابع › الفصل الثالث — مادة 152–مادة 153 (score 1.63)
    - عمل — قسم 2 — الكتاب الرابع › الباب الاول — مادة 152–مادة 153 (score 1.18)

**`dq_121`** (natural) — ما هو القانون الذي تم إلغاؤه بموجب هذه المادة؟ وما هي النتائج القانونية المتوقعة من هذا الإلغاء؟

- gold: قوانين_الأحوال_الشخصية, article 2
- retrieved instead:
    - قانون هدم المباني — جزء 5/5 (score -0.64)
    - العلامات والبيانات التجارية — قسم 3 — الباب السابع — مادة 42–مادة 43 (score -0.73)
    - حقوق سياسية — قانون رقم 73 لسنة 1956 — الباب الخامس — مادة 55 (score -1.15)

**`dq_129`** (natural) — ما هي الظروف التي لا يمكن فيها أن ينكر الزوج النسب لولده أو ابنته؟

- gold: قوانين_الأحوال_الشخصية, article 15
- retrieved instead:
    - ثبوت النسب ونفيه — الكتاب الرابع — الطعن رقم 47 لسنة 55–الطعن رقم 124 لسنة 56 (score 1.15)
    - ثبوت النسب ونفيه — الكتاب الرابع — الطعن رقم 10 لسنة 41 (score 0.87)
    - قانون الخلع — قسم 2 — الباب الرابع — مادة 14–مادة 15 (score 0.76)

**`dq_147`** (natural) — هل ينطبق القانون على المستأجر الأجنبي الذي يريد تمديد عقده في مصر؟

- gold: ألايجارات والبيوع, article 48
- retrieved instead:
    - إمتداد عقد الإيجار — الباب الاول — الطعن رقم 2320 لسنة 55 (score 2.08)
    - انتهاء عقد الايجار — الطعن رقم 2737 لسنة 56 (score 0.66)
    - إمتداد عقد الإيجار — الباب الاول › الفصل الثالث — الطعن رقم 417 لسنة 54 (score 0.00)

**`dq_167`** (natural) — ما العقوبة القانونية التي يمكن أن يتعرض لها صاحب العمل إذا لم يلتزم بقوانين السلامة والصحة المهنية في مكان العمل؟

- gold: قانون العمل الموحد, article 255
- retrieved instead:
    - قانون رقم 12 لسنة 2003بإصدار قانون العمل المصرى 1 — الكتاب السادس › الباب الا (score 5.62)
    - العمل — الكتاب الثاني — مادة 255–مادة 256 (score 5.02)
    - عمل — قسم 2 — الكتاب الثاني — مادة 256 (score 4.79)

