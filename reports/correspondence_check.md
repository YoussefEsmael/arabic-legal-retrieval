# Question-article correspondence verification

Checks a different failure mode than leakage filtering or the faithfulness judge: whether a drafted question **specifically and unambiguously** matches the article it was drafted from, rather than being answerable (or equally answerable) by unrelated law.

## Checker calibration

Measured on known-label pairs before trusting it on real data — the same discipline as `judge_validation.md`. Positive cases pair a question with its real source article; negative cases pair the same question with an unrelated article from a *different* domain.

- True positive rate (real matches confirmed): **87%**
- True negative rate (cross-domain mismatches rejected): **100%**

This measures whether the checker catches an *obvious* mismatch (different domain entirely). It does not measure near-miss detection — a question answered by a neighbouring article in the *same* law — which is a harder problem than this pass attempts.

## Results

- Questions checked: **205**
- Confirmed (answers the question, specific to this article): **175**
- Flagged for review: **30**

## Manual review of the flagged questions (post-hoc)

The automated checker's 87% true-positive rate means roughly 27 of 205 *real*
matches were statistically expected to be falsely flagged just from checker
noise — so the raw "30 flagged" count is not directly actionable, and every
flagged case was read by hand against its gold article text before any
question was removed.

**22 of 30 were checker false negatives**, not real problems. The dominant
pattern: lookup questions ("what does article N say") were penalized as "too
general to be specific to one article" — but a lookup question is tautologically
correct once the article number is independently verified, which is exactly
what the anchoring step already does. Several natural-language flags were also
wrong on inspection — e.g. `dq_027` asks about article 248 and the gold text
*literally begins* "مادة 248 :", an exact match the checker rejected because the
article body doesn't restate its own parent law's citation (which real statute
text never does).

**8 were genuine drafting drift and were dropped from the eval set:**
`dq_040`, `dq_042`, `dq_107`, `dq_128`, `dq_133`, `dq_134`, `dq_135`, `dq_143`.
Each conflates the drafted question with a different (sometimes structurally
similar) legal concept than what its source article actually addresses — e.g.
`dq_133` asks about a father blocking his daughter's inheritance, but the gold
article is actually about grandsons and granddaughters blocking each other, a
different relationship. All 8 are from the new domain slice; the original 33
criminal-law questions all held up.

Domain slice after pruning: 172 → **164** questions. Combined eval set:
**209** questions, **197** retrievable.

## A real ambiguity found while reviewing, not fixed but documented

While reading the flagged civil-procedure questions, a genuine "same words,
different legal content" case turned up in the corpus itself — not a drafting
error. Two separate documents both contain a "مادة 248":

- `doc_00001`, `قانون المرافعات` (the main code, 502 articles, 1-500): "...if
  the appealed ruling is based on a legal violation..." — no value threshold.
- `doc_00176`/`doc_02370`, `تعديل قانون المرافعات بالقانون رقم 76 لسنة 2007`
  (a 2007 amendment, only 13 articles, numbered 48-479): "...if the claim's
  value exceeds 100,000 EGP, or is unvalued..." — adds a monetary threshold
  absent from the main text.

Same law family, same article number, materially different substantive rule
depending on which edition is meant. This is handled correctly by
construction rather than by luck: each lookup question names its specific
source document, and gold probes are sampled from that document's exact text,
so a retrieval hit on the wrong edition's article 248 is correctly scored as a
miss, not credited. No action taken beyond documenting it — it is a genuine
property of the underlying corpus (multiple editions of the same law coexist
as separate documents) and a reminder that "which edition" is itself a fact a
retrieval system over legal text has to get right.

## Flagged questions (raw checker output, before manual review)

**`q_001`** (criminal_law) — ما حكم المادة 3 في قانون الإجراءات الجنائية؟

- checker: answers=False specific=False
- reason: النص لا يحتوي على معلومات مباشرة عن المادة 3 في قانون الإجراءات الجنائية، وهو سؤال عام لا يمكن الرد عليه بمجرد النظر في النص المقدم.
- article excerpt: لا يجوز أن ترفع الدعوى الجنائية إلا بناء على شكوى شفهية أو كتابية من المجني عليه أو من وكيله الخاص ، إلى النيابة العامة أو إلى أحد مأموري الضبط القضائ...

**`q_006`** (criminal_law) — ماذا تنص عليه المادة 205 من قانون الإجراءات الجنائية؟

- checker: answers=False specific=False
- reason: النص لا يحتوي على إجابة واضحة للسؤال الخاص بالمادة 205، وهو عام وعندما يكون السؤال عن مادة معينة يجب وجود ذكر لهذه المادة في النص.
- article excerpt: للقاضي الجزئي أن يقدر كفالة للإفراج عن المتهم كلما طلبت النيابة العامة الأمر بامتداد الحبس . وتراعي فى ذلك أحكام المواد من (146 إلى 150).
وللنيابة الع...

**`q_007`** (criminal_law) — ما حكم المادة 232 في قانون الإجراءات الجنائية؟

- checker: answers=False specific=False
- reason: النص لا يحتوي على إجابة واضحة للسؤال الخاص بالمادة 232 من قانون الإجراءات الجنائية، وسؤال عام لدرجة أنه يمكن أن ينطبق عليه أي مادة قانونية ذات صلة.
- article excerpt: تحال الدعوى إلى محكمة الجنح والمخالفات بناء على أمر يصدر من قاضي التحقيق أو محكمة الجنح المستأنفة منعقدة فى غرفة المشورة أو بناء على تكليف المتهم مباش...

**`q_016`** (criminal_law) — إذا كان هناك نزاع حول الحكم الصادر من محكمة أول درجة في جريمة، كيف يتم التعامل مع هذا النزاع وفقاً للقانون؟

- checker: answers=True specific=False
- reason: النص يصف الإجراءات المتعلقة بالنزاع حول الحكم الصادر من محكمة أول درجة بشكل عام، لكنه لا يحدد جريمة معينة.
- article excerpt: يقدم النزاع إلى المحكمة بواسطة النيابة العامة على وجه السرعة ، ويعلن ذو الشأن بالجلسة التي تحدد لنظره ، وتفصل المحكمة فيه فى غرفة المشورة بعد سماع الن...

**`q_027`** (criminal_law) — ما العقوبة القانونية لمن يهدم منزلًا غير ملكه دون وجه حق في منطقة سكنية؟

- checker: answers=True specific=False
- reason: النص يحتوي على إجابة واضحة، لكن السؤال عام لدرجة أنه قد ينطبق على مواد قانونية أخرى.
- article excerpt: كل من هدم أو أتلف عمداً شيئاً من المباني أو الأملاك أو المنشآت المعدة للنفع العام أو الأعمال المعدة للزينة ذات القيمة التذكارية أو الفنية ، وكل من قطع...

**`dq_010`** (civil) — ما حكم المادة 452 في القانون المدني؟

- checker: answers=False specific=False
- reason: السؤال عام ولا يحدده السياق الخاص بالمادة، مما يجعل أي مادة قانونية قد تبدو أنها تجيب عنه.
- article excerpt: مادة 452- (1) تسقط بالتقادم دعوى الضمان اذا انقضت سنة من وقت تسليم المبيع ولو لم يكشف المشتري العيب الا بعد ذلك ما لم يقبل البائع ان يلتزم بالضمان لمد...

**`dq_026`** (civil_procedure) — اشرح لي مضمون المادة رقم 48 من تعديل قانون المرافعات بالقانون رقم 76 لسنة 2007.

- checker: answers=False specific=False
- reason: النص لا يجيب بشكل واضح على السؤال العام، ويكون الإجابة مماثلة لأي مادة أخرى تتعلق بولاية المحاكم.
- article excerpt: مادة (48) : تختص محكمة الاستئناف بالحكم فى قضايا الاستئناف التى ترفع اليها عن الاحكام الصادرة ابتدائيا من المحاكم الابتدائية و كذلك عن الاحكام الصادرة...

**`dq_027`** (civil_procedure) — ماذا تنص عليه المادة 248 من تعديل قانون المرافعات بالقانون رقم 76 لسنة 2007؟

- checker: answers=False specific=False
- reason: النص يتحدث عن آلية الطعن أمام محكمة النقض وليس تعديل قانون المرافعات بالقانون رقم 76 لسنة 2007.
- article excerpt: مادة 248 : للخصوم ان يطعنوا امام محكمة النقض فى الاحكام الصادرة من محاكم الاستئناف اذا كانت قيمة الدعوى تجاوز مائه الف جنية او كانت غير مقدرة القيمة و...

**`dq_028`** (civil_procedure) — ما حكم المادة 251 في تعديل قانون المرافعات بالقانون رقم 76 لسنة 2007؟

- checker: answers=False specific=False
- reason: النص لا يتحدث عن القانون رقم 76 لسنة 2007 ولا يتعلق بتعديلات قانون المرافعات، وبالتالي لا يجيب بشكل مباشر على السؤال المطروح.
- article excerpt: مادة 251: لا يترتب على الطعن بطريق النقض وقف تنفيذ الحكم و مع ذلك يجوز لمحكمة النقض ان تامر بوقف تنفيذ الحكم مؤقتا اذا طلب ذلك فى صحيفة الطعن و كان يخ...

**`dq_031`** (civil_procedure) — ما حكم المادة 274 في تعديل قانون المرافعات بالقانون رقم 76 لسنة 2007؟

- checker: answers=False specific=False
- reason: النص القانوني لا يتحدث عن قانون المرافعات أو القانون رقم 76 لسنة 2007، وبالتالي لا يجيب بشكل مباشر على السؤال المطروح.
- article excerpt: مادة 274 يجرى التنفيذ تحت اشراف ادارة للتنفيذ تنشا بمقر كل محكمة ابتدائية و يجوز بقرار من وزير العدل انشاء فروع لها بدائرة محكمة جزئية. و يراس ادارة ا...

**`dq_040`** (civil_procedure) — إذا كنت شخصاً قام ببيع سلع على أقساط ودفع الثمن فورا، وأصر المشتري على عدم دفع الأقساط، هل يمكنني إعادة البيع؟ وما هو العقاب الذي سيقع على المشتري في هذه الحالة؟

- checker: answers=False specific=False
- reason: النص القانوني لا يتناول حالات البيع على أقساط ولا العقوبات المرتبطة بتأخير الدفع، مما يجعل الإجابة غير محددة وعامة.
- article excerpt: مادة (389) : ان لم يدفع الراسي عليه المزاد الثمن فورا وجبت اعادة البيع علي ذمته بالطريقة المتقدمة باي ثمن كان ويعتبر محضر البيع سندا تنفيذيا بفرق الثم...

**`dq_042`** (civil_procedure) — ما الأثر القانوني لصدور قانون جديد يعدل قانون المرافعات المدنية والتجارية؟

- checker: answers=False specific=False
- reason: النص يتحدث عن إلغاء أجزاء معينة من قانون المرافعات المدنية والتجارية، وليس عن آثار قانون التعديل ذاته.
- article excerpt: مادة 1- يلغي قانون المرافعات المدنية والتجارية الصادر بالقانون رقم 77 لسنة 1949 عدا الباب السابع من الكتاب الاول الخاص باجراءات الاثبات والفصل الثانى ...

**`dq_083`** (evidence) — إذا كان الخصم قد كتب توكيلًا أو عقدًا، هل يمكن أن يعتبر هذا الكتابة كشهادة في المحكمة؟

- checker: answers=True specific=False
- reason: النص يحدد شروط تقبل الكتابة كإثبات، لكن الإجابة ليست خاصة بالمادة الواحدة فقط.
- article excerpt: مادة 62 يجوز الاثبات بشهادة الشهود فيما كان يجب اثباته بالكتابة اذا وجد مبدا ثبوت الكتابة . وكل كتابة تصدر من الخصم ويكون من شانها ان تجعل وجود التصرف...

**`dq_084`** (evidence) — إذا طلبت المحكمة مني أن أشهد في قضية معينة، هل يمكنها أن تستدعي شهوداً آخرين دون طلب مني؟

- checker: answers=True specific=False
- reason: النص يشير إلى أن المحكمة يمكنها استدعاء شهود آخرين دون طلب من الشاهد، لكن الإجابة ليست محددة لهذه المادة فقط.
- article excerpt: مادة 70 للمحكمة من تلقاء نفسها ان تامر بالاثبات بشهادة الشهود فى الاحوال التى يجيز القانون فيها الاثبات بشهادة الشهود متى رات فى ذلك فائدة للحقيقة كما...

**`dq_088`** (evidence) — إذا حكمت المحكمة الجنائية على شخص، هل يجب أن يأخذ القاضي المدني في اعتباره هذا الحكم عند صدور حكمه المدني؟

- checker: answers=False specific=True
- reason: النص لا يجيب بشكل مباشر على السؤال المطروح، بل يتحدث عن ارتباط القاضي المدني بالحكم الجنائي في الوقائع التي فصل فيها الحكم الجنائي.
- article excerpt: مادة 102 لا يرتبط القاضي المدني بالحكم الجنائي الا فى الوقائع التي فصل فيها هذا الحكم وكان فصله فيها ضرورياً . الباب الخامس ا5 الاقرار واستجواب الخصوم...

**`dq_107`** (labor) — إذا كان هناك نزاع بين الأطراف حول عقد، وتم تحكيمه، فما هي الخطوات التي يجب اتباعها لتحديد الحكم النهائي؟

- checker: answers=True specific=False
- reason: النص يصف الإجراءات العامة لصدور الحكم بعد تحكيم النزاع، لكنه لا يحدد الخطوات التفصيلية بشكل محدد.
- article excerpt: مادة 187: تطبق هيئة التحكيم القوانين المعمول بها ، فاذا لم يوجد نص تشريعي يمكن تطبيق حكم القاضي بمقتضى العرف ، فاذا لم توجد بمقتضى مبادئ الشريعة الاسل...

**`dq_112`** (labor) — إذا واجهت هيئة التحكيم مشكلة قانونية لم يرد لها نص في القانون، فكيف يتم صدور الحكم؟

- checker: answers=True specific=False
- reason: النص يحتوي على إجابة واضحة لسؤال عام حول كيفية صدور الحكم في حالة عدم وجود نص قانوني، لكنه لا يقتصر على هذه المادة فقط.
- article excerpt: مادة 187: تطبق هيئة التحكيم القوانين المعمول بها ، فاذا لم يوجد نص تشريعي يمكن تطبيق حكم القاضي بمقتضى العرف ، فاذا لم توجد بمقتضى مبادئ الشريعة الاسل...

**`dq_118`** (labor) — إذا حدث خلاف بين العامل والصاحب من العمل، كيف يجب أن يتعامل الوسيط وفقاً للقانون؟

- checker: answers=True specific=False
- reason: النص يحدد مسؤوليات الوسيط بشكل عام دون تخصيصه لخلاف بين العامل والصاحب من العمل.
- article excerpt: مادة 176- على الوسيط ان يبذل مساعيه للتقريب بين وجهات نظر طرفى النزاع, فاذا لم يتمكن من تحقيق ذلك كان عليه ان يقدم للطرفين كتابة ما يقترحه من توصيات ل...

**`dq_122`** (personal_status) — ما هي الخطوات القانونية اللازمة لتنفيذ حكم قضائي يشمل دخول منزل شخص آخر؟

- checker: answers=True specific=False
- reason: النص يحدد الإجراءات اللازمة لدخول المنزل ويشير إلى قاضي التنفيذ، لكنه لا يفصل بشكل محدد الخطوات القانونية.
- article excerpt: مادة 3 : يراعي في جميع الاحوال ان تتم اجراءات التنفيذ ودخول المنازل وفقا لما يامر به قاضى التنفيذ , ويجوز اعادة التنفيذ بذات السند التنفيذى كلما اقتضى...

**`dq_125`** (personal_status) — إذا عثرت على زوجي المفقود وتبين أنه حي، هل أستطيع الزواج منه مرة أخرى؟ وماذا لو كان شخص آخر قد تزوج مني في غيابه؟

- checker: answers=True specific=False
- reason: النص يحدد شروط الزواج من الزوج المفقود بعد العثور عليه حياً، لكنه لا يجيب بشكل محدد على حالة تزوج شخص آخر في غياب الزوج الأصلي.
- article excerpt: مادة 8 اذا جاء المفقود او لم يجيئ وتبين انه حي فزوجتة له ، ما لم يتمتع الثاني بها غير عالم بحياة الاول فان تمتع بها الثاني غير عالم بحياتة كانت للثاني...

**`dq_126`** (personal_status) — إذا كان شخص مسلم يترك وصية لشخص غير مسلم، هل يمكن أن تُقبل هذه الوصية قانونياً؟ وما هي الظروف التي قد تمنع قبولها؟

- checker: answers=True specific=False
- reason: النص يحتوي على إجابة واضحة لكن السؤال العام قد يجعل أي مادة قانونية تبدو ذات صلة.
- article excerpt: مادة 9 تصبح الوصية مع اختلاف الدين والمادة والملة وتصح مع اختلاف الدارين ما لم يكن الموصي تابعا لبلد اسلامي والموصي له غير مسلم تابع لبلد غير اسلامي ت...

**`dq_128`** (personal_status) — ما هي الخطوات التي يجب اتباعها بعد نشر القرار؟

- checker: answers=False specific=False
- reason: النص لا يحتوي على تفاصيل عن الخطوات بعد نشر القرار، ويبدو أنه مجرد إشعار بنشر القرار وموعد بدء العمل به.
- article excerpt: مادة 12 : ينشر هذا القرار في الوقائع المصرية , ويعمل به من غاليوم التالى لتاريخ نشره . صدر في 6 / 3 / 2000 وزير العدل المستشار / فاروق سيف النصر وزارة...

**`dq_133`** (personal_status) — ما هي الحالات التي يحجب فيها الأب ابنته في قانون الأحوال الشخصية؟

- checker: answers=True specific=False
- reason: النص يحدد الحالات التي يحجب فيها الأب ابنته، لكن السؤال العام حول 'ما هي الحالات التي يحجب فيها الأب ابنته' يجعله غير محدود لقانون معين.
- article excerpt: مادة 27 يحجب كل من الابن وابن الابن وان نزل بنت الابن التي تكون انزل منه درجة ويحجبها ايضا بنتان او بنتا ابن اعلا منهما درجة ما لم يكن معها يعصبها طبق...

**`dq_134`** (personal_status) — إذا ورثت أختي من والدتها وجدنا أنها حامل عند كتابة الوصية، فهل يحق لي أن أطالب بقسم من الميراث؟ وما هي شروط صحة هذه الوصية في حالة الحمل؟

- checker: answers=False specific=True
- reason: النص القانوني لا يجيب بشكل مباشر على السؤال الخاص بالميراث والوصية في حالة الحمل، بل يتحدث عن شروط صحة الوصية في حالات الحمل فقط.
- article excerpt: مادة 35 تصح الوصية للحمل في الاحوال الاتية : اذا اقر الموصي وجود الحمل وقت الوصية وولد حيا لخمسة وستين وثلاثمائة يوم فاقل من وقت الوصية . اذا لم يقر ا...

**`dq_135`** (personal_status) — إذا كان شخص حرر Will يترك ميراثاً لمعتقة، هل يمكن أن يرثها ابنه أو ابنته؟ وإذا لم يكن لهما أقارب من الذكور، من سيورث هذه الميراث؟

- checker: answers=False specific=False
- reason: النص القانوني لا يجيب بشكل واضح على السؤال المطروح، ويتعلق بحالات الوراثة في حالة العتق وليس الوصايا.
- article excerpt: مادة 40 يرث المولي ذكرا او انثي معتقة علي اي وجة كان العتق وعند عدمة يقوم مقامة عصبتة بالنفس علي ترتيبهم المبين بالمادة 17 علي الا ينقص نصيب الجد عن ا...

**`dq_139`** (personal_status) — ما هي الطرق المتاحة للطعن في الأحكام والقرارات الصادرة وفقاً لقانون الأحوال الشخصية؟

- checker: answers=True specific=False
- reason: النص يحتوي على الإجابة ولكنها عامة لجميع القوانين المرافعات المدنية والتجارية وليس فقط قانون الأحوال الشخصية.
- article excerpt: مادة 56 : طرق الطعن فى الاحكام والقرارات المبينة فى هذا القانون هى الاستئناف والنقض والتماس اعادة النظر وتتبع فيما لم يرد بها حكم خاص فى المواد الاتية...

**`dq_143`** (personal_status) — إذا ورث شخصان من ميراث أبهم، وأوصى الأب بثلث الميراث لشخص ثالث، فما هو حصة كل من الورثين والشخص الثالث؟

- checker: answers=False specific=False
- reason: النص القانوني لا يحدد حصة كل من الورثين والشخص الثالث بشكل واضح لسؤال محدد، بل يقدم قواعد عامة للوصايا.
- article excerpt: مادة 77 : اذا اوصى الميت لمن وجبت له الوصية باكثر من نصيبة كانت الزيادة وصية اختيارية وان اوصى له باقل من نصيبة وجب له ما يملكة . وان اوصى لبعض من وجب...

**`dq_147`** (rent) — هل ينطبق القانون على المستأجر الأجنبي الذي يريد تمديد عقده في مصر؟

- checker: answers=False specific=True
- reason: النص لا يتحدث عن المستأجرين الأجانب بشكل مباشر ولا يوفر معلومات حول عقود التمديد.
- article excerpt: مادة 48 لا يفيد من احكام هذا الفصل سوي الملاك والمستاجرين المصريين . علي ان تسري احكام الفصلين الثاني والرابع من الباب الاول وكذا احكام الفصل الاول من...

**`dq_151`** (rent) — ما هي الأشخاص الذين يمكن أن يستفيدوا من أحكام فصل الإيجار والبيع وفقاً للمادة؟ وهل تشمل هذه الأحكام مشروعات الإسكان والامتداد العمراني؟

- checker: answers=False specific=True
- reason: النص لا يجيب بشكل واضح على السؤال المطروح، ويتعلق بمواد قانونية أخرى غير مذكورة في النص.
- article excerpt: مادة 48 لا يفيد من احكام هذا الفصل سوي الملاك والمستاجرين المصريين . علي ان تسري احكام الفصلين الثاني والرابع من الباب الاول وكذا احكام الفصل الاول من...

**`dq_156`** (rent) — إذا كنت تؤجر مكاناً لفتح محل تجاري، هل ينطبق قانون الإيجارات على عقدي الإيجار والقوانين الأخرى؟

- checker: answers=True specific=False
- reason: النص يحدد شروط تطبيق القانون على الأماكن المؤجرة لغير أغراض السكن، لكنه لا يجيب بشكل مباشر على العقوبات أو التفاصيل الأخرى التي قد تكون مطلوبة في الإجابة العامة.
- article excerpt: مادة ( 2 ) : تسري احكام هذه اللائحة علي الاماكن المؤجرة لغير اغراض السكني ، التي يحكمها القانونـا رقما ( 49 لسنة 1977 ، 136 لسنة 1981 ) والقوانين الخا...

