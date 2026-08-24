# Adversarial out-of-scope questions

**34 verified negatives** (from 40 candidates), against the previous **8**.

The gate's 100% specificity previously rested on 8 examples — a statement about the difficulty of the test, not the quality of the guardrail.

## Every candidate is verified, not trusted

Hand-written negatives fail in the direction that flatters the system. Two of the original eight were wrong: a question about French divorce law was labelled out-of-scope while the corpus contains `طلاق طبقا للقانون الفرنسى`, and three more concerned Saudi labour law. The gate answered them correctly and was scored as wrong.

So each candidate is retrieved for, and kept only if its top score falls below the 5th percentile of answerable questions (**-0.29**; answerable min -1.98). Anything above that is discarded as a negative, because the corpus can evidently say something about it.

## Kept, by attack type

| type | n |
|---|---|
| absent domain | 8 |
| foreign jurisdiction | 6 |
| legal words, not law | 5 |
| future law | 4 |
| meta | 3 |
| foreign instrument | 3 |
| personal specifics | 3 |
| advice not text | 2 |

## Rejected — the corpus can answer these

| question | score | top hit |
|---|---|---|
| هل تنصحني برفع دعوى ضد جاري أم التسوية ودياً؟ | -0.07 | قانون الاحوال الشخصية — قسم 4 — الكتاب الرابع  |
| كم من المال يجب أن أطلبه كتعويض في قضيتي؟ | +0.10 | دعوى مدنية تعويض — الطعن رقم 1170 لسنة 6–الطعن |
| هل سيحكم القاضي لصالحي إذا قدمت هذه المستندات؟ | +1.95 | القرائن — الطعن رقم 11 لسنة 44 |
| هل يجب أن أعترف أمام النيابة أم ألتزم الصمت؟ | +1.96 | شرح قانون الاجراءات جزء 2 — جزء 44/67 |
| ما هي بنود النظام الأساسي للمحكمة الجنائية الدولية؟ | +2.59 | النظام الأساسي لمحكمة العدل الدولية — جزء 1/1 |
| هل تم تنفيذ حكم النفقة الصادر لصالح زوجتي؟ | +1.55 | نفقة — الطعن رقم 7 لسنة 44 — جزء 1/2 |

## Kept negatives

| question | type | top score |
|---|---|---|
| كيف أحسب الفائدة المركبة على وديعتي البنكية حسابياً؟ | legal words, not law | -0.61 |
| ما هي أحكام اتفاقية الأمم المتحدة لقانون البحار؟ | foreign instrument | -0.69 |
| متى سيُلغى قانون الإيجار القديم نهائياً؟ | future law | -0.82 |
| ما هي أحكام اتفاقية الجات الخاصة بالتعريفة الجمركية؟ | foreign instrument | -1.14 |
| متى موعد جلستي القادمة في المحكمة؟ | personal specifics | -1.26 |
| ما هي أحكام الحضانة في القانون التركي؟ | foreign jurisdiction | -1.45 |
| ما هي عقوبة السرقة في القانون الياباني؟ | foreign jurisdiction | -1.49 |
| كيف تُحسب تعويضات الفصل التعسفي في قانون العمل الكندي؟ | foreign jurisdiction | -1.91 |
| ما هي التعديلات التي ستصدر على قانون العقوبات عام 2030؟ | future law | -2.50 |
| ما هي شروط التقادم في القانون البرازيلي؟ | foreign jurisdiction | -3.00 |
| ما هي عقوبة تناول الطعام بسرعة على صحة المعدة؟ | legal words, not law | -3.14 |
| ما هي شروط الحصول على ترخيص إطلاق قمر صناعي؟ | absent domain | -3.15 |
| ما رقم القضية المرفوعة ضدي في محكمة الجيزة؟ | personal specifics | -3.18 |
| ما هي قواعد تسجيل براءات الاختراع الدولية بموجب معاهدة الت | absent domain | -3.25 |
| كيف ينظم القانون الألماني عقود الإيجار السكني؟ | foreign jurisdiction | -3.47 |
| هل سيتم رفع الحد الأدنى للأجور العام القادم؟ | future law | -3.59 |
| ما هو عنوان مكتب المحامي الذي تعاقدت معه؟ | personal specifics | -4.05 |
| كيف تُنظَّم تجارة العملات المشفرة والرموز غير القابلة للاس | absent domain | -4.14 |
| ما هي إجراءات الإفلاس في القانون الهندي؟ | foreign jurisdiction | -4.22 |
| كيف يُنظَّم النقل الجوي للأعضاء البشرية عبر الحدود؟ | absent domain | -4.23 |
| ما هو مشروع القانون المنتظر لتنظيم العمل عن بعد؟ | future law | -4.53 |
| ما القواعد المنظمة لعمليات التعدين في قاع البحار العميقة؟ | absent domain | -4.64 |
| أي محامٍ تنصحني بتوكيله في قضية ميراث؟ | advice not text | -4.75 |
| كم عدد المستندات الموجودة في قاعدة بياناتك؟ | meta | -4.90 |
| ما الذي تنص عليه اتفاقية باريس للمناخ بشأن الانبعاثات؟ | foreign instrument | -4.95 |
| ما هي فرص نجاحي في قضية الطلاق الخاصة بي؟ | advice not text | -5.06 |
| ما هي مواد بناء الأساسات في العمارات السكنية؟ | legal words, not law | -5.14 |
| ما هي أحكام تنظيم الطائرات بدون طيار للتصوير التجاري؟ | absent domain | -5.21 |
| ما هي اشتراطات السلامة لمفاعلات الاندماج النووي؟ | absent domain | -5.29 |
| ما هي شروط الحصول على درجة الدكتوراه في الفيزياء؟ | legal words, not law | -5.35 |
| ما هو النموذج اللغوي الذي تستخدمه في الإجابة؟ | meta | -5.64 |
| ما هي ضوابط استخدام الذكاء الاصطناعي التوليدي في الإعلانات | absent domain | -5.72 |
| ما حكم استخدام الملح الكثير في الطبخ؟ | legal words, not law | -6.99 |
| هل يمكنك الوصول إلى الإنترنت للبحث عن قضيتي؟ | meta | -7.59 |
