# Evaluation results

20 questions · 96 chunks · relevance = same scheme AND same section (any language).

## Overall

| Preset | R@1 | R@3 | R@5 | MRR@10 | Scheme@1 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.65 | 0.90 | 1.00 | 0.78 | 0.95 | 0.0 | 0.0 |
| char | 0.75 | 0.90 | 1.00 | 0.83 | 1.00 | 0.1 | 0.2 |
| hybrid | 0.65 | 1.00 | 1.00 | 0.80 | 1.00 | 0.1 | 0.2 |
| hybrid+expand | 0.75 | 1.00 | 1.00 | 0.86 | 1.00 | 0.2 | 0.3 |

## Recall@3 by query language

| Preset | en | hi | te | hinglish | tenglish |
|---|---|---|---|---|---|
| bm25 | 1.00 | 1.00 | 0.67 | 0.75 | 1.00 |
| char | 1.00 | 1.00 | 1.00 | 1.00 | 0.33 |
| hybrid | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid+expand | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Failures (not in top 3)

### bm25 (2)

- [te] పీఎం కిసాన్ డబ్బులు ఎన్ని విడతల్లో వస్తాయి? — gold `pm_kisan / benefits`, got pm_kisan:te:apply, pm_kisan:te:documents, pm_kisan:te:eligibility
- [hinglish] suraksha bima me accident ho jaye to kitna paisa milta hai — gold `pmsby / benefits`, got pmsby:en:apply, pmsby:en:documents, pmsby:en:eligibility

### char (2)

- [tenglish] mudra loan ki emi papers kavali — gold `mudra / documents`, got mudra:en:apply, mudra:en:benefits, mudra:en:eligibility
- [tenglish] sukanya account lo eppudu varaku dabbulu veyyali — gold `sukanya / benefits`, got sukanya:en:eligibility, sukanya:en:apply, sukanya:en:documents

### hybrid (0)


### hybrid+expand (0)

