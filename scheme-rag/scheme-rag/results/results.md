# Evaluation results

50 questions · 96 chunks · relevance = same scheme AND same section (any language).

## Overall

| Preset | R@1 | R@3 | R@5 | MRR@10 | Scheme@1 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.70 | 0.94 | 1.00 | 0.82 | 1.00 | 0.0 | 0.0 |
| char | 0.64 | 0.90 | 0.98 | 0.78 | 0.98 | 0.1 | 0.1 |
| hybrid | 0.66 | 0.94 | 1.00 | 0.80 | 1.00 | 0.1 | 0.2 |
| hybrid+expand | 0.96 | 1.00 | 1.00 | 0.98 | 1.00 | 0.2 | 0.3 |

## Recall@3 by query language

| Preset | en | hi | te | hinglish | tenglish |
|---|---|---|---|---|---|
| bm25 | 0.90 | 1.00 | 1.00 | 1.00 | 0.80 |
| char | 1.00 | 0.90 | 1.00 | 1.00 | 0.60 |
| hybrid | 1.00 | 1.00 | 1.00 | 1.00 | 0.70 |
| hybrid+expand | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Failures (not in top 3)

### bm25 (3)

- [en] What is the maturity period of a Sukanya Samriddhi account? — gold `sukanya / benefits`, got sukanya:en:eligibility, sukanya:en:apply, sukanya:en:documents
- [tenglish] ayushman bharat lo entha varaku free vaidyam untundi — gold `pmjay / benefits`, got pmjay:en:apply, pmjay:en:documents, pmjay:en:eligibility
- [tenglish] jan dhan account teravadaniki ye patralu kavali — gold `jan_dhan / documents`, got jan_dhan:en:apply, jan_dhan:en:eligibility, jan_dhan:en:benefits

### char (5)

- [hi] जन धन खाता खोलने के लिए क्या कागज़ात लगते हैं? — gold `jan_dhan / documents`, got jan_dhan:hi:apply, jan_dhan:hi:eligibility, sukanya:hi:documents
- [tenglish] ayushman bharat lo entha varaku free vaidyam untundi — gold `pmjay / benefits`, got pmjay:en:apply, pmjay:en:documents, pmjay:en:eligibility
- [tenglish] atal pension yojana lo nelaku entha pension vastundi — gold `apy / benefits`, got apy:en:eligibility, apy:en:documents, apy:en:apply
- [tenglish] jan dhan account teravadaniki ye patralu kavali — gold `jan_dhan / documents`, got jan_dhan:en:apply, jan_dhan:en:eligibility, jan_dhan:en:benefits
- [tenglish] pm kisan arhata evariki untundi — gold `pm_kisan / eligibility`, got pm_kisan:en:documents, pm_kisan:en:apply, pm_kisan:hi:documents

### hybrid (3)

- [tenglish] ayushman bharat lo entha varaku free vaidyam untundi — gold `pmjay / benefits`, got pmjay:en:apply, pmjay:en:documents, pmjay:en:eligibility
- [tenglish] jan dhan account teravadaniki ye patralu kavali — gold `jan_dhan / documents`, got jan_dhan:en:apply, jan_dhan:en:eligibility, jan_dhan:en:benefits
- [tenglish] pm kisan arhata evariki untundi — gold `pm_kisan / eligibility`, got pm_kisan:en:documents, pm_kisan:en:apply, pm_kisan:hi:documents

### hybrid+expand (0)

