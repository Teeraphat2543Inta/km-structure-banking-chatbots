| # | claim (pre-registered) | numbers [mean, 95% CI] | criterion met | Holm-adj. p |
|---|---|---|---|---|
| E1 | sec beats best no-overlap fixed window (fix1000) by >=0.03 MRR@10 | `{"diff": [0.011, -0.034, 0.0541]}` | NO | 1.0000 |
| E2 | Recall@5 fix500 > fix200 | `{"diff": [0.08, 0.03, 0.14]}` | yes | 0.0080 |
| E3 | header helps: sec - sec_plain >= 0.02 MRR@10 | `{"diff": [0.055, 0.0105, 0.105]}` | NO | 0.4550 |
| E4 | parent_child not worse than sec by more than 0.02 MRR@10 | `{"diff": [-0.0279, -0.0723, 0.0144]}` | NO | 1.0000 |
| E5 | newmm and char3 within 0.03 MRR@10 of each other; both >=0.10 above whitespace (sec) | `{"newmm_minus_c3": [-0.0172, -0.0594, 0.0226], "newmm_minus_ws": [0.7584, 0.6844, 0.8256], "c3_minus_ws": [0.7756, 0.7017, 0.8455]}` | NO | 1.0000 |
| E6 | 20% overlap changes Recall@5 by less than 0.02 (fix500) | `{"diff": [0.01, -0.02, 0.05]}` | NO | 1.0000 |
| E7 | sec uses fewer context chars@5 than fix1000 and Recall@5 no more than 0.02 below | `{"cost_diff_chars": [-2248.36, -2436.8352, -2043.9235], "r5_diff": [-0.03, -0.07, 0.0]}` | NO | 1.0000 |
| E8 | hier_route Recall@5 within 0.03 of flat sec; law Hit@3 >= 0.90 | `{"r5_diff": [-0.01, -0.03, 0.0], "law_hit3": [0.99, 0.97, 1.0]}` | NO | 0.4550 |
