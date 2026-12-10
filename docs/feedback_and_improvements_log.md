# Feedback and improvements log

| Date | Source | Issue | Change made |
|---|---|---|---|
| Week 4 | Self-review | Raw annual counts made 2023 look like a 30% fall | Compared years on complaints per day and like-for-like 1 Jan – 28 Aug (2023 is +11.3% vs 2022) |
| Week 4 | Self-review | Timely rate would drop to 93.8% if blanks were counted as No | Blanks (all In progress) excluded from the denominator and reported separately, as the brief requires |
| Week 4 | Self-review | Forwarding interval looked like a product-performance measure | Added channel to the model; referral channel explains most delay; web-only product effect ε² = 0.004 |
| Week 4 | Self-review | Falling monetary-relief share could be product mix or open 2023 complaints | Adjusted for product and channel and re-ran on 2017–2022: no significant trend without 2023 |
| Week 4 | Self-review | Poisson trend model was overdispersed (χ²/df = 24) | Switched to negative binomial with HAC standard errors |
| Week 4 | Self-review | Sparse χ² cells (8 "Closed" records, 39 student-loan complaints) | Excluded "Closed" from response tests and merged the smallest loan products; asserted no expected count < 5 |
| Week 4 | Self-review | 1,494 rows identical except Complaint ID | Kept (distinct IDs) and added a robustness check without them |
| Week 4 | Self-review | Product × issue χ² would be trivially significant because issues depend on product | Reported issue concentration by product instead of a misleading test |
| | Mentor / peer | *(add feedback here)* | |
