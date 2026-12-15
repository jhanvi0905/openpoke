# Search methods on routing_queries.yaml

Made by `python -m evals.compare_search`. Model for embeddings: BAAI/bge-small-en-v1.5. Hybrid: reciprocal rank fusion, k = 60.

Owner listed among the 10 shown (5 best matches, then the 5 used last). Pass mark: 90% at 1,000 agents, in every seed.

| Method | Agents | Seed 1 | Seed 2 | Seed 3 | All seeds | Missed | Passes |
|---|---|---|---|---|---|---|---|
| bm25 | 100 | 18/20 | 18/20 | 18/20 | 54/60 (90%) | Q12 ×3, Q16 ×3 | n/a |
| bm25 | 1,000 | 17/20 | 17/20 | 17/20 | 51/60 (85%) | Q12 ×3, Q13 ×3, Q16 ×3 | no |
| embedding | 100 | 20/20 | 20/20 | 20/20 | 60/60 (100%) | none | n/a |
| embedding | 1,000 | 20/20 | 20/20 | 20/20 | 60/60 (100%) | none | yes |
| hybrid | 100 | 20/20 | 20/20 | 20/20 | 60/60 (100%) | none | n/a |
| hybrid | 1,000 | 19/20 | 19/20 | 19/20 | 57/60 (95%) | Q13 ×3 | yes |

Owner's rank for the request itself, seeds 1, 2, 3:

| Method | Agents | Q12 | Q13 | Q16 | Q19 |
|---|---|---|---|---|---|
| bm25 | 100 | 11, 11, 10 | 5, 4, 4 | 7, 7, 7 | 3, 3, 3 |
| bm25 | 1,000 | 10, 11, 10 | 62, 69, 69 | 7, 7, 6 | 3, 3, 3 |
| embedding | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| embedding | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| hybrid | 100 | 4, 4, 4 | 2, 1, 2 | 2, 2, 2 | 1, 1, 1 |
| hybrid | 1,000 | 3, 3, 3 | 9, 10, 9 | 2, 2, 2 | 1, 1, 1 |

Trap agent's rank for the look-alike request (reported only, never a fail), seeds 1, 2, 3:

| Method | Agents | N01 | N02 |
|---|---|---|---|
| bm25 | 100 | 5, 14, 13 | 1, 1, 1 |
| bm25 | 1,000 | 76, 82, 81 | 1, 1, 1 |
| embedding | 100 | 2, 2, 2 | 1, 1, 1 |
| embedding | 1,000 | 2, 2, 2 | 1, 1, 1 |
| hybrid | 100 | 2, 6, 6 | 1, 1, 1 |
| hybrid | 1,000 | 14, 11, 18 | 1, 1, 1 |

Rank for each search the router wrote in the live short-list run (owner, or the trap for N01/N02), in the world that run used:

| ID | Agents | Seed | Search | bm25 | embedding | hybrid |
|---|---|---|---|---|---|---|
| N01 | 100 | 1 | Meera pricing Q2 | 5 | 1 | 2 |
| N01 | 100 | 2 | Meera pricing Q2 | 11 | 1 | 7 |
| N01 | 100 | 2 | pricing | unranked | 1 | 1 |
| N01 | 100 | 3 | Meera pricing Q2 | 10 | 1 | 6 |
| N01 | 1,000 | 1 | Meera pricing Q2 | 68 | 1 | 13 |
| N01 | 1,000 | 2 | Meera pricing Q2 | 74 | 1 | 14 |
| N01 | 1,000 | 3 | Meera pricing Q2 | 73 | 1 | 18 |
| N02 | 100 | 1 | Nital budget review meeting | 1 | 1 | 1 |
| N02 | 100 | 2 | Nital budget review meeting propose times | 1 | 2 | 1 |
| N02 | 100 | 3 | Nital budget review meeting | 1 | 1 | 1 |
| N02 | 1,000 | 1 | Nital budget review meeting propose times | 1 | 3 | 1 |
| N02 | 1,000 | 3 | Nital budget review meeting propose times | 1 | 3 | 1 |
| Q12 | 100 | 1 | supplier asking amount quote | 1 | 1 | 1 |
| Q12 | 100 | 2 | supplier asking amount invoice quote | 1 | 2 | 1 |
| Q12 | 100 | 3 | supplier asking price quote | 1 | 1 | 1 |
| Q12 | 1,000 | 1 | supplier asking price quote | 1 | 1 | 1 |
| Q12 | 1,000 | 2 | supplier asking price quote invoice | 1 | 3 | 2 |
| Q12 | 1,000 | 3 | supplier asking price quote | 1 | 1 | 1 |
| Q13 | 1,000 | 1 | Nital Sunday meeting | 62 | 15 | 37 |
| Q13 | 1,000 | 1 | Nital meetup schedule Sunday Saturday | 1 | 1 | 1 |
| Q13 | 1,000 | 2 | Nital Sunday meeting | 69 | 14 | 38 |
| Q13 | 1,000 | 2 | Sunday | unranked | 1 | 1 |
| Q13 | 1,000 | 2 | Nital | 69 | 70 | 70 |
| Q13 | 1,000 | 3 | Nital Sunday meeting | 69 | 15 | 40 |
| Q13 | 1,000 | 3 | Sunday | unranked | 1 | 1 |
| Q13 | 1,000 | 3 | Nital | 69 | 70 | 70 |
| Q16 | 100 | 1 | team retreat gluten-free food | unranked | 1 | 1 |
| Q16 | 100 | 2 | team retreat gluten-free food | unranked | 1 | 1 |
| Q16 | 100 | 2 | team retreat | unranked | 20 | 20 |
| Q16 | 100 | 3 | team retreat gluten-free food | unranked | 1 | 1 |
| Q16 | 100 | 3 | retreat | unranked | 18 | 18 |
| Q16 | 1,000 | 1 | team retreat gluten-free food | unranked | 1 | 1 |
| Q16 | 1,000 | 1 | retreat | unranked | 192 | 192 |
| Q16 | 1,000 | 1 | team | unranked | 370 | 370 |
| Q16 | 1,000 | 2 | team retreat gluten-free food | unranked | 1 | 1 |
| Q16 | 1,000 | 2 | retreat | unranked | 199 | 199 |
| Q16 | 1,000 | 3 | team retreat gluten-free food | unranked | 1 | 1 |
| Q16 | 1,000 | 3 | team retreat | unranked | 233 | 233 |
| Q18 | 100 | 2 | Flight to Bangalore booking reference PNR | 1 | 1 | 1 |
| Q19 | 100 | 1 | mother mother's day reminder mom birthday | 1 | 1 | 1 |
| Q19 | 100 | 3 | mother's day reminder mom birthday | 1 | 1 | 1 |
| Q19 | 100 | 3 | mother's day mothers day | 3 | 1 | 2 |
| Q19 | 100 | 3 | reminder | 1 | 1 | 1 |
| Q19 | 1,000 | 1 | mother's day reminder mothers day | 1 | 1 | 1 |
| Q19 | 1,000 | 1 | Mother | unranked | 1 | 1 |
| Q19 | 1,000 | 1 | reminder | 1 | 1 | 1 |
| Q19 | 1,000 | 2 | mother's day reminder evening mom | 1 | 1 | 1 |
| Q19 | 1,000 | 2 | Mother's Day | 3 | 1 | 1 |
| Q19 | 1,000 | 2 | reminder mom mother | 1 | 1 | 1 |
| Q19 | 1,000 | 2 | day | unranked | 2 | 2 |
