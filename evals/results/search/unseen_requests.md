# Search methods on unseen_requests.yaml

Made by `python -m evals.compare_search`. Model for embeddings: BAAI/bge-small-en-v1.5. Hybrid: reciprocal rank fusion, k = 60.

Owner listed among the 10 shown (5 best matches, then the 5 used last). Pass mark: 90% at 1,000 agents, in every seed.

| Method | Agents | Seed 1 | Seed 2 | Seed 3 | All seeds | Missed | Passes |
|---|---|---|---|---|---|---|---|
| bm25 | 100 | 16/20 | 15/20 | 16/20 | 47/60 (78%) | U11 ×3, U15 ×3, U16 ×3, U19 ×3, U20 | n/a |
| bm25 | 1,000 | 15/20 | 15/20 | 15/20 | 45/60 (75%) | U11 ×3, U15 ×3, U16 ×3, U19 ×3, U20 ×3 | no |
| embedding | 100 | 19/20 | 19/20 | 19/20 | 57/60 (95%) | U19 ×3 | n/a |
| embedding | 1,000 | 19/20 | 18/20 | 18/20 | 55/60 (92%) | U16 ×2, U19 ×3 | yes |
| hybrid | 100 | 20/20 | 19/20 | 18/20 | 57/60 (95%) | U11, U19 ×2 | n/a |
| hybrid | 1,000 | 18/20 | 18/20 | 18/20 | 54/60 (90%) | U11 ×3, U20 ×3 | yes |

Owner's rank for the request itself, seeds 1, 2, 3:

| Request | Owner | Agents | bm25 | embedding | hybrid |
|---|---|---|---|---|---|
| U01 | Rohan vendor quote | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U01 | Rohan vendor quote | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U02 | Alex Chen catering | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U02 | Alex Chen catering | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U03 | Jordan weekend hike | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U03 | Jordan weekend hike | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U04 | Rohan cloud migration | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U04 | Rohan cloud migration | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U05 | Meera invoice 4821 | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U05 | Meera invoice 4821 | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U06 | Alex Rivera offsite venues | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U06 | Alex Rivera offsite venues | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U07 | Nital project budget reply | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U07 | Nital project budget reply | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U08 | Lunch with Alex Chen | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U08 | Lunch with Alex Chen | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U09 | Sam contract renewal | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U09 | Sam contract renewal | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U10 | Flight to Bangalore | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U10 | Flight to Bangalore | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U11 | Priya overdue invoice | 100 | 17, 8, 17 | 2, 1, 1 | 5, 2, 8 |
| U11 | Priya overdue invoice | 1,000 | 126, 118, 121 | 4, 4, 4 | 16, 15, 17 |
| U12 | Q3 planning sync | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U12 | Q3 planning sync | 1,000 | 2, 2, 2 | 1, 1, 1 | 1, 1, 1 |
| U13 | Mom birthday reminder | 100 | 4, 4, 4 | 1, 1, 1 | 1, 1, 1 |
| U13 | Mom birthday reminder | 1,000 | 5, 5, 5 | 1, 1, 1 | 1, 1, 1 |
| U14 | Tokyo Restaurant Search | 100 | 2, 2, 2 | 1, 1, 1 | 1, 1, 1 |
| U14 | Tokyo Restaurant Search | 1,000 | 3, 3, 3 | 1, 1, 1 | 1, 1, 1 |
| U15 | Q3 Budget Analysis | 100 | 11, 11, 11 | 2, 2, 2 | 3, 3, 3 |
| U15 | Q3 Budget Analysis | 1,000 | 10, 10, 10 | 2, 2, 2 | 1, 1, 1 |
| U16 | Flight to Bangalore | 100 | 9, 8, 8 | 2, 2, 2 | 2, 2, 2 |
| U16 | Flight to Bangalore | 1,000 | 8, 8, 7 | 5, 6, 6 | 2, 2, 2 |
| U17 | Nital weekend plans | 100 | 1, 1, 1 | 2, 2, 2 | 1, 1, 1 |
| U17 | Nital weekend plans | 1,000 | 4, 4, 4 | 2, 2, 2 | 1, 1, 1 |
| U18 | Sam contract renewal | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U18 | Sam contract renewal | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U19 | Alex Rivera offsite venues | 100 | 9, 9, 9 | 13, 9, 15 | 5, 6, 6 |
| U19 | Alex Rivera offsite venues | 1,000 | 9, 9, 9 | 77, 80, 81 | 5, 5, 5 |
| U20 | Lunch with Alex Chen | 100 | 5, 10, 5 | 1, 1, 1 | 2, 4, 2 |
| U20 | Lunch with Alex Chen | 1,000 | 72, 75, 65 | 1, 1, 1 | 22, 23, 21 |

Trap agent's rank for the look-alike request (reported only, never a fail), seeds 1, 2, 3:

| Request | Trap | Agents | bm25 | embedding | hybrid |
|---|---|---|---|---|---|
| U21 | Rohan vendor quote | 100 | 2, 2, 2 | 1, 1, 1 | 1, 1, 1 |
| U21 | Rohan vendor quote | 1,000 | 3, 3, 3 | 1, 1, 1 | 1, 1, 1 |
| U22 | Jordan weekend hike | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U22 | Jordan weekend hike | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
