# pageground-env

Containerized `OpenEnv` FastAPI server (`reset` / `step` / `state` / `healthz`), tiered write-through retrieval simulator (`T0 local → T1 write-through cache → T2 free noisy → T3 paid clean`), and dataclass-free `verl 0.10` / `TRL` GDPO reward bridge for [PageGround](https://github.com/adamtrnguyen/pageground).
