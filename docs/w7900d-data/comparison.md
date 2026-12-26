| engine | 4K decode tok/s | 16K decode tok/s | measurement |
|---|---|---|---|
| tokenspeed upstream path (every TSW7 switch off) | 60.7 | 65.0 | 2 runs, client-side |
| tokenspeed, this branch, no speculative decoding | 137.9 | 136.9 | 2 runs, client-side |
| tokenspeed, this branch (round-2 final set) | 257.1 | 230.4 | 24 runs, client-side |
| tokenspeed, this branch (round-4 set with QSA_AS=64:4) | 266.6 | 236.8 | 24 runs, client-side |
| tokenspeed, this branch (round-4 final set, QSA_AS2=192) | 257.4 | 238.9 | 24 runs, client-side |
| Strata b972053c4 | 204.1 | 206.9 | 3 requests, server-side |
| Crimson | 211.0 | 218.5 | 3 requests, server-side |
| Carnelian v2026.12.8 (best mode: iq4xs-mtp) | 163.4 | 156.4 | 3 requests, server-side |
