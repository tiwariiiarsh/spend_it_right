# Data note

## Source
- Platform: YouTube
- Collection method: TO FILL (API name, how channels were chosen, filters used)
- Licence / terms: TO FILL (terms that apply, mentor's answer on storage and derived metrics)
- Collected on: 2026-12-27
- Posts published: 2025-10-03 to 2026-12-27

## Size
- Creators: 358
- Posts: 61339 raw, 61283 after cleaning (56 removed for zero views or duration)

| Price band | Creators |
| --- | --- |
| 10k–49.9k | 94 |
| 50k–249.9k | 85 |
| 250k–999.9k | 70 |
| 1M+ | 55 |
| Under 10k | 54 |

## Split (result measure: views)
- Train: before 2026-08-07
- Tune: 2026-08-07 to 2026-10-01
- Final test: 2026-10-02 to 2026-11-26
- Recent, not scored: from 2026-11-27
- Random seed: 42
- Unseen creators: 36 (see unseen_creators.csv)

| Split | Posts | Scorable | Creators |
| --- | --- | --- | --- |
| train | 39569 | 34797 | 358 |
| tune | 8257 | 8257 | 352 |
| test | 8997 | 8989 | 356 |
| recent | 4460 | 4460 | 342 |

## Known gaps
- Gaming and technology creators only.
- At most 300 posts per creator; 49 creators are at that limit.
- Views and follower counts were read once, on the collection date.
- Older posts have had longer to collect views than newer ones.
- Titles and descriptions may have been edited after publishing.
- A Short is approximated as a video of 180 seconds or less.
