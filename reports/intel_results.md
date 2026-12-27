# Influencer Intel on tuning data (4 Sep to 1 Oct, 3970 posts)

| Method | Error | 80% range coverage | Range width |
| --- | --- | --- | --- |
| Usual result | 1.0614 | 80.1% | 3.327 |
| Same-format median | 0.9871 | | |
| A: post model | 0.9579 | 79.7% | 3.084 |
| A: post model, 3 posts only | 1.0428 | 80.1% | 3.354 |
| B: plan model | 1.0344 | 79.6% | 3.255 |

- A: post model gain over usual result: 0.1036 (95% interval 0.0577 to 0.1532)
- A: post model gain over same-format median: 0.0292 (95% interval 0.0072 to 0.0529)
- B: plan model gain over usual result: 0.0271 (95% interval 0.0149 to 0.0401)
- B: plan model gain over same-format median: -0.0473 (95% interval -0.0898 to -0.0104)

Most useful features in model A: same_format, duration_log, anchor_log, long_run, like_rate, short_vs_all, long_vs_all, days_per_post
