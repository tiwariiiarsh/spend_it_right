# Influencer Intel on tuning data (4 Sep to 1 Oct, 3970 posts)

| Method | Error | 80% range coverage | Range width |
| --- | --- | --- | --- |
| Usual result | 1.0614 | 80.1% | 3.327 |
| Same-format median | 0.9871 | | |
| A: post model | 0.9570 | 80.1% | 3.063 |
| A: post model, 3 posts only | 1.0400 | 79.5% | 3.336 |

- A: post model gain over usual result: 0.1045 (95% interval 0.0602 to 0.1526)
- A: post model gain over same-format median: 0.0301 (95% interval 0.0083 to 0.0538)
- B retrained on plan dates: error 1.0455 vs usual 1.0690 on 16392 calibration rows before tuning

Most useful features in model A: same_format, duration_log, anchor_log, long_run, like_rate, long_vs_all, short_vs_all, comment_rate
