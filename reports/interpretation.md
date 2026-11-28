### Period-3 (codon) signal in saliency

| Model | Group | Sequences | Period-3 score | Shuffled null mean (95th pct) | p-value |
|---|---|---|---|---|---|
| `lstm` | coding (true positives) | 867 | 1.70 | 0.99 (1.05) | 0.0050 |
| `lstm` | non-coding (true negatives) | 921 | 1.01 | 1.00 (1.06) | 0.4478 |
| `cnn` | coding (true positives) | 802 | 1.69 | 1.01 (1.06) | 0.0050 |
| `cnn` | non-coding (true negatives) | 978 | 0.91 | 1.00 (1.05) | 0.9950 |

Period-3 score = power at frequency 1/3 divided by the median power at the other frequencies (1 means no peak). The null shuffles positions within each saliency map 200 times. Sequences: a seeded random sample of 2,000 test sequences.

- `lstm`: **A period-3 signal was found** in saliency on correctly classified coding sequences (score 1.70 vs. 1.01 on non-coding, p = 0.0050, threshold 0.01). For reference, the GC indicator of the input DNA itself scores 4.23 on coding and 1.11 on non-coding sequences.
- `cnn`: **A period-3 signal was found** in saliency on correctly classified coding sequences (score 1.69 vs. 0.91 on non-coding, p = 0.0050, threshold 0.01). For reference, the GC indicator of the input DNA itself scores 4.40 on coding and 1.13 on non-coding sequences.

### Top features: `kmer_lr` (coefficient (positive = coding))

| Rank | Feature | Importance |
|---|---|---|
| 1 | `GAAGA` | 1.27 |
| 2 | `TGAAGA` (involves a stop codon) | 1.109 |
| 3 | `AAA` | -1.043 |
| 4 | `AAAAAA` | -1.029 |
| 5 | `CGA` | 1.014 |
| 6 | `AAAA` | -1 |
| 7 | `AAAAA` | -0.9981 |
| 8 | `GAATGT` | 0.948 |
| 9 | `TTT` | -0.93 |
| 10 | `TAG` (involves a stop codon) | -0.9202 |
| 11 | `TAA` (involves a stop codon) | -0.9129 |
| 12 | `GGTGGG` | -0.8742 |
| 13 | `GAAGAT` | 0.8302 |
| 14 | `TCG` | 0.8236 |
| 15 | `AGGG` | -0.8098 |

### Top features: `gbt` (total gain)

| Rank | Feature | Importance |
|---|---|---|
| 1 | `longest_stop_free_aa` (involves a stop codon) | 1.52e+05 |
| 2 | `gc_fraction` | 4.703e+04 |
| 3 | `CGG` | 2.494e+04 |
| 4 | `CCG` | 2.426e+04 |
| 5 | `TTT` | 2.193e+04 |
| 6 | `stop_density_frame0` (involves a stop codon) | 2.096e+04 |
| 7 | `stop_density_frame2` (involves a stop codon) | 2.018e+04 |
| 8 | `TAA` (involves a stop codon) | 1.553e+04 |
| 9 | `CGA` | 1.442e+04 |
| 10 | `stop_density_frame1` (involves a stop codon) | 1.341e+04 |
| 11 | `TAG` (involves a stop codon) | 8458 |
| 12 | `CGC` | 6898 |
| 13 | `codon_TGA_frame0` (involves a stop codon) | 6287 |
| 14 | `codon_TGA_frame1` (involves a stop codon) | 6217 |
| 15 | `codon_TAA_frame0` (involves a stop codon) | 6215 |
