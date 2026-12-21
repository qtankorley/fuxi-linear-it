# Completed training-log comparison

Included runs have at least **100 distinct epoch evaluations** and a model-description completion heuristic. Metrics below are from the last logged epoch evaluation, not necessarily the selected checkpoint or held-out test set.

| Dataset | Length | Model | Seed | Split | Epochs | Last epoch | NDCG@10 | NDCG@50 | HR@10 | HR@50 | MRR | Log |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| amzn-beauty | 50 | FuXi-Linear | unknown | Unknown | 150 | 149 | 0.0346 | 0.0489 | 0.0605 | 0.1255 | 0.0310 | `/home/quaye/fuxi-linear-it/logs/amzn_bty_50_327123.log` |
| amzn-beauty | 50 | FuXi-Linear | unknown | Unknown | 100 | 99 | 0.0337 | 0.0504 | 0.0609 | 0.1377 | 0.0305 | `/home/quaye/fuxi-linear-it/logs/amzn_bty_50_329955.log` |
| amzn-beauty | 50 | FuXi-Linear | unknown | leave_two_out | 150 | 149 | 0.0357 | 0.0523 | 0.0649 | 0.1412 | 0.0317 | `/home/quaye/fuxi-linear-it/logs/amzn_bty_50_336202.log` |
| kuairand-27k | 1024 | FuXi-Linear | unknown | paper_split (user-confirmed) | 101 | 100 | 0.0572 | 0.0866 | 0.1058 | 0.2414 | 0.0510 | `/home/quaye/fuxi-linear-it/logs/fuxi_train_243417.log` |
| kuairand-27k | 1024 | FuXi-Linear | unknown | paper_split (user-confirmed) | 101 | 100 | 0.0569 | 0.0865 | 0.1049 | 0.2410 | 0.0509 | `/home/quaye/fuxi-linear-it/logs/fuxi_train_258293.log` |
| kuairand-27k | 1024 | FuXi-Linear | unknown | paper_split (user-confirmed) | 101 | 100 | 0.0591 | 0.0895 | 0.1102 | 0.2497 | 0.0524 | `/home/quaye/fuxi-linear-it/logs/fuxi_train_266485.log` |
| kuairand-27k | 512 | FuXi-Linear | unknown | paper_split (user-confirmed) | 101 | 100 | 0.0582 | 0.0879 | 0.1072 | 0.2434 | 0.0520 | `/home/quaye/fuxi-linear-it/logs/fuxi_train_274102.log` |
| amzn-beauty | 50 | Other | unknown | Unknown | 150 | 149 | 0.0338 | 0.0505 | 0.0602 | 0.1372 | 0.0308 | `/home/quaye/fuxi-linear-it/logs/hstu_amzn_bty_337436.log` |
| kuairec | 100 | FuXi-Linear | unknown | Unknown | 101 | 100 | 0.1262 | 0.1685 | 0.2057 | 0.3998 | 0.1143 | `/home/quaye/fuxi-linear-it/logs/krec_100_325435.log` |
| kuairec | 1024 | FuXi-Linear | unknown | Unknown | 101 | 100 | 0.1349 | 0.1843 | 0.2219 | 0.4508 | 0.1220 | `/home/quaye/fuxi-linear-it/logs/krec_1024_313693.log` |
| kuairec | 256 | FuXi-Linear | unknown | Unknown | 101 | 100 | 0.1327 | 0.1790 | 0.2219 | 0.4355 | 0.1186 | `/home/quaye/fuxi-linear-it/logs/krec_256_325424.log` |
| kuairec | 512 | FuXi-Linear | unknown | Unknown | 101 | 100 | 0.1363 | 0.1844 | 0.2223 | 0.4437 | 0.1238 | `/home/quaye/fuxi-linear-it/logs/krec_512_325433.log` |
| ml-20m | 200 | FuXi-Linear | unknown | Unknown | 150 | 149 | 0.2116 | 0.2685 | 0.3561 | 0.6125 | 0.1821 | `/home/quaye/fuxi-linear-it/logs/mvl_200_326370.log` |
| amzn-beauty | 50 | SASRec | unknown | Unknown | 150 | 149 | 0.0346 | 0.0510 | 0.0617 | 0.1370 | 0.0313 | `/home/quaye/fuxi-linear-it/logs/sas_amzn_bty_330808.log` |
| amzn-beauty | 50 | SASRec | unknown | Unknown | 150 | 149 | 0.0361 | 0.0521 | 0.0654 | 0.1385 | 0.0320 | `/home/quaye/fuxi-linear-it/logs/sas_amzn_bty_334467.log` |
| kuairec | 1024 | SASRec | unknown | Unknown | 101 | 100 | 0.1112 | 0.1586 | 0.1844 | 0.4029 | 0.1025 | `/home/quaye/fuxi-linear-it/logs/sasrec_krec_1024_346533.log` |
| kuairec | 1024 | SASRec | unknown | Unknown | 151 | 150 | 0.1101 | 0.1588 | 0.1895 | 0.4154 | 0.0996 | `/home/quaye/fuxi-linear-it/logs/sasrec_krec_1024_350673.log` |
| ml-20m | 200 | SASRec | 100 | Unknown | 201 | 200 | 0.1775 | 0.2347 | 0.3119 | 0.5706 | 0.1514 | `/home/quaye/fuxi-linear-it/mvl_sasrec_200_seed100_362809.log` |
| ml-20m | 200 | SASRec | 7 | Unknown | 201 | 200 | 0.1774 | 0.2344 | 0.3126 | 0.5707 | 0.1511 | `/home/quaye/fuxi-linear-it/mvl_sasrec_200_seed7_357549.log` |
| amzn-beauty | 50 | SASRec | 100 | leave_two_out | 150 | 149 | 0.0366 | 0.0527 | 0.0662 | 0.1399 | 0.0324 | `/home/quaye/fuxi-linear-it/sas_amzn_bty_375667.log` |
| amzn-beauty | 50 | SASRec | 7 | leave_two_out | 150 | 149 | 0.0358 | 0.0518 | 0.0659 | 0.1389 | 0.0315 | `/home/quaye/fuxi-linear-it/sas_amzn_bty_seed7_375668.log` |
| kuairand-27k | 1024 | SASRec | 100 | Unknown | 151 | 150 | 0.0439 | 0.0704 | 0.0825 | 0.2043 | 0.0403 | `/home/quaye/fuxi-linear-it/sas_kuairand_1024_seed100_362807.log` |
| kuairand-27k | 1024 | SASRec | 42 | Unknown | 151 | 150 | 0.0442 | 0.0703 | 0.0831 | 0.2033 | 0.0403 | `/home/quaye/fuxi-linear-it/sasrec_kr_1024_350679_seed42.log` |
| kuairec | 1024 | SASRec | 42 | Unknown | 151 | 150 | 0.1105 | 0.1586 | 0.1909 | 0.4142 | 0.0996 | `/home/quaye/fuxi-linear-it/sasrec_krec_1024_350675_seed42.log` |
| kuairec | 1024 | SASRec | 100 | Unknown | 151 | 150 | 0.1105 | 0.1598 | 0.1869 | 0.4140 | 0.1012 | `/home/quaye/fuxi-linear-it/sasrec_krec_1024_s100_362248.log` |
| kuairec | 1024 | SASRec | 7 | Unknown | 151 | 150 | 0.1106 | 0.1601 | 0.1860 | 0.4130 | 0.1018 | `/home/quaye/fuxi-linear-it/sasrec_krec_1024_s7_357536.log` |
| kuairand-27k | 1024 | SASRec | 7 | Unknown | 151 | 150 | 0.0426 | 0.0685 | 0.0803 | 0.2000 | 0.0390 | `/home/quaye/fuxi-linear-it/sasrec_kuairand_1024_seed7_357533.log` |

Scanned **46** logs; excluded **19** unparseable, incomplete-heuristic, or below-threshold logs.

## SASRec vs FuXi-Linear at the highest common epoch

For each dataset/sequence-length/split group, the comparison epoch is the **highest epoch index present in every included SASRec and FuXi-Linear run**. This is the highest common epoch, not an average or a model-specific endpoint. The `--epochs` option controls run inclusion; it does not force the comparison to a fixed epoch. These are epoch-evaluation diagnostics, not held-out test results.

| Dataset | Length | Split | Common epoch | SASRec runs | FuXi runs | Metric | SASRec mean | FuXi mean | Difference |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|
| amzn-beauty | 50 | Unknown | 99 | 2 | 2 | NDCG@10 | 0.0356 | 0.0336 | -5.48% |
| amzn-beauty | 50 | Unknown | 99 | 2 | 2 | NDCG@50 | 0.0522 | 0.0493 | -5.56% |
| amzn-beauty | 50 | Unknown | 99 | 2 | 2 | HR@10 | 0.0637 | 0.0600 | -5.81% |
| amzn-beauty | 50 | Unknown | 99 | 2 | 2 | HR@50 | 0.1396 | 0.1316 | -5.73% |
| amzn-beauty | 50 | Unknown | 99 | 2 | 2 | MRR | 0.0320 | 0.0303 | -5.31% |
| amzn-beauty | 50 | leave_two_out | 149 | 2 | 1 | NDCG@10 | 0.0362 | 0.0357 | -1.38% |
| amzn-beauty | 50 | leave_two_out | 149 | 2 | 1 | NDCG@50 | 0.0522 | 0.0523 | +0.10% |
| amzn-beauty | 50 | leave_two_out | 149 | 2 | 1 | HR@10 | 0.0660 | 0.0649 | -1.74% |
| amzn-beauty | 50 | leave_two_out | 149 | 2 | 1 | HR@50 | 0.1394 | 0.1412 | +1.29% |
| amzn-beauty | 50 | leave_two_out | 149 | 2 | 1 | MRR | 0.0319 | 0.0317 | -0.78% |
| kuairand-27k | 512 | paper_split (user-confirmed) | — | 0 | 1 | Missing architecture | — | — | — |
| kuairand-27k | 1024 | Unknown | — | 3 | 0 | Missing architecture | — | — | — |
| kuairand-27k | 1024 | paper_split (user-confirmed) | — | 0 | 3 | Missing architecture | — | — | — |
| kuairec | 100 | Unknown | — | 0 | 1 | Missing architecture | — | — | — |
| kuairec | 256 | Unknown | — | 0 | 1 | Missing architecture | — | — | — |
| kuairec | 512 | Unknown | — | 0 | 1 | Missing architecture | — | — | — |
| kuairec | 1024 | Unknown | 100 | 5 | 1 | NDCG@10 | 0.1106 | 0.1349 | +21.95% |
| kuairec | 1024 | Unknown | 100 | 5 | 1 | NDCG@50 | 0.1579 | 0.1843 | +16.72% |
| kuairec | 1024 | Unknown | 100 | 5 | 1 | HR@10 | 0.1847 | 0.2219 | +20.13% |
| kuairec | 1024 | Unknown | 100 | 5 | 1 | HR@50 | 0.4029 | 0.4508 | +11.89% |
| kuairec | 1024 | Unknown | 100 | 5 | 1 | MRR | 0.1016 | 0.1220 | +20.08% |
| ml-20m | 200 | Unknown | 149 | 2 | 1 | NDCG@10 | 0.1755 | 0.2116 | +20.57% |
| ml-20m | 200 | Unknown | 149 | 2 | 1 | NDCG@50 | 0.2327 | 0.2685 | +15.38% |
| ml-20m | 200 | Unknown | 149 | 2 | 1 | HR@10 | 0.3085 | 0.3561 | +15.43% |
| ml-20m | 200 | Unknown | 149 | 2 | 1 | HR@50 | 0.5672 | 0.6125 | +7.99% |
| ml-20m | 200 | Unknown | 149 | 2 | 1 | MRR | 0.1499 | 0.1821 | +21.48% |

## NDCG@10 checkpoint selection and held-out test results

BestNDCG10Epoch is calculated from the maximum logged epoch-evaluation NDCG@10. This is the proposed checkpoint-selection criterion, assuming epoch evaluations are validation evaluations. LoggedSelectedEpoch and TestCheckpointEpoch reflect what the training log actually reports. The parser does not claim that a newly calculated checkpoint was tested.

| Dataset | Model | Seed | Split | Best NDCG@10 epoch | Best NDCG@10 | Logged selected epoch | Selection metric/value | Test checkpoint | Test NDCG@10 | Test HR@10 | Status |
|---|---|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| amzn-beauty | FuXi-Linear | unknown | Unknown | 62 | 0.0361 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| amzn-beauty | FuXi-Linear | unknown | Unknown | 88 | 0.0349 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| amzn-beauty | FuXi-Linear | unknown | leave_two_out | 102 | 0.0365 | 120 | HR@10=0.0660 | 120 | 0.0278 | 0.0502 | logged selected checkpoint epoch 120 differs from best NDCG@10 epoch 102; test checkpoint epoch 120 differs from best NDCG@10 epoch 102 |
| kuairand-27k | FuXi-Linear | unknown | paper_split (user-confirmed) | 88 | 0.0582 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| kuairand-27k | FuXi-Linear | unknown | paper_split (user-confirmed) | 88 | 0.0580 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| kuairand-27k | FuXi-Linear | unknown | paper_split (user-confirmed) | 88 | 0.0597 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| kuairand-27k | FuXi-Linear | unknown | paper_split (user-confirmed) | 90 | 0.0587 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| amzn-beauty | Other | unknown | Unknown | 112 | 0.0342 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| kuairec | FuXi-Linear | unknown | Unknown | 93 | 0.1283 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| kuairec | FuXi-Linear | unknown | Unknown | 87 | 0.1371 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| kuairec | FuXi-Linear | unknown | Unknown | 91 | 0.1353 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| kuairec | FuXi-Linear | unknown | Unknown | 100 | 0.1363 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| ml-20m | FuXi-Linear | unknown | Unknown | 145 | 0.2124 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit FuXi checkpoint-selection message found; no explicit held-out test metrics found |
| amzn-beauty | SASRec | unknown | Unknown | 106 | 0.0355 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| amzn-beauty | SASRec | unknown | Unknown | 96 | 0.0369 | 105 | HR@10=0.0668 | 105 | 0.0296 | 0.0535 | cache filename not found; split protocol may be unknown; logged selected checkpoint epoch 105 differs from best NDCG@10 epoch 96; test checkpoint epoch 105 differs from best NDCG@10 epoch 96 |
| kuairec | SASRec | unknown | Unknown | 98 | 0.1124 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| kuairec | SASRec | unknown | Unknown | 98 | 0.1124 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| ml-20m | SASRec | 100 | Unknown | 189 | 0.1784 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| ml-20m | SASRec | 7 | Unknown | 199 | 0.1785 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| amzn-beauty | SASRec | 100 | leave_two_out | 88 | 0.0372 | 128 | HR@10=0.0679 | 128 | 0.0289 | 0.0525 | logged selected checkpoint epoch 128 differs from best NDCG@10 epoch 88; test checkpoint epoch 128 differs from best NDCG@10 epoch 88 |
| amzn-beauty | SASRec | 7 | leave_two_out | 95 | 0.0370 | 95 | HR@10=0.0677 | 95 | 0.0289 | 0.0525 | OK |
| kuairand-27k | SASRec | 100 | Unknown | 125 | 0.0457 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| kuairand-27k | SASRec | 42 | Unknown | 125 | 0.0462 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| kuairec | SASRec | 42 | Unknown | 146 | 0.1128 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| kuairec | SASRec | 100 | Unknown | 133 | 0.1125 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| kuairec | SASRec | 7 | Unknown | 144 | 0.1149 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |
| kuairand-27k | SASRec | 7 | Unknown | 140 | 0.0452 | — | Unknown | — | — | — | cache filename not found; split protocol may be unknown; no explicit held-out test metrics found |

## Multi-seed summary

Mean ± sample standard deviation across explicitly logged held-out test metrics. Runs without test metrics are excluded.

| Model group | Dataset | Split | Test runs | Metric | Mean ± sample SD |
|---|---|---|---:|---|---:|
| amzn-beauty-l50/SASRec-d128-b2-h4-posi_d0.3-l2-ffn512-relu-d0.3_DotProduct_local-l2-eps1e-06_ssl-t0.1-n64-b8-lr0.001-wu200-wd0.01-2026-11-12 | amzn-beauty | leave_two_out | 2 | NDCG@10 | 0.0289 ± 0.0000 |
| amzn-beauty-l50/SASRec-d128-b2-h4-posi_d0.3-l2-ffn512-relu-d0.3_DotProduct_local-l2-eps1e-06_ssl-t0.1-n64-b8-lr0.001-wu200-wd0.01-2026-11-12 | amzn-beauty | leave_two_out | 2 | NDCG@50 | 0.0440 ± 0.0000 |
| amzn-beauty-l50/SASRec-d128-b2-h4-posi_d0.3-l2-ffn512-relu-d0.3_DotProduct_local-l2-eps1e-06_ssl-t0.1-n64-b8-lr0.001-wu200-wd0.01-2026-11-12 | amzn-beauty | leave_two_out | 2 | HR@10 | 0.0525 ± 0.0000 |
| amzn-beauty-l50/SASRec-d128-b2-h4-posi_d0.3-l2-ffn512-relu-d0.3_DotProduct_local-l2-eps1e-06_ssl-t0.1-n64-b8-lr0.001-wu200-wd0.01-2026-11-12 | amzn-beauty | leave_two_out | 2 | HR@50 | 0.1217 ± 0.0000 |
| amzn-beauty-l50/SASRec-d128-b2-h4-posi_d0.3-l2-ffn512-relu-d0.3_DotProduct_local-l2-eps1e-06_ssl-t0.1-n64-b8-lr0.001-wu200-wd0.01-2026-11-12 | amzn-beauty | leave_two_out | 2 | MRR | 0.0263 ± 0.0000 |

## Gin settings for a controlled rerun

For a controlled SASRec/FuXi-Linear pair, match dataset, sequence length, epoch budget, batch/accumulation settings, seed, optimizer, loss, sampling, and split mode. Keep architecture-specific encoder bindings separate. The current KuaiRand log excerpt uses a Gin filename containing `l1024`, while its output/model description identifies `l512`; inspect the effective Gin binding before treating it as a 1024-length run.

| Parameter | Suggested paired setting | Note |
|---|---|---|
| `train_fn.max_sequence_length` | same for both | Verify effective value, not filename |
| `train_fn.num_epochs` | same for both | Same epoch budget |
| `train_fn.local_batch_size / accumulation_steps` | same effective batch | Match effective batch size |
| `train_fn.random_seed` | same seed per pair | Repeat seeds where feasible |
| `train_fn.item_embedding_dim` | 128 | Shared |
| `train_fn.learning_rate / weight_decay` | same | Shared optimizer settings |
| `train_fn.split_mode` | same | Never compare different split protocols as controlled |
| `SASRec encoder` | architecture-specific | Do not force FuXi bindings |
| `FuXi-Linear encoder` | architecture-specific | Do not force SASRec bindings |

