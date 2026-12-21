# End-to-end training runtime from `.err` files

Elapsed time is taken from the completed tqdm epoch bar; it includes the training loop and epoch evaluation. Distributed runs use the slowest rank's elapsed time.

| Dataset | Length | Model | Seed | Epochs | Total elapsed (s) | Seconds/epoch | `.err` file |
|---|---:|---|---:|---:|---:|---:|---|
| amzn-beauty | 50 | FuXi-Linear | unknown | 150 | 112314 | 739.19 | `/home/quaye/fuxi-linear-it/logs/amzn_bty_50_327123.err` |
| amzn-beauty | 50 | FuXi-Linear | unknown | 100 | 49883 | 489.23 | `/home/quaye/fuxi-linear-it/logs/amzn_bty_50_329955.err` |
| amzn-beauty | 50 | FuXi-Linear | unknown | 150 | 73740 | 516.78 | `/home/quaye/fuxi-linear-it/logs/amzn_bty_50_336202.err` |
| kuairand-27k | 1024 | FuXi-Linear | unknown | 101 | 79670 | 769.94 | `/home/quaye/fuxi-linear-it/logs/fuxi_train_243417.err` |
| kuairand-27k | 1024 | FuXi-Linear | unknown | 101 | 79017 | 774.91 | `/home/quaye/fuxi-linear-it/logs/fuxi_train_258293.err` |
| kuairand-27k | 1024 | FuXi-Linear | unknown | 101 | 88280 | 876.06 | `/home/quaye/fuxi-linear-it/logs/fuxi_train_266485.err` |
| kuairand-27k | 512 | FuXi-Linear | unknown | 101 | 75468 | 753.37 | `/home/quaye/fuxi-linear-it/logs/fuxi_train_274102.err` |
| amzn-beauty | 50 | Other | unknown | 150 | 45809 | 306.19 | `/home/quaye/fuxi-linear-it/logs/hstu_amzn_bty_337436.err` |
| kuairec | 100 | FuXi-Linear | unknown | 101 | 18170 | 179.19 | `/home/quaye/fuxi-linear-it/logs/krec_100_325435.err` |
| kuairec | 1024 | FuXi-Linear | unknown | 101 | 23151 | 229.01 | `/home/quaye/fuxi-linear-it/logs/krec_1024_313693.err` |
| kuairec | 256 | FuXi-Linear | unknown | 101 | 19420 | 189.22 | `/home/quaye/fuxi-linear-it/logs/krec_256_325424.err` |
| kuairec | 512 | FuXi-Linear | unknown | 101 | 20691 | 195.01 | `/home/quaye/fuxi-linear-it/logs/krec_512_325433.err` |
| ml-20m | 200 | FuXi-Linear | unknown | 150 | 240988 | 1586.17 | `/home/quaye/fuxi-linear-it/logs/mvl_200_326370.err` |
| amzn-beauty | 50 | SASRec | unknown | 150 | 44781 | 305.44 | `/home/quaye/fuxi-linear-it/logs/sas_amzn_bty_330808.err` |
| amzn-beauty | 50 | SASRec | unknown | 150 | 43274 | 297.86 | `/home/quaye/fuxi-linear-it/logs/sas_amzn_bty_334467.err` |
| kuairec | 1024 | SASRec | unknown | 101 | 8029 | 79.27 | `/home/quaye/fuxi-linear-it/logs/sasrec_krec_1024_346533.err` |
| kuairec | 1024 | SASRec | unknown | 151 | 11922 | 78.94 | `/home/quaye/fuxi-linear-it/logs/sasrec_krec_1024_350673.err` |
| ml-20m | 200 | SASRec | 100 | 201 | 160112 | 777.50 | `/home/quaye/fuxi-linear-it/mvl_sasrec_200_seed100_362809.err` |
| ml-20m | 200 | SASRec | 7 | 201 | 175747 | 784.78 | `/home/quaye/fuxi-linear-it/mvl_sasrec_200_seed7_357549.err` |
| amzn-beauty | 50 | SASRec | 100 | 150 | 45657 | 305.21 | `/home/quaye/fuxi-linear-it/sas_amzn_bty_375667.err` |
| amzn-beauty | 50 | SASRec | 7 | 150 | 44353 | 290.83 | `/home/quaye/fuxi-linear-it/sas_amzn_bty_seed7_375668.err` |
| kuairand-27k | 1024 | SASRec | 100 | 151 | 48347 | 318.77 | `/home/quaye/fuxi-linear-it/sas_kuairand_1024_seed100_362807.err` |
| kuairand-27k | 1024 | SASRec | 42 | 151 | 49280 | 332.43 | `/home/quaye/fuxi-linear-it/sasrec_kr_1024_350679_seed42.err` |
| kuairec | 1024 | SASRec | 42 | 151 | 11786 | 78.15 | `/home/quaye/fuxi-linear-it/sasrec_krec_1024_350675_seed42.err` |
| kuairec | 1024 | SASRec | 100 | 151 | 11887 | 78.42 | `/home/quaye/fuxi-linear-it/sasrec_krec_1024_s100_362248.err` |
| kuairec | 1024 | SASRec | 7 | 151 | 11821 | 78.08 | `/home/quaye/fuxi-linear-it/sasrec_krec_1024_s7_357536.err` |
| kuairand-27k | 1024 | SASRec | 7 | 151 | 46890 | 308.18 | `/home/quaye/fuxi-linear-it/sasrec_kuairand_1024_seed7_357533.err` |

Matched 27 run(s); 0 had no matching completed epoch bar.
