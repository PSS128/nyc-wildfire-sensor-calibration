15-site (Barkjohn et al. 2022, Table 2) RF and NN

Final models fitted on all 18,082 hours from the 15 smoke-study sites, plus the
date-block validation (five consecutive date blocks per site, one-day embargo):
*_source_OOF_predictions.csv holds each hour's held-out prediction.
Written by 04_Code/3_RF_NN_Models/Training/train_all_smoke_rf_parallel.py (RF)
and train_all_smoke_nn.py (NN). The RF keeps a pilot linear regression as an
input; every final estimate is from the RF. The NN has no pilot.
