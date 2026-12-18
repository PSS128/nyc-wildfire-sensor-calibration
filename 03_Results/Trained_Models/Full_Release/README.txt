Full-release Barkjohn RF and NN

Both models were fitted on all 126,148 hourly pairs of the Barkjohn release
(27 location labels; 02_Prepared_Datasets/Barkjohn_Full_Release) by
04_Code/3_RF_NN_Models/Training/train_full_release_calibrations.py.

- RF: pilot linear regression (CF1, RH) whose estimate is an input to a
  500-tree random forest (absolute-error criterion, minimum split 10) with
  inputs pilot estimate, RH and CF1; 6,000 bootstrap draws per tree
  (--bootstrap 6000). Fitted with scikit-learn 1.0.2 (Python 3.10).
- NN: standardized CF1 and RH, 64/32/16 ReLU layers, linear output, Adam, MSE,
  100 epochs, batch size 32, seed 42 (PyTorch 2.9.1, CPU). Stored as plain
  weights in NN_full_release_portable.json.

fold_5_predictions.csv: held-out predictions for date block 5 (models trained on
101,346 hours after a one-day embargo, scored on 24,254 hours). Blocks 1-4 are in
03_Results/RF_NN_Notebook_Outputs/date_blocks_full_release.
