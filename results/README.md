# Results

This folder stores exported TensorBoard scalar results and derived figures for the project.

## Folder structure

- `tensorboard_exports/`  
  Exported scalar traces in JSON format, grouped by experiment run.

- `figures/`  
  Visualisations generated from the exported TensorBoard scalars.

## Experiment runs

### `iuxray_real_baseline_version_0`
Real fixed-prompt baseline.

Available scalars:
- `val_acc.json`
- `train_loss.json`
- `train_acc.json`
- `imp_loss.json`
- `vision_lr.json`

### `iuxray_gating_test_version_1`
Dynamic-gating model with prompt truncation.

Available scalars:
- `val_acc.json`
- `train_loss.json`
- `train_acc.json`
- `imp_loss.json`
- `gate_ratio.json`
- `vision_lr.json`

### `iuxray_test_version_1`
Sanity-check run.

This run is kept for reference, but it is not used as the main result in the paper.

## Figures

The `figures/` folder stores visual summaries generated from the exported scalar results, such as:
- validation accuracy curves
- gate ratio curves
- importance loss curves

## Notes

The main paper comparison uses:
- `iuxray_real_baseline_version_0`
- `iuxray_gating_test_version_1`

The sanity-check run is not treated as part of the main result.