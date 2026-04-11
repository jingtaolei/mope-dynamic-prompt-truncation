# Dynamic Prompt Truncation for a MoPE-Based Multimodal Classifier

This repository contains the research code and experiment results for a project extending a MoPE-based multimodal classifier with a gating-based dynamic prompt truncation mechanism.

## Project overview

This project studies whether prompt length can be made adaptive in addition to prompt composition in a parameter-efficient multimodal model.

The current implementation is built on top of a MoPE-style framework and focuses on a derived chest X-ray classification setting. The main modification is a dynamic gating mechanism that predicts a prompt retention ratio and truncates the effective visual prompt length during training.

## Repository structure

- The original code structure from the working project is kept unchanged.
- `results/tensorboard_exports/` stores exported TensorBoard scalar results grouped by experiment run.
- `results/figures/` stores generated visualisations based on the exported scalars.
- `results/README.md` explains the available experiment runs and result files.

## Main experiment runs

- `iuxray_real_baseline_version_0`  
  Real fixed-prompt baseline.

- `iuxray_gating_test_version_1`  
  Dynamic-gating model with prompt truncation.

- `iuxray_test_version_1`  
  Sanity-check run. This run is not used as the main paper result.

## Current status

This repository currently includes:
- the project code
- exported TensorBoard scalar results
- generated result figures
- project documentation

This repository does not currently include:
- released datasets
- a fully benchmark-ready evaluation package
- all supplementary materials for publication

## Notes

This project is currently organised for research documentation, experiment tracking, and paper preparation.

Some parts of the codebase are based on an existing MoPE framework and have been modified for the current task setting and method exploration.