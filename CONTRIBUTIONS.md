# Contributions

Team: Group 1 (FoliageCheck): Sufiya Arab, Chimamaka (Amaka) Okechukwu, Julian Olano Medina.

Each member keeps their own rows up to date. Entries must match the Git history.

## Git identities

| Member | Commit author names in `git log` |
|---|---|
| Sufiya Arab | `Sufiya`, `sufiya` (also merged PRs #1 to #7). Early data-pipeline and training commits were generated with Claude and appear as `friend` / `Claude` (see the AI disclosure below). |
| Chimamaka Okechukwu | `Amaka-Okechukwu` (also merged PRs #8 to #10) |
| Julian Olano Medina | `Cognizaunce`, `Dell` (same GitHub account, two machines) |

Merging a pull request does not change who wrote the commits in it. Julian's 19 commits (fine-tune, joint training,
`ood_eval.py`, `plot_results.py`, figures and results) were developed in his own repository and merged through PR #6;
they keep his author names in `git log` on `main`. Only the merge commits are authored by the person who merged.
To check: `git log --no-merges --author=Cognizaunce --author=Dell --oneline`.

## Milestone 1: Proposal (Nov 2)

| Member | Owned |
|---|---|
| Sufiya Arab | Co-wrote the proposal; work divided equally between all three members. |
| Chimamaka Okechukwu | Co-wrote the proposal; work divided equally between all three members. |
| Julian Olano Medina | Co-wrote the proposal; work divided equally between all three members. |

## Milestone 2: Technical checkpoint (Nov 22)

| Member | Files / experiments | Report sections |
|---|---|---|
| Sufiya Arab | Data download and tomato dataset build (`download_data.py`, `build_tomato_dataset.py`), FieldPlant label mapping (`tomato_label_map.json`), split manifests (`data/*/split_manifest.json`). Pretrained MobileNetV3/EfficientNet-B0 model and macro-F1 metrics (`model/net.py`, `utils.py`, `train.py`). Trained and evaluated the MobileNetV3 PlantVillage baseline (`experiments/plantvillage_mobilenetv3`). FieldPlant fine-tune support (`train.py --init_from`, `evaluate.py --tag`). Merged team branches (PRs #1 to #6). | Co-wrote the checkpoint report; sections divided equally between all three members. |
| Chimamaka Okechukwu | `plot_learning_curve.py` and `learning_curve.png` for the baseline run. `val_metrics_table.py` (validation accuracy and macro precision/recall/F1 table). `CONTRIBUTIONS.md`. | Co-wrote the checkpoint report; sections divided equally between all three members. |
| Julian Olano Medina | Ran the FieldPlant fine-tune (`experiments/fieldplant_finetune_mobilenetv3`) and the lab-to-field and forgetting evaluations (`metrics_test_best_fieldplant.json`, `metrics_test_best_plantvillage.json`). Joint PlantVillage + FieldPlant training (`build_joint_dataset.py`, `experiments/joint_mobilenetv3`). OOD scoring script (`ood_eval.py`: MSP vs energy, AUROC, FPR@95TPR). Report figures (`plot_results.py`, `plots/fig1` to `fig5`). Committed the trained checkpoints, and fixed `download_data.py` and `requirements.txt`. | Co-wrote the checkpoint report; sections divided equally between all three members. |

## Milestone 3: Final submission (Dec 4)

| Member | Done so far / planned ownership |
|---|---|
| Sufiya Arab | Demo prediction (`predict.py` rewrite: class names, top-3, energy OOD rejection with the validation threshold, multi-photo averaging, `--gradcam`). Grad-CAM (`gradcam.py`) and error analysis (`analyze_errors.py`). Ran `ood_eval.py` and `analyze_errors.py` for all three models on both test sets and committed the results (`experiments/*/ood_metrics_*.json`, `experiments/*/analysis_*`). Moved the checkpoints to the GitHub Release `weights-v1`, removed them and `conflict.txt` from Git, and wrote the project `README.md`. Prepared the data package for the calibration runs. Merged PR #7. Presentation: built and presents half of the slides (with Julian). Report sections: 1 Introduction, 3 Data, 6 Analysis. |
| Chimamaka Okechukwu | Ran the app backend (`cropdisease_detector`) locally with the Hugging Face model v0.1 and tested login and `/scans` with five tomato leaf photos, then wrote up the results and their limits. Ran `calibration.py` (ECE, temperature scaling, reliability diagrams) for the PlantVillage baseline, FieldPlant fine-tune and joint models on the PlantVillage and FieldPlant test sets, and committed the results (`experiments/*/calibration_*.json`, `reliability_*.png`; merged). Tested the demo UI (`app.py`, `demo_ui`) with FieldPlant test leaves and non-tomato leaves, recorded the results, and committed it. Drafted the report's calibration paragraph, tables and figure, and the demo-findings paragraph. Updated `val_metrics_table.py` to average macro metrics over the classes present in a split. Merged PRs #8 to #10. Presentation: added the calibration and demo slides, and filled in the model parameter and variable counts. Report sections: 2 Related work, 7 Limitations and responsible use, 9 Contributions, plus the calibration paragraph in 5. |
| Julian Olano Medina | Handled training needed for comparisons. GitHub Username Cognizance. Worked from forked repo: https://github.com/Cognizaunce/plantvillage-baseline | His Milestone 2 work is the core of the final results: the joint model (`build_joint_dataset.py`, `experiments/joint_mobilenetv3`) is the final model used in the demo, and his `ood_eval.py` produces every OOD number in the report. Presentation: built and presents half of the slides (with Sufiya). Report sections: 4 Methods, 5 Experiments and results, 8 Conclusion and future work. |

## Generative AI disclosure

Chimamaka Okechukwu used Claude (Anthropic) for guidance on Git/GitHub workflow, for explaining the project
guidelines and results, for setting up and testing the backend and the demo UI, and for drafting
`plot_learning_curve.py` and `val_metrics_table.py`, which she reviewed and ran herself. She also received
feedback and edits from Claude on her own drafts of report text (the backend testing note, the calibration
paragraph and the demo-findings paragraph). `calibration.py` and the demo UI (`app.py`, `demo_ui`) were drafted
with Claude (Anthropic); she reviewed them, ran them, and wrote the analysis.

Sufiya Arab used Claude (Anthropic) to draft the data pipeline (`download_data.py`, `build_tomato_dataset.py`) and the
training changes (pretrained backbones, macro-F1, `--init_from`). She reviewed the code, ran the dataset builds and
the baseline training on her own machine, and committed the results. Commits authored `friend` / `Claude` come from this.
For Milestone 3 she also used Claude to draft `predict.py`, `gradcam.py`, `analyze_errors.py`, `calibration.py` (given to
Chimamaka, see above), the demo UI and the project `README.md`. She reviewed them, ran the OOD and error-analysis
evaluations on her own machine, and committed the results.

Julian Olano Medina used Claude (Anthropic) to draft his code (FieldPlant fine-tune and joint training runs,
`build_joint_dataset.py`, `ood_eval.py`, `plot_results.py`). He reviewed it, ran every experiment on his own machine,
and committed the results.