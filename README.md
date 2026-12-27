# Code for "Every weed counts once"

All experiments, one file per run, in the order in which they were run. `notebooks/` holds them as Jupyter/Kaggle notebooks (.ipynb), `scripts/` holds the same code as plain Python files. The notebooks are saved without outputs. They were run on Kaggle (Python 3, PyTorch, segmentation_models_pytorch, OpenCV, pandas; NVIDIA T4 x2 for the training runs, CPU for the others).

Data (not included): CognitiveWeeding (doi:10.5281/zenodo.24923248), WeedsGalore, PhenoBench (www.phenobench.org).

Each script reads the output of earlier ones. On Kaggle, add the earlier notebooks as inputs. Elsewhere, set the folders with the environment variables that start with P7_ (see the first lines of each script).

| Script | Content |
|---|---|
| p701.py | p7-01: download and inspect CognitiveWeeding (doi:10.5281/zenodo.24923248, CC BY 4.0) |
| p701b.py | p7-01 v2: prepare arrays (3.5 mm grid) + plant tables; fetch WeedsGalore |
| p702.py | p7-02: out-of-area predictions with 3 segmentation networks + Gate 3 clustering test |
| p703.py | p7-03: spray simulation with real misses against published miss assumptions (Gate 4) |
| p704.py | p7-04: choosing threshold + margin from a few labelled patches (Gate 5) |
| p704b.py | p7-04: choosing threshold + margin from a few labelled patches (Gate 5) |
| p705.py | p7-05: can missed weeds be predicted on another date or field from predicted blob sizes, without labels there? |
| p706.py | p7-06: rank spray cells by expected weeds (seen + unseen) instead of "detected weed + margin" |
| p707.py | p7-07: networks that also predict EXPECTED WEEDS (every plant counts 1, whatever its size); same folds, length and settings as p7-02 |
| p708.py | p7-08: expected-weed network (p7-07) against simple spray rules, with and without position error |
| p709.py | p7-09: safe cutoff from a few labelled 2 x 2 m patches; the same safety allowance for the new map and for the simple rules |
| p710.py | p7-10: WeedsGalore file structure only (no model, no result) |
| p711.py | p7-11: CONFIRMATION on WeedsGalore. Method, settings and pass rule were frozen before this run (docs/Paper7_Plan_v3.md) |
| p712.py | p7-12: WeedsGalore re-evaluation with a spray grid that fits the 1.5 m tiles; same saved networks as p7-11, no training |
| p713.py | p7-13: two more random seeds of the frozen method on WeedsGalore (trained on the official train tiles), corrected spray grid |
| p714a.py | p7-14a: DEVELOPMENT. Three networks together (ensemble) and small variants of the score, CognitiveWeeding maps |
| p714b.py | p7-14b: DEVELOPMENT. Ensemble and score variants on WeedsGalore (no longer untouched) |
| p715.py | p7-15: PhenoBench -> 3.5 mm mosaics of 1.0 m tiles (10 x 10 full spray cells). Data facts only, no model, no result |
| p716.py | p7-16: CONFIRMATION of method version 2 on PhenoBench. Method and pass rule were frozen before this run (docs/Paper7_Plan_v3.md) |
| p717.py | p7-17: version 2 (three networks averaged): cutoff from labelled patches on all three data sets, and example tiles. Rules fixed before the run (docs/Paper7_Plan_v3.md) |
| p718a.py | p7-18: ABLATION on PhenoBench, one part of the training signal changed at a time; reading fixed before the run (docs/Paper7_Plan_v3.md) |
| p718b.py | p7-18: ABLATION on PhenoBench, one part of the training signal changed at a time; reading fixed before the run (docs/Paper7_Plan_v3.md) |
| p719.py | p7-19: figures and result analysis for Paper 7 (data samples, input to output, error by weed size, what is sprayed, escape definition, cell size, training loss). No new |
| p720.py | p7-20: CONTROL and SEEDS on PhenoBench. wseg = normal segmentation in which every weed PLANT has the same weight in the loss (no counting output); seg-s1, count-s1, seg |
| p721.py | p7-21: a spray score for products that must cover the whole weed. No training. Candidates are compared on CognitiveWeeding and WeedsGalore only; the script freezes the  |
| p722.py | p7-22: YOLO-type detector as a further comparison on PhenoBench. Three sizes of YOLO11-seg, fixed settings, no tuning, last weights, test tiles never used in training.  |
| p723.py | p7-23: all training routes with the same rules on PhenoBench: normal segmentation, plant-weighted segmentation, expected weeds, YOLO11-seg; exact position and 2 cm error, |
| p724.py | p7-24: plant-weighted segmentation on the two other data sets (CognitiveWeeding, 4 folds; WeedsGalore, official training tiles), same settings as p7-02, p7-07 and p7-11,  |
| p725.py | p7-25: plant-weighted segmentation (weed share per cell, no margin) in the labelled-patch test of p7-17 and in the analysis of p7-19. Same code, only the score is replace |
"# weed-spot-spraying" 
