# Style or varnish? Auditing what a CNN uses to date a painting

Individual project for MGSC 673 (Introduction to Artificial Intelligence and Deep Learning), McGill University, Fall 2026.

An old painting carries two kinds of clues about its date: its style (composition, brushwork, palette) and its physical aging (yellowed varnish, cracks, the colour cast of an old photograph). Only the style says when the artist worked; the aging is something a forger can fake. I fine-tuned a ResNet-50 to predict the year of creation of 2,850 public-domain paintings from The Metropolitan Museum of Art, then tested what its answer is based on.

## Results

| | |
|---|---|
| Test MAE, artists never seen in training | **58.4 years** (95% interval 48.8 to 68.7) |
| Guessing the mean year | 131.8 years |
| 5-fold cross-validation by artist | 51.8 years |
| 831 paintings from the Cleveland Museum of Art, never used for training | 56.6 years |
| The 25% of paintings the model is most sure about | 22.7 years |

- **Style, not varnish.** Removing the yellow cast from the test images changes the error by -0.9 years (interval -2.7 to +1.0), no more than a placebo. Removing fine detail (+25.7 years), colour (+20.2) or composition (+7.8) is what hurts.
- **Artificial aging does not make a painting look older.** Yellowing and synthetic cracks push the predicted date *later*, the opposite of what a forger would want.
- **Overfitting is the main limit.** About 5 years of error on training paintings against about 49 on validation; the learning curve has not flattened, so more paintings would help.

![Predicted against recorded year](figures/fig_pred_vs_true.png)
![Change in error when one cue is removed](figures/fig_counterfactuals.png)

## Model

ResNet-50 with ImageNet weights (`IMAGENET1K_V2`), last residual block fine-tuned, 22 bins of 25 years with soft ordinal targets, prediction = expected year, mean of 3 seeds. Every choice was made on the validation set, one experiment at a time (E1 to E6 in the notebook), with paired 95% intervals from resampling artists.

![Architecture](figures/fig_architecture.png)

## Files

| Path | Content |
|---|---|
| `style_or_varnish.ipynb` | The full project, executed, with outputs |
| `build_nb.py` | Script that generates the notebook |
| `prepare_data.py` | Builds `data/selected.csv` from `MetObjects.csv` |
| `download.py`, `download_cleveland.py` | Download the images from the museums' public APIs, one request at a time |
| `data/selected.csv` | The 2,850 Met paintings kept, with derived columns |
| `data/cleveland.csv` | The 832 Cleveland paintings (CC0 images only) |
| `data/image_meta.jsonl` | Image URL, original size and artist identifiers of each Met painting |
| `results/` | One JSON per training run: epoch log, predictions, split signature |
| `figures/` | Figures saved by the notebook |

## Reproduce

1. `pip install -r requirements.txt` (Python 3.12; the notebook picks MPS, CUDA or CPU automatically).
2. Choose a working folder `PROJECT_DIR` (default `~/mgsc673_project`, or set the `PROJECT_DIR` environment variable). Copy `data/`, `results/` and the four scripts into it.
3. Download `MetObjects.csv` from https://github.com/metmuseum/openaccess into `PROJECT_DIR/data/`.
4. From `PROJECT_DIR`, run `python download.py` (about 90 minutes) and `python download_cleveland.py` (about 15 minutes).
5. Download the 6 weight files of the final recipe from the [v1.0 release](https://github.com/coredium98/style-or-varnish/releases/tag/v1.0) into `PROJECT_DIR/checkpoints/`.
6. Run the notebook top to bottom. With `results/` and the checkpoints in place nothing is retrained (about 7 minutes on an Apple M3). Without them, every model is trained again (3 to 4 hours).

## Data

The images are not redistributed here; the scripts fetch them from the museums' public APIs. The Met's collection metadata is released under CC0 (https://github.com/metmuseum/openaccess). The Cleveland Museum of Art's data is CC0 and `download_cleveland.py` keeps only images whose licence status is CC0 (https://openaccess-api.clevelandart.org). The CSV files here are modified, filtered versions of the museums' data, with derived columns (`year`, `span`, `artist_group`).

## Licence

The code (notebook, scripts) is released under the MIT licence, see `LICENSE`. The data files and figures derive from museum collections and keep the museums' terms: CC0 for The Met's metadata and for Cleveland's data and CC0 images.
