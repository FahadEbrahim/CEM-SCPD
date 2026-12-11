# CEMs input datasets

The bundled CSVs contain the April 2026 reannotations used in the paper. `run.py` and `tools.run_baselines` read these files by default. The export omits the `source_pair_dir` column. All other fields retain their original values and row order.

| File | Input | Pairs |
| --- | --- | ---: |
| [`conplag1.csv`](conplag1.csv) | ConPlag raw | 911 |
| [`conplag2.csv`](conplag2.csv) | ConPlag template-free | 911 |
| [`irplag.csv`](irplag.csv) | IR-Plag | 460 |

ConPlag is by Evgeniy Slobodkin and Alexander Sadovnikov and is distributed under CC BY 4.0. The CEMs export pairs the upstream raw and template-free submissions in CSVs and adds the study's plagiarism-level annotations. [ConPlag deposit](https://doi.org/10.5281/zenodo.7332790) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

IR-Plag is by Oscar Karnalim, Setia Budi, Hapnes Toba, and Mike Joy. The CEMs export pairs the upstream submissions in a CSV and adds the study's annotations. [IR-Plag paper](https://doi.org/10.15388/infedu.2019.15) · [IR-Plag dataset](https://github.com/oscarkarnalim/sourcecodeplagiarismdataset) · [Apache 2.0 license](LICENSE-IR-Plag.txt)
