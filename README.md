# Can Code Evaluation Metrics Detect Code Plagiarism?

Fahad Ebrahim and Mike Joy, LEARNER 2026. [Paper](https://arxiv.org/abs/2604.25778v1)

The default `string_only` mode works without Matheel. Use the [`no-matheel` branch](https://github.com/FahadEbrahim/CEM-SCPD/tree/no-matheel) for a version that always uses the built-in string RUBY scorer.

## Setup

Use Python 3.12 on Linux, Java 21 with JPlag 5.0.0, and Node 20 with Dolos 2.7.1. The scorer reads the bundled April reannotations in `dataset/`. Pass `--dataset-root PATH` to use another copy. Install CodeBLEU separately to retain the Tree-sitter version used by the scorer. [Dataset and attribution](dataset/README.md) · [JPlag 5.0.0](https://github.com/jplag/JPlag/releases/tag/v5.0.0) · [Dolos](https://dolos.ugent.be/)

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps codebleu==0.7.0
```

## Score and evaluate pairs

```sh
JPLAG_JAR=/path/to/jplag.jar
python run.py --jplag-jar "$JPLAG_JAR" --output-dir results/raw
python run.py --jplag-jar "$JPLAG_JAR" --preprocess-mode synsem_basic \
  --output-dir results/preprocessed
python evaluate.py
```

The scorer uses string RUBY and CodeBERTScore with 12 layers and a 512-token limit. Set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` to use cached weights. [CodeBERT revision](https://huggingface.co/microsoft/codebert-base/tree/3b0952feddeffad0063f274080e3c23d75e7eb39)

The optional analysis commands compute bootstrap intervals and plot the generated curves.

```sh
python -m tools.bootstrap
python -m tools.figures results/evaluation
```

## JPlag and Dolos baselines

Run just the two tools on the [reannotated input CSVs](dataset/README.md) with the scoring environment installed. The command computes AUROC and average precision for both study variants from the same raw-code tool scores.

```sh
python -m tools.run_baselines --jplag-jar "$JPLAG_JAR" --dolos /path/to/dolos \
  --out results/baseline-fresh
```

Pass `--scores PATH` in place of `--jplag-jar` to evaluate a score CSV produced by this command.
