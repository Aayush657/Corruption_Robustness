# AI-assistance log

Required by the course (D2 rule 4): the report must state exactly what was AI-generated.
AI assistant: Claude (Anthropic), used through Claude Code. "AI-generated" = written by the AI;
"human" = written by Aayush. Aayush must review every AI-generated file before signing the
declaration ("All AI-generated code was reviewed, tested, and is fully understood").

| Date | File / component | Origin | Reviewed by Aayush? |
|---|---|---|---|
| (before) | Research proposal D1 (questions, hypotheses, design) | Human (Aayush) | — |
| 2026-11-16 | `config.yaml` | AI-generated (values from D1, Zenodo, torchvision, AugMix code) | No |
| 2026-11-16 | `src/common.py`, `src/metrics.py`, `src/bootstrap.py` | AI-generated | No |
| 2026-11-16 | `src/prepare_dataset.py`, `src/models.py`, `src/inference.py` | AI-generated | No |
| 2026-11-16 | `tests/test_metrics.py`, `tests/test_pipeline.py` | AI-generated | No |
| 2026-11-16 | `requirements.txt`, `.gitignore`, `README.md`, `data/README.md` | AI-generated | No |
| 2026-11-16 | All files in `documentation/`, `PROJECT_STATE.md` | AI-generated | No |
| 2026-11-16 | `src/analysis.py`, `src/visualisation.py`, `reproduce.py`, `tests/test_analysis.py` | AI-generated (decision rules from D1 §10; plain readings A1–A16 drafted by the AI, pending Aayush's review) | No |
| 2026-11-16 | Choice of Option A for C1–C3 | Human (Aayush) | — |
| 2026-11-16 | Choice of Hugging Face as the ImageNet route | Human (Aayush) | — |
| 2026-11-16 | Hugging Face adapter in `src/prepare_dataset.py` (`labels` step, parquet clean source), its tests, `notebooks/colab_run.ipynb` | AI-generated | No |
| 2026-11-16 | gzip fix in `extract_imagenet_c` and its test; running the Colab notebook in the browser (Aayush did the sign-ins, terms, token and Drive permission) | AI-generated / AI-operated | No |
| 2026-11-16 | `report/main.tex` skeleton (prose adapted from the proposal), `report/references.bib` (proposal refs + ImageNet, AugMix, torchvision), `documentation/viva_guide.md`, `documentation/reproducibility.md` | AI-generated | No |
| 2026-11-16 | `report/cvpr.sty`, `report/ieeenat_fullname.bst` | Official CVPR author kit (github.com/cvpr-org/author-kit), unchanged | — |
| 2026-11-19 | Running Setup, the pilot and step 4 on a T4 through Chrome; precision set to FP16 by rule A10 | AI-operated (Aayush did the sign-ins and the Drive permission) | No |
| 2026-11-24 | `kaggle/upload_from_colab.py`, `kaggle/run_on_kaggle.py` (step 7 on Kaggle) | AI-generated | No |
| 2026-11-24/25 | Running steps 5, 7 and 8 on Colab (T4) through Chrome; recording results in the documentation | AI-operated (Aayush did the Drive sign-ins) | No |
| 2026-11-25 | Downloading the outputs from Drive through Chrome; running `reproduce.py` and the tests on the laptop | AI-operated (Aayush approved the download) | No |
| 2026-11-25 | Tie-break in `src/analysis.py` for `classes_largest_drop.csv` | AI-generated (Aayush approved) | No |
| 2026-11-28 | `demo.py`, `tests/test_demo.py` (live demo on any photo; not part of the results) | AI-generated | No |

Reused public code (to be cited in README and report): none copied. `src/prepare_dataset.py`
reproduces the resize/crop/JPEG steps of `make_imagenet_c.py` (hendrycks/robustness, Apache-2.0)
and the AlexNet reference errors come from `google-research/augmix` (Apache-2.0).
