# Qualitative experiment — automated multi-annotator agreement pipeline.
#
# Human annotations: data/human_annotations.csv
#   Columns: dataset, perturbation, layer, feature_index, layer_group, set,
#             neuronpedia_url, description, category, split
#   split = 'shot'  (12 few-shot examples, 2 per category)
#         | 'test'  (98 features used for κ evaluation)
#
# Codebook:  src/qualitative/codebook.yaml
# Config:    src/qualitative/config.py
#
# Pipeline (run from repo root):
#   python src/qualitative/run_annotators.py      # runs all four stages
#
# Stages:
#   stage1_fetch.py        fetch Neuronpedia max-activating examples
#   stage2_fewshot.py      few-shot categorization on test split only
#   stage3_agreement.py    compute Cohen's κ / Fleiss' κ on test split
#   stage4_plot.py         heatmap of feature categories by layer group
#
# Manual annotation tools:
#   qualitative_manual.py  select features -> data/human_annotations.csv
