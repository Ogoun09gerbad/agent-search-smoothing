# Agentic search as noisy optimisation

![An agent optimising a noisy validation score: its best validation score climbs while the true score of the returned solution stays flat; smoothing over similar solutions reduces the optimism of the reported score.](figures/hero.png)

*Left: one search; the agent returns the node with the best validation score, which is 2.5 points above its test score. Right: mean over 20 searches per dataset; smoothing uses the configuration distance with a bandwidth tuned on other searches. The figure is built by `figures/make_hero.py`.*

Data-science agents (AIDE, AIRA-dojo, MLE-STAR, ...) search a tree of programs: they draft solutions, edit the one with the best validation score, and return the best node. The validation score is noisy, so they optimise a noisy estimate of what they should improve. This repository is a small, fully reproducible experiment on three questions:

1. **Noise or adaptivity?** How much of the gap between validation and test comes from evaluation noise, and how much from the search itself?
2. **Which geometry?** Which distance between solutions (search-tree hops, configuration edits, program text, prediction disagreement) predicts test performance?
3. **Does smoothing help?** Does pooling validation scores over neighbouring solutions choose a better final solution, or report a more honest score, than the plain arg-max?

Everything is in the notebook: [`agent_search_smoothing.ipynb`](agent_search_smoothing.ipynb).

## Set-up

Public traces of LLM agents with a test score for every node are not available, so `agent_search.py` replaces the language model with a greedy agent over scikit-learn pipelines (5 model families, about 1,900 configurations). It keeps the structure that matters: a tree of programs, local edits of the best-looking node, a small validation set (300 rows) as the agent's only signal, and a large test set (20,000 rows) as ground truth.

* 2 OpenML datasets: electricity (id 151) and adult (id 1590)
* 20 independent searches per dataset (fresh random splits), 120 nodes each
* baselines: arg-max of validation score; re-scoring the top 5 nodes with 5-fold cross-validation
* the bandwidth of the smoothing kernel is tuned on half of the runs and evaluated on the other half

## Main findings

| | electricity | adult |
|---|---|---|
| optimism of the returned node (val − test, accuracy points) | 2.7 | 2.4 |
| mean error of draft nodes / edited nodes | +0.06 / +0.88 | +0.11 / +0.64 |
| correlation of child and parent validation errors | 0.93 | 0.88 |
| regret, arg-max | 0.57 | 0.62 |
| regret, CV top-5 (25 extra fits) | 0.55 | 0.49 |
| regret, smoothed with configuration distance | 0.65 | **0.37** (p = 0.004) |
| optimism of the reported score, smoothed with configuration distance | 1.3 | −0.4 |

* **Greedy search spreads luck through the tree.** Drafts are unbiased, but edits inherit the lucky validation error of the parent they were chosen from.
* **Close in predictions is not the same as good for smoothing.** Prediction disagreement best predicts test differences, but its nearest neighbours share the same validation noise, so averaging them removes nothing. It is the worst distance for selection.
* **Smoothing helps reporting more than selection.** It reduced the regret on one dataset out of two, and the optimism of the reported score on both.

These are small experiments on a toy agent. They suggest hypotheses, they do not settle them. The limits and next steps are at the end of the notebook.

## Reproduce

```bash
pip install -r requirements.txt
jupyter notebook agent_search_smoothing.ipynb
```

The traces are stored in `results/` (`*_nodes.csv.gz`: one row per node with parent, operator, program text, validation, test and cross-validation scores; `*_preds.npz`: validation predictions). The notebook reads them and runs in under a minute. Delete `results/` to recompute the searches from scratch: about 8 minutes per dataset on 12 cores. Seeds are fixed, and a recomputation gives the same traces.

| file | content |
|---|---|
| `agent_search.py` | search space, draft and edit operators, greedy search, trace storage |
| `smoothing.py` | the four distances, kernel smoothing, selection rules |
| `agent_search_smoothing.ipynb` | analysis and figures |
| `figures/make_hero.py` | the figure at the top of this page |

## References

* Toledo et al. *AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench.* NeurIPS 2025.
* Eve, Varoquaux and Moreau. *Crossing the Validation Crisis: Cross-Validation Reduces Benchmarking Variance Surprisingly Well.* NeurIPS 2026.
* Jiang et al. *AIDE: AI-Driven Exploration in the Space of Code.* 2025.
* Cawley and Talbot. *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.* JMLR 2010.

## Author

Géraud Badélé Ogounchi ([ogoun09gerbad.github.io](https://ogoun09gerbad.github.io)). Licensed under the BSD 3-Clause License.
