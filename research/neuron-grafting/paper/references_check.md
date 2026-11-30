# references_check

Fetched 2026-11-26. 40 entries: 40 VERIFIED, 0 UNVERIFIED. Venue is taken from the "Comments" line of the arXiv page ("accepted at X"); no proceedings page was opened for those, so no page numbers are given.

| key | status | note |
|---|---|---|
| meng2022rome | VERIFIED from https://arxiv.org/abs/2202.05262 | NeurIPS 2022 per comments |
| meng2023memit | VERIFIED from https://arxiv.org/abs/2210.07229 | No venue on page. year=2022 is v1; v2 is Aug 2023. Key says 2023. |
| huang2023tpatcher | VERIFIED from https://arxiv.org/abs/2301.09785 | ICLR 2023 per comments |
| hartvigsen2023grace | VERIFIED from https://arxiv.org/abs/2211.11031 | NeurIPS 2023 per comments; v1 was Nov 2022 |
| dong2022calinet | VERIFIED from https://arxiv.org/abs/2210.03329 | Id was not given; found by title search, then checked on the abs page. Findings of EMNLP 2022. |
| fei2025neuraldb | VERIFIED from https://arxiv.org/abs/2507.18028 | No venue on page |
| panigrahi2023skill | VERIFIED from https://arxiv.org/abs/2302.06600 | ICML 2023 |
| zhao2021calibrate | VERIFIED from https://arxiv.org/abs/2102.09690 | ICML 2021 |
| fei2023domain | VERIFIED from https://arxiv.org/abs/2305.19148 | Real title is "Mitigating Label Biases for In-context Learning" (ACL 2023). I read only the first two abstract sentences (about label bias in ICL). I did not see "domain-context calibration" named in the fetched text, so check that before citing it for that method. |
| zhou2023batch | VERIFIED from https://arxiv.org/abs/2309.17249 | ICLR 2024 |
| zheng2023pride | VERIFIED from https://arxiv.org/abs/2309.03882 | Real title is "Large Language Models Are Not Robust Multiple Choice Selectors" (ICLR 2024 Spotlight). The abstract excerpt I read covers selection bias; PriDe is not named in it. |
| benzaken2022bitfit | VERIFIED from https://arxiv.org/abs/2106.10199 | ACL 2022 main |
| hu2021lora | VERIFIED from https://arxiv.org/abs/2106.09685 | No venue on page |
| burns2022ccs | VERIFIED from https://arxiv.org/abs/2212.03827 | ICLR 2023 |
| orgad2024know | VERIFIED from https://arxiv.org/abs/2410.02707 | No venue on page |
| park2025hidden | VERIFIED from https://arxiv.org/abs/2509.23782 | Real title "Bridging the Knowledge-Prediction Gap in LLMs on Multiple-Choice Questions"; matches the described topic (KAPPA intervention). ICML 2026 accepted; v1 was Sep 2025. |
| silent2026 | VERIFIED from https://arxiv.org/abs/2610.08018 | Real title "Structured but Silent: Probing Capability Requirements in LLM Hidden States". The task is 8-way capability classification of tool-use queries, not a generic classification task. AACL-IJCNLP 2026 Findings. |
| hewitt2019control | VERIFIED from https://arxiv.org/abs/1909.03368 | EMNLP 2019 |
| wu2024reft | VERIFIED from https://arxiv.org/abs/2404.03592 | Comments say "preprint" |
| geva2021kv | VERIFIED from https://arxiv.org/abs/2012.14913 | EMNLP 2021 |
| voita2023dead | VERIFIED from https://arxiv.org/abs/2309.04827 | No venue on page |
| sokar2023dormant | VERIFIED from https://arxiv.org/abs/2302.12902 | ICML 2023 oral |
| mallya2018packnet | VERIFIED from https://arxiv.org/abs/1711.05769 | No venue on page. year=2017 is v1; key says 2018 (v2). |
| wang2022skill | VERIFIED from https://arxiv.org/abs/2211.07349 | EMNLP 2022 |
| peskov2019multidogo | VERIFIED from https://aclanthology.org/D19-1460/ | Seven authors, pp. 4526-4536, DOI 10.18653/v1/D19-1460 |
| takehi2026sparks | VERIFIED from https://rikiyat.github.io/blog/weight-space-programming/ | Authors as listed on the page. Date 2 Nov 2026; a response section was added 12 Nov 2026. |
| kolpona2026 | VERIFIED from https://arxiv.org/abs/2611.33973 | Submitted 25 Nov 2026 |
| quintero2026write | VERIFIED from https://arxiv.org/abs/2611.28483 | Sole author. Submitted 21 Nov 2026. |
| scalpel2026 | VERIFIED from https://arxiv.org/abs/2611.33426 | Submitted 24 Nov 2026 |
| hu2026exploring | VERIFIED from https://arxiv.org/abs/2611.09382 | Submitted 6 Nov 2026 |
| skianis2026 | VERIFIED from https://arxiv.org/abs/2611.26841 | Real title "Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models". Matches the described topic. |
| tftv2026 | VERIFIED from https://arxiv.org/abs/2609.09054 | Comments say NeurIPS 2026 |
| iwibench2026 | VERIFIED from https://arxiv.org/abs/2611.08647 | Submitted 5 Nov 2026 |
| weightbench2026 | VERIFIED from https://arxiv.org/abs/2611.18553 | Submitted 13 Nov 2026. Title "WeightBench: Evaluating Language Models as Weight-Space Programmers". |
| lora2026spatial | VERIFIED from https://arxiv.org/abs/2611.27089 | Submitted 20 Nov 2026 |
| cast2024 | VERIFIED from https://arxiv.org/abs/2409.05907 | ICLR 2025 Spotlight |

## Six summaries

All six are from the arXiv abstract page only ("abstract only"). Full texts were not read.

**kolpona2026** (abstract only). Kolpona is an agentic framework that improves open-weight LLMs for RTL generation "without gradient training", by a form of weight-space programming that "writes single neurons in closed form into the weights". An edit is kept "only when testbench results on fresh tasks favour it". It edits 16 neurons in Qwen3.5-4B, raising VerilogEval v2 pass@1 from 31.7% to 55.4% for the model alone, and also reports results on Qwen3.8-27B and transfer to HumanEval+ and MBPP+. The abstract does not say whether neurons are added or overwritten, and it does not mention LoRA. Fine-tuning appears only as the usual approach that "needs large sets of verified designs and GPU training", with no head-to-head numbers.

**quintero2026write** (abstract only). An AI agent adds capabilities by "adding gated attention heads and MLP neurons inside its existing layers", so components are added, not overwritten. It uses no gradients: "without backpropagation and without fitting any weight to the answers of task examples". The agent gets 50 model passes. On Qwen2.5-1.5B-Instruct and Gemma-3-1B-it, six BIG-Bench Hard modules raise the normalized score from 19.95 to 41.05 and from 10.25 to 32.86, with the next-token distribution on WikiText unchanged ("KL exactly 0"). For exact multiplication at lengths not run during writing, both models score 100.0%, against "a LoRA with the same budget: at most 2.1%".

**scalpel2026** (abstract only). A single LLM agent (DeepSeek-V4.1-Flash, up to 50 dev evaluations) edits Qwen2.5-Math-1.5B-Instruct in three tasks: targeted weight repair, structured MLP neuron pruning with the pruned weights zeroed, and layer removal with repair. Existing weights are edited or zeroed and no neurons are added. For GoEmotions, a ridge-based classifier is "written into agent-selected weight rows", and macro-F1 on test goes from 0.100 to 0.396-0.451 for the agent edits. The abstract does not say whether gradients are used and does not mention fine-tuning or LoRA. Its comparisons are to random edits of the same shape, a prompt instruction, and non-LLM procedures, which "reproduce much of the performance once given the location and form of intervention found by the agent".

**hu2026exploring** (abstract only). The paper studies weight-space programming, in which reasoning agents "directly inspect and modify neural network parameters". It covers 16 editing trajectories on seven benchmarks with Qwen3.5-0.8B and Qwen3.5-9B. Gains are localized: "modifying only 1,023 parameters yields a 29.45-point improvement" on MATH-500. Transfer is uneven, results vary widely between trajectories, and six of the 16 keep the original weights when improvements cannot be validated. The abstract does not say whether neurons are added or overwritten and does not detail gradient use beyond framing WSP as an alternative to gradient-based adaptation. It does not mention fine-tuning or LoRA.

**skianis2026** (abstract only). Weight-space programming is described as a frontier model's ability to "read another network's weights and edit them without gradient descent". Across six tasks, four frontier editors and three families of weaker models, the editors mostly measure the in-context-learning task vector (the residual-stream shift the examples cause at the final prompt token) and write it into the weights. At its sparsest, the write goes "into near-silent MLP units keyed to the prompt format". Accuracy reaches that of ICL and of fine-tuning on the same examples, "LoRA included, usually leaving perplexity untouched", but gets worse when the wording changes. When unfinished runs are counted, "one editor falls below fine-tuning". The abstract does not say whether units are added or existing ones are used, and it does not name the models.

**park2025hidden** (abstract only). Real title: "Bridging the Knowledge-Prediction Gap in LLMs on Multiple-Choice Questions" (ICML 2026 accepted). Models often answer multiple-choice questions wrongly even when the right answer is in their hidden representations, which the authors call "a misalignment between internal knowledge and output behavior". They identify "distinct knowledge and prediction subspaces in the residual stream" and introduce KAPPA, "a lightweight inference-time intervention" that aligns the two subspaces. It reduces the gap "across diverse MCQ benchmarks and models" and "generalizes to free-form settings". The abstract names no models or datasets, and it neither adds neurons nor edits weights, so it is an inference-time intervention and not weight programming. It does not mention fine-tuning or LoRA.

## Added 2026-11-27 (asked for by a reviewer)

| key | status | note |
| --- | --- | --- |
| larson2019clinc | VERIFIED from https://aclanthology.org/D19-1131/ | EMNLP-IJCNLP 2019, pages 1311-1316; the far-wording set's source |
| lipton2018labelshift | VERIFIED from https://arxiv.org/abs/1802.03916 | comments field: ICML 2018 |
| subramani2022steering | VERIFIED from https://arxiv.org/abs/2205.05124 | comments field: ACL 2022 Findings |
