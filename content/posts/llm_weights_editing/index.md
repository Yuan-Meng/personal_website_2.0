---
title: "Direct LLM Weight Editing: Black Magic or the Future?"
date: 2026-11-30
categories: ["recommender systems", "large language models"]
toc: true
---

vision repairing himself 


# TL;DR

Pinterest's edits are more meaningful and more effective than MIT's. Each edited parameter has a known role in a cosine retrieval model, and measured recall decides its value. MIT's edit is one fix to one pathology in a small language model, chosen by the LLM from at most 50 rounds of feedback.

- **Meaningful.** Every useful Pinterest edit touches an aggregation parameter: one that sets how much an already-computed signal counts, or where the origin of the embedding space sits. Under cosine scoring these map to retrieval concepts such as an item prior or an evidence weight.
- **Effective.** The agent's loop scored about 190,000 search candidates and more than 2,000 edit configurations with a cached, forward-only evaluator. The LLM picks the sites and an evolution strategy searches the values.
- **Helped by the task.** Cosine top-k retrieval ignores output scale and runs in one forward pass, so the response to an edit is graded. A sampled language model feeds its output back in, so MIT's gain comes from removing one loop, and decoding settings move the same number: in one replication the unedited model scored 7.8% on MATH-500 at temperature 0.6 and 19.6% at 1.0.
- **Validated.** Pinterest edits the shipped model, holds out days, and ran week-long A/B tests at about 10M users per arm. MIT reports no steering or fine-tuning baseline, and a later survey preprint found that turning thinking off recovers 94% of the gain.
- **Same limit.** Both results remove an obstacle. Neither adds a capability, and neither shows that the LLM understands weights.

# Side by Side

|   | MIT: Sparks of Weight-Space Programming | Pinterest: Weight Coding |
| :---- | :---- | :---- |
| **Published** | Blog post, Nov 2, 2026 (Takehi, Teoh, Zhang, Khattab) | arXiv 2611.29613, Nov 22, 2026 (Hou et al.) |
| **Claim** | A capability: LLMs can read and write weights. The authors call it a concept, not a method. | A method: evolve production recommenders through executable weight edits scored by an evaluator. |
| **Editor** | GPT-6 Astra in a Python kernel | Opus 5.5 coding agent, which also built the evaluator |
| **Target** | Qwen3.5-0.8B in thinking mode | 147M-parameter two-tower Image Search retriever, cosine scoring |
| **Feedback** | 10, 25 or 50 forward-pass batches | About 190,000 search candidates and 2,000+ edit configurations |
| **Who sets values** | The LLM | The LLM picks sites; an evolution strategy searches 2k to 13k scalars at a time |
| **What changed** | One direction in 64 MLP output columns in each of layers 15 and 19 (131,072 weights) | LayerNorm gain and offset (128 values), five token-mixing matrices (2,064 values), branch projections, head bias |
| **Headline** | MATH-500 from 7.9% to 48.1%; answers hitting the token limit from 93% to 33% | Recall@10 up about 15 points (+24% relative) |
| **Validation** | Benchmarks Astra never saw; no steering or fine-tuning baseline | Dev, filter and held-out days; A/B tests at about 10M users per arm for about a week |
| **Simpler alternative** | A constant steering vector at the same two layers scores about the same (50.8 vs 50.0 on MATH-500 in one independent write-up) | Not tested: no agent-free control and no recall comparison against fine-tuning |
| **Where it fails** | Gemma 3 270M: about one point or less on MATH-500 | PinRec +2.31 pp unordered R@1; 1.37B ranker +0.53% utility NDCG |

# What the Pinterest Edits Mean

All reported gains come from the query tower. The encoders and the item tower are untouched.

- **LayerNorm gain (L0).** Sets how much the shortcut-carried tokens count against later branches. The trained gains ended below their initial values, and resetting the L0 gain lowers last-day training loss from 1.300 to 1.015.
- **LayerNorm offset (L1).** A vector shared by every query, which pulls retrieval toward hub Pins. Resetting it together with the L0 gain changes 128 values and adds 10.1 points of recall@10.
- **Token-mixing matrices.** Weights that mix the 35 query-side tokens. Searching their 2,064 values adds 13.7 points, and the search flattened token shares (normalized entropy from 0.94 to 0.97).
- **Branch output projections.** Switches on the learned interaction branches. Zeroing all four adds 6.1 points, so the trained branches cost this metric.
- **Retrieval head bias.** Adding the direction from the non-fresh to the fresh mean item embedding boosts fresh Pins. One scalar moves the fresh share of the top 10 between 2% and 70%.
- **Head interpolation.** Mixing in 20% of another head's weights blends two objectives.

With the 13.6M-parameter DHEN randomly re-initialized, a search over 2,448 mixing and LayerNorm values still beat production by 9.8 points. The knowledge sits in the encoders and the item index, and the edits change how it is combined.

# Caveats on the Pinterest Result

- The agent's own contribution is unmeasured. The paper has no control with random edits, an automated scan, or a plain evolution strategy.
- Online gains are source-level and come with trade-offs. The save-objective arms gained 8.4 to 10.7% saves per user and lost 14.6 to 24.9% of long clicks.
- 23% of edits that moved dev-day recall by more than a point reversed sign on another day, and searched edits lost 4.5 points on average from dev to held-out days.
- The meaning assigned to each parameter above is an interpretation. The paper does not name the 35 tokens or map the three heads to engagement types.

# References

1. MIT's original post 👉 [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (2026) by Takehi et al., *MIT CSAIL*.
2. Pinterest's paper 👉 [*Weight Coding: Evolving Web-Scale Recommenders through Direct Weight Edits with LLM Agents*](https://arxiv.org/abs/2611.29613) (2026) by Hou et al., *arXiv*.
3. The replication with the temperature comparison 👉 [*Same Fix, Different Weights*](https://arxiv.org/abs/2611.20953) (2026) by Kundu, *arXiv*.
4. The steering-vector comparison 👉 [*Can a Linear Program Do Weight-Space Programming?*](https://nathan.rs/posts/weight-space-lp/) (2026), blogpost.
5. The thinking-off result 👉 [*Weight-Space Programming with Large Language Models: A Survey*](https://www.preprints.org/manuscript/202611.2644) (2026) by Türkoğlu, *Preprints.org*.