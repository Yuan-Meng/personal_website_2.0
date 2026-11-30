---
title: "Direct Weight Editing by LLMs: Black Magic or the Future?"
date: 2026-11-30
math: true
categories: ["recommender systems", "large language models"]
toc: true
---

# Model-Led Model Evolution: Fiction or Reality?

<!-- TODO: figure of Vision repairing himself -->

In Marvel's [*VisionQuest*](https://en.wikipedia.org/wiki/VisionQuest), Vision carries five of Tony Stark's old AIs around in his mindspace --- J.A.R.V.I.S., F.R.I.D.A.Y., E.D.I.T.H., DUM-E, and U --- and calls upon them to repair damage, gain new abilities, and reason more deeply about his own mind than he could alone. Patching and enhancing a model using another model sounds like black magic.

{{< figure src="https://cms.blavity.com/wp-content/uploads/2026/09/VisionQuest-2-1-scaled.jpg" width="800">}}

On November 2, a team from MIT CSAIL published a [blogpost](https://rikiyat.github.io/blog/weight-space-programming/) showing just that ability --- they handed GPT-6 Astra the weights of a small open model, Qwen3.5-0.8B, and asked it to make the latter better at math without any training. Astra traced Qwen's tendency to think in circles down to two MLP layers, hand-edited those layers that made up 0.016% of Qwen's weights, and improved its MATH-500 score from 7.9% to 48.1%. The authors called this technique *Weight-Space Programming* and predicted that network weights will soon be natively optimized by LLMs that reason about them. This post soon made rounds in the AI industry. The pushback came within a day.

<!--more-->

Nobody disputed the numbers but many questioned what they meant:

- **Source of insights**: Matthew Honnibal [pointed out](https://honnibal.dev/blog/astra-read-write-misleading) that the Qwen result wasn't weight reading. Without tools, Astra only read raw weights on toy networks with 17K to 172K parameters. On Qwen, it wrote a Python kernel to inspect and edit the weights, and ran the model on ~50 batches of texts and practice problems to record activations and test candidate edits. So the headline result is code-driven agent work, not *insights* from the LLM itself.
- **Novelty**: Sean Goedecke [argued](https://www.seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights/) that the Qwen fix merely follows a recipe any competent researcher knows --- contrast activations on looping vs. non-looping text, then ablate the direction that separates those two cases. Mikhail Belkin's group [showed](https://www.lesswrong.com/posts/PD8Hmzro4N3piJSMP/a-closer-look-at-sparks-of-weight-space-programming) that the edit is mathematically a special case of activation steering, with the direction read off activations rather than weights.
- **Bug fix, not gain**: Qwen3.5-0.8B's poor math scores likely come from a bug --- loops in its thinking mode. Simply turning off thinking shows gains similar to weight editing: in Belkin's runs (1,152 GSM8K and MATH problems), it raised the unedited model's accuracy from 12.3% to 53.3%, close to the 57.7% from Astra's edit. A [survey](https://www.preprints.org/manuscript/202611.2644) of 70 follow-up reports also found that no-thinking mode recovers 94% of the gain without weight edits. So Astra most likely fixed a bug rather than giving the model a new ability. MIT's own Gemma run supports this: with no loops to remove, Gemma's MATH-500 only went from 6.8% to 7.7%.

Three weeks later, a team at Pinterest published a paper similar in spirit, where an Opus 5.5 agent directly edits the weights of a *production* two-tower retrieval model without retraining, improving held-out recall@10 by up to 15 points (+24% relative). In week-long A/B tests, that model lifted closeups from the edited retrieval source by 6.7%, and save-oriented variants lifted saves per user by 8.4% to 10.7%. A typical human-driven launch, by contrast, only improves these metrics by around 1%. They call this approach [*Weight Coding*](https://arxiv.org/abs/2611.29613).

Taken at face value, the two results seem contradictory --- is letting an LLM directly edit model weights a fad, or a promising new direction? Why did Pinterest's edits hold up in online A/B when MIT's result was written off as hype? In this post, let's review what each paper did, how each measured its gains, and when this trick might be worth a try 👀.

# A Closer Look at MIT vs. Pinterest Works

## MIT: Weight-Space Programming on Another LLM

In the MIT blogpost, every experiment uses a single "programmer", GPT-6 Astra. The core idea, *Weight-Space Programming* (WSP), is quite bold --- that an LLM "treats a network's weights like a program written in a programming language", which it can read to understand what a network computes and edit to change that computation, without relying on an optimizer. The eight experiments come in three flavors:

- **Reading weights**: Given all 17,253 weights of a small PPO policy as plain text, Astra named the game it was trained on, for all four games (Exp 1). It also worked out which shape a tiny diffusion model generates (Exp 2) and, from just the four middle blocks of a small Transformer, which language it was trained on and which heads do the copying (Exp 3, using Python for analysis but never running the model). Reading has limits, though: asked which of two Gemma 3 270M fine-tunes was the sycophant, Astra failed in all 4 attempts from weights alone and only got there once it could look at attention patterns (Exp 7).
- **Writing weights**: Given only the rules and source code of three MinAtar games, Astra wrote policy weights from scratch in one reply --- no data, no gradients, no rollouts. On Breakout, it scored 517.4 vs. 25.3 for PPO trained for 500M steps; on Seaquest and Asterix, it scored between PPO-100M and PPO-500M (Exp 5). With 50 forward passes of feedback, it wrote a 1.48M-parameter 9×9 Go network that beat a PPO baseline (Exp 6).
- **Fixing weights**: Shown one failed episode of a PPO policy that gets stuck while driving a car up a ramp, Astra explained the bug and edited 3.5% of the weights in one reply, taking success from 0 of 256 episodes to 1,024 of 1,024 (Exp 4). And then there's the headline: fixing Qwen's math scores (Exp 8).

In the Qwen experiment, Astra used a Python kernel to inspect and edit the model's weights, and a budget of 10, 25, or 50 {{< sidenote "forward passes" >}}One "forward pass" here is a whole batched run: the model answers up to 512 practice problems or reads up to 1,024 texts.{{< /sidenote >}} to run the model on its own texts and on practice problems from the GSM8K and MATH training sets, both to record activations and to test candidate edits. It noticed that the base model loops in thinking mode (85 of its first 96 practice answers ran into the 32,768-token limit), traced the loops to one direction written by the MLPs in layers 15 and 19, and subtracted that direction from 64 output columns in each layer, changing 131,072 weights (0.016% of Qwen3.5-0.8B's weights). The base and edited models were then tested under the same decoding settings (thinking on, temperature 0.6, 32,768-token cap) on benchmarks Astra never saw. Without any retraining, Qwen3.5-0.8B's math scores jumped substantially:

| Qwen3.5-0.8B | MATH-500 | GSM8K | IFEval | Hit token limit |
| :---- | :---- | :---- | :---- | :---- |
| Base | 7.9% | 13.8% | 21.0% | 93.0% |
| Edited, 10 passes | 12.3% | 25.7% | 49.0% | 87.2% |
| Edited, 25 passes | 14.1% | 25.1% | 39.9% | 86.4% |
| Edited, 50 passes | 48.1% | 67.1% | 62.3% | 33.1% |

The math gains depend heavily on removing the loops. With 10 or 25 passes, 86–87% of answers still hit the token limit and MATH-500 only creeps from 7.9% to 12–14%; only at 50 passes do most loops go away, and the score takes off. The authors' own negative result tells the same story: on Gemma 3 270M, which rarely loops, no edit moved MATH-500 by more than 1%. So Astra's edit seems to have removed a bug in a small Qwen model rather than added a new ability.

Follow-up works have shed more light on these findings:

- **The edit acts as a steering vector**: The edit is rank-1 in each layer, so all it does is push the residual stream along one direction at every token, $x \leftarrow x + Wh + (v^\top h) u$. In [one write-up](https://nathan.rs/posts/weight-space-lp/), a constant steering vector at the same two layers, with no weight edit at all, scores 50.8 on MATH-500 vs. 50.0 for Astra's edit.
- **Decoding settings matter**: In [Kundu's replication](https://arxiv.org/abs/2611.20953), the *unedited* model scores 7.8% on MATH-500 at temperature 0.6 (MIT's setting) but 19.6% at 1.0 (the model card's general setting for thinking mode). An edit that only rescales the final norm, which acts like a temperature change, already gets to 20.9–22.1%.
- **Turning thinking off removes more loops than the edit**: In [Belkin's runs](https://www.lesswrong.com/posts/PD8Hmzro4N3piJSMP/a-closer-look-at-sparks-of-weight-space-programming), the unedited model's loop rate is 87.0% with thinking on and 4.5% with thinking off, vs. 29.5% with Astra's edit.
- **"Reading" may be shallower than it sounds**: An [audit](https://arxiv.org/abs/2611.08070) of zero-shot weight reading by a different LLM, Claude Opus 5.5, on small CNNs found it's better described as "local arithmetic plus dataset priors" than as tracing a computation through the network.

## Pinterest: Weight Coding on Prod Retrieval Models

The Pinterest paper makes a much humbler claim: you can keep *evolving* a production recommender after training by having an agent propose weight edits and letting an evaluator decide which ones stay.

**The setup**: The agent is Opus 5.5 (with Max thinking) in a sandboxed shell, with access to production code, the training platform, and model artifacts. Engineers set the goals and approve what ships. The main target is the 147M-parameter two-tower retriever for Image Search. On the query side, 35 tokens (user, query Pin, context) go through a two-layer [DHEN](https://arxiv.org/abs/2203.11014), in which each layer sums a couple of interaction branches (attention, MLP, [MaskNet](https://arxiv.org/abs/2102.07619)) with a shortcut and applies LayerNorm, followed by a final MLP with three L2-normalized output heads. Query and Pin embeddings are scored by cosine similarity.

{{< figure src="https://www.dropbox.com/scl/fi/iw8lh98jzbip40fj2ojvk/Screenshot-2026-11-30-at-12.43.06-PM.png?rlkey=12mi3bwuq9xh3eazfenbdqonb&st=om3edud1&raw=1" caption="Pinterest's Image Search two-tower retriever (a) and the five kinds of edit sites in the query tower's DHEN (b): LayerNorm gains, offsets, branch outputs, the token-mixing shortcut, and the steerable head bias." width="1800">}}

**The agentic loop**: scan 👉 filter 👉 edit or search 👉 validate.

1. **Scan**: Try simple edit primitives (rescale, reset, remove, compress, interpolate, steer) on one module group at a time, leading to 1,258 edits across 130 module groups in the first pass.
2. **Filter**: Drop any edit whose effect flips sign on held-out data.
3. **Edit or search**: When the agent has a hypothesis about *where* to edit but not *what value* to use, it launches an evolution strategy to search through a few thousand scalars find the best value(s).
4. **Validate**: Score the survivors on held-out days that "never guide iteration", then let engineers decide what goes to A/B.

What makes the loop affordable is an edit-evaluate engine that the agent built for itself: run the production model once on the eval data, cache embeddings and intermediate outputs, and then for each candidate, rewrite parameters in GPU memory and recompute only what sits downstream. Forward passes only. In total, the agent scored 2,000+ edit configs and about 190,000 search candidates, and the best model cost roughly a quarter of GPU hours of regular fine-tuning.

**What got edited**: The scan covers both towers, but the edits that pay off cluster in the query tower's DHEN and its output heads. None of the edits the paper builds on touch the encoders or the item tower.

{{< figure src="https://www.dropbox.com/scl/fi/3mcgj3imh4337v3ohmil7/Screenshot-2026-11-30-at-2.54.01-PM.png?rlkey=d0j3oos8bsps0zm48kn11kjii&st=ynoduxyp&raw=1" caption="Six edit sites of Pinterest's agentic loop for the image retrieval model." width="1800">}}


| Edit site | What it changes | Example edit |
|---|---|---|
| **LayerNorm gain** | How loud a layer's output is next to what gets added after it (later branches, shared offsets) | Reset L0's gain to 1 (trained value ≈0.36): last-day *training* loss drops from 1.300 to 1.015 |
| **LayerNorm offset** | A vector added to every query alike, which can pull retrieval toward hub Pins | Reset L1's offset together with L0's gain: just 128 values, +10.1 points of recall@10 |
| **Branch output projection** | The on/off switch of a learned interaction branch (attention, MLP, MaskNet) | Zero all four, leaving only token mixing and LayerNorms: +6.1 points, so the trained branches were costing this metric |
| **Token-mixing matrices** | How much each query-side token counts, e.g., L0's shortcut mixes 35 tokens into 16 | Search all 2,064 values in the five matrices: +13.7 points, with token shares spread more evenly |
| **Head bias** | A vector shared by the three output heads; shifting it tilts every query the same way | Add the direction from the non-fresh to the fresh mean Pin embedding: one scalar moves the fresh share of the top 10 between 2% and 70% |
| **Head weights** | The retrieval head's own projection | Mix in 20% of another trained head's weights (one piece of a +8.8-point edit) |


{{< figure src="https://www.dropbox.com/scl/fi/tmt1ps0jstnuzvskyk2b3/Screenshot-2026-11-30-at-12.43.20-PM.png?rlkey=t57m57il5o80au867jhkpeccy&st=6amw1u5a&raw=1" caption="One edit at a time: most of the 1,258 single edits do nothing or hurt (a), but turning LayerNorm gains up (b), turning branches and the shared offset down (c), and spreading out token shares (d) all lift recall@10." width="1800">}}

The wildest experiment: re-initialize the entire 13.6M-parameter DHEN *at random*, search only 2,448 mixing and LayerNorm values, and the model still beats production by 9.8 points. This result suggests that the retrieval model's knowledge mainly sits in the encoders, the output head, and the item index --- the query token presentations, the task heads, and the Pin embeddings were already good, so the edits mainly change how the encoder's outputs are combined, by modifying mixing matrices to set how much each token counts and LayerNorm values to set how much each path (shortcut vs. branches) counts.

Offline gains are measured by recall@10 against a fixed corpus. The agent iterates on a dev day, weeds out unstable edits on separate filter days, and evaluates the survivors on held-out days. The best combo of edits resulted in a ~15-point recall@10 gain. In online A/B tests, closeup lifts across all six all-engagement arms tracked their offline recall gains with a Pearson correlation of 0.97. Three save-oriented arms raised saves per user from the edited source by 8.4% to 10.7%.

Some caveats about this paper:

- **Was the agent necessary?** There's no control with random edits or plain evolution strategies for value research. The paper compares GPU hours against fine-tuning, but not recall@10.
- **Online gains come with trade-offs**: The save-oriented arms lost 14.6% to 24.9% of long clicks. Five of the six all-engagement arms came in below production on saves (by up to 3.9%), and three on fresh share (by up to 12.3%). All is not perfect.
- **Edits are fragile**: 23% of edits that moved dev day recall@10 by more than a point flipped sign on another day, and the searched edits regressed by 4.5 points on average from dev to held-out days, even though they still beat production there.
- **Edits don't transfer**: The same recipe only yields +2.31 pp unordered recall@1 on [PinRec](https://arxiv.org/abs/2504.10507), Pinterest's generative retriever, and +0.53% utility NDCG on a 1.37B-parameter ranker. The LayerNorm gain reset that helped the retrieval model *hurts* both.


# What Makes Pinterest's Weight Coding Effective

Here are the two side by side:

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

Staring at this table, I see four differences that matter.

## Measured, Not Divined

In the Qwen experiment, the LLM chooses both *where* to edit and *what values* to write, with at most 50 rounds of feedback (and zero in the weight-reading experiments). That only works if the LLM truly understands what the weights are doing, which is exactly the claim the critics took apart.

Pinterest splits the job. The LLM only proposes *where* to look and which primitive to try; the values come from measurement. When a hypothesis names a site but not a number, an evolution strategy fills it in: perturb a few thousand scalars with 16 antithetic noise pairs per step, rank the 32 candidates by recall, and repeat (150 steps for the mixing matrices). The agent never has to understand the weights. It needs decent hunches and an evaluator that's hard to fool.

## The Knobs Mean Something

The two-tower model scores by cosine similarity, so only the *direction* of the query embedding matters. That immediately tells us which simple edits can and can't do anything:

- **Cancel out**: temperature, scaling the final head weights and bias together, or uniformly rescaling anything that feeds straight into a LayerNorm.
- **Re-weight the parts**: branch output projections, token-mixing matrices, LayerNorm gains, head interpolation. These decide how much each already-computed signal counts.
- **Shift the origin**: LayerNorm offsets and the shared head bias (steering vectors included). These add the same vector to every query.
- **Neither**: the dense matrices inside the attention, MLP, and MaskNet branches, the embedding tables, the encoders. These hold what the model knows and have no scalar handle.

Every useful Pinterest edit lives in the middle two buckets. I'd call them *aggregation parameters*, and each maps to something recsys folks already reason about daily: an offset shared by all queries is an item prior (hello, popularity bias and [logit adjustment](https://arxiv.org/abs/2007.07314)), mixing weights are evidence weights over input features, a head-bias shift is an attribute boost, and head interpolation is an objective blend. Astra's Qwen edit turns out to be an origin shift too (a steering vector), but in a model where nobody can tell you what that direction *means* beyond "loops less".

## Retrieval Forgives, Generation Doesn't

Top-k retrieval over a fixed corpus is an open-loop problem: one forward pass, one ranking, and scale doesn't matter. Nudge a knob a little and recall moves a little, which is why a dumb search can climb it.

A language model samples from $\text{softmax}(z/T)$ and feeds each sample back in, so logit scale *is* temperature and margins matter at every step. A thinking loop is a margin phenomenon: it lasts as long as the per-step probability of continuing the cycle stays near 1. That makes the response to an edit look like a cliff (the 10- and 25-pass edits barely dented the loops; the 50-pass edit removed most of them), and it means decoding settings can move the same number --- the 7.8% vs. 19.6% above.

The Pinterest paper even has an {{< sidenote "accidental control" >}}Not a clean one: PinRec differs from the two-tower in architecture, training, and metric.{{< /sidenote >}}. PinRec is also a retriever, but an autoregressive, generative one. Resetting its LayerNorm gains --- the same kind of edit that paid off on the two-tower --- *cost* 8.8 points of recall@10, and the edits that survived were worth a modest +2.31 pp.

## A Real Baseline and Real Holdouts

Pinterest edits the model it already ships, one fine-tuned on 320M Image Search engagement logs. Gains have to survive filter days, held-out days, and then a week of live traffic. MIT's baseline is a tiny model in a configuration where 93% of its answers never finish. Fixing a broken baseline makes for a great demo, but any other fix for the same breakage (a decoding flag, a steering vector) earns most of the same credit.

## Same Limit, Though

Before we crown Pinterest: both results are obstacle removal. MIT removed a loop. Pinterest removed what looks like an optimization artifact --- LayerNorm gains that training had shrunk below init, interaction branches that were net-negative for recall --- plus a mismatch between what the model was trained for and what the evaluator rewards. Neither edit taught a model anything it didn't already know, and neither shows that the LLM *understands* weights.

## So When Is an LLM Weight Edit Worth Trying?

My takeaways:

- **There's slack in the "how much" parameters**: The model was trained on one objective and is judged on another (a foundation model adapted to a surface, a new business goal), or a single training schedule left norms, offsets, and branch strengths out of balance.
- **Evaluation is cheap and hard to fool**: Forward-only, cacheable, with an offline metric that tracks online. Retrieval and other single-pass scorers qualify; long sampled generations mostly don't.
- **The LLM picks where, a search picks what**: Treat the agent as a hypothesis generator and harness builder, not an oracle.
- **You hold out like you mean it**: Separate days for iterating, filtering, and reporting, then A/B.
- **You're after unlocking, not teaching**: If the capability isn't already in the weights, go train.

# Where Does This Go Next?

## Old Ideas, New Operator

Almost every individual edit in these two papers has a long history:

- **Model editing**: [ROME](https://arxiv.org/abs/2202.05262) and [MEMIT](https://arxiv.org/abs/2210.07229) rewrite facts in LLMs with rank-one updates to MLP weights. Astra's Qwen fix has the same shape, aimed at a behavior instead of a fact.
- **Activation steering**: [ActAdd](https://arxiv.org/abs/2308.10248) steers by adding a vector to the residual stream, and [Arditi et al. (2024)](https://arxiv.org/abs/2406.11717) showed refusal is mediated by a single direction that can be ablated straight out of the weights. Replace "refusal" with "looping" and you have Exp 8.
- **Weight arithmetic**: [Model soups](https://arxiv.org/abs/2203.05482) and [task arithmetic](https://arxiv.org/abs/2212.04089) average and add weights across checkpoints. That's Pinterest's "interpolate" primitive.
- **Tuning only the small knobs**: [BitFit](https://arxiv.org/abs/2106.10199) trains only biases and [(IA)³](https://arxiv.org/abs/2205.05638) only rescaling vectors. [Frankle et al. (2021)](https://arxiv.org/abs/2003.00152) went further and trained *only* BatchNorm gains and offsets on top of random features, getting surprisingly far --- the random-DHEN experiment is its recsys cousin.
- **Gradient-free optimization**: [Evolution strategies](https://arxiv.org/abs/1703.03864) and forward-only fine-tuning like [MeZO](https://arxiv.org/abs/2305.17333). Pinterest's search step is ES in a subspace an agent picked.
- **Interpretability**: Reading weights is the [circuits](https://distill.pub/2020/circuits/zoom-in/) agenda, and writing them by hand is what [Tracr](https://arxiv.org/abs/2301.05062) does when it compiles programs into Transformer weights. A month before the MIT post, [Weight Oracles](https://arxiv.org/abs/2610.07334) trained LLMs to read weights and found the bottleneck isn't access to the weights but composing many steps of computation in one go.

So the edits aren't new. What's new is the *operator*: a coding agent that can pull from all of these toolboxes, write its own evaluation harness, and run thousands of hypotheses for a fraction of one fine-tune.

## Where I'd Try It Next

- **A post-training "lint" pass for recommenders**: After every fine-tune, have an agent scan norms, offsets, and branch strengths for the kind of imbalance Pinterest found. It's cheap, and the worst case is finding nothing.
- **Steering toward business goals**: Fresh content, shoppable items, a new surface. If one scalar on a head bias can move fresh share from 2% to 70%, that's a far cheaper experiment than retraining {{< sidenote "(or re-indexing)" >}}My inference: since only the query tower changes, the item index should be reusable. The paper doesn't spell this out.{{< /sidenote >}}.
- **Re-blending objectives**: Interpolating multi-task heads to hit a different engagement mix without touching the encoders.
- **Debugging training itself**: In PinRec, weight inspection turned up biases excluded from weight decay and late updates too small for bfloat16 to represent. That's a training bug report, written by reading weights.
- **Search-space design**: Let the agent propose *which* few thousand parameters to tune, then hand them to whatever optimizer you like, gradients included.
- **Behavior patches for LLMs**: Loops, refusals, verbosity --- wherever a steering vector does the job. Just benchmark against the decoding-flag fix first.

## How Not to Do It

- **Don't trust the reading; trust the evaluator**: An LLM's story about what a weight does is a hypothesis until a metric agrees.
- **Don't skip the boring baselines**: Decoding settings, a steering vector, a fine-tune, random edits of the same size. If one of them matches your edit, you've learned what the edit really is.
- **Don't start from a broken baseline**: A model that loops 93% of the time makes anything look good.
- **Don't let the agent grade its own homework**: One of Pinterest's diagnostic edits collapsed the item embeddings and *raised* recall@10 from 0.626 to 0.639 by exploiting ties, until tie-breaking was made pessimistic.
- **Don't stack edits blindly**: Composing two good edits directly dropped the gain from 14.1 to 10.2 points; they had to be re-searched together.
- **Don't expect edits to travel**: What helped the two-tower hurt PinRec, and edits need re-validation after every new checkpoint or data change.
- **Don't ask an edit to teach**: Gemma didn't get better at math, and no amount of LayerNorm surgery will give a retriever features it never learned.

Back to Vision. The AIs in his head don't make him someone else; they keep him running and rebalance what's already there. That's about where LLM weight editing stands today: less black magic, more a very fast maintenance crew --- and for a production recommender, a good maintenance crew is nothing to sneeze at.

# References

1. MIT's original post 👉 [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (2026) by Takehi et al., *MIT CSAIL*.
2. Pinterest's paper 👉 [*Weight Coding: Evolving Web-Scale Recommenders through Direct Weight Edits with LLM Agents*](https://arxiv.org/abs/2611.29613) (2026) by Hou et al., *arXiv*.
3. The "it's misleading" critique 👉 [*The "Astra can read and write weights to improve Qwen" post is misleading*](https://honnibal.dev/blog/astra-read-write-misleading) (2026) by Honnibal, blogpost.
4. The "not superhuman" critique 👉 [*LLMs are not superhuman at reading and writing neural network weights*](https://www.seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights/) (2026) by Goedecke, blogpost.
5. The activation-steering reading 👉 [*A closer look at "Sparks of Weight-Space Programming"*](https://www.lesswrong.com/posts/PD8Hmzro4N3piJSMP/a-closer-look-at-sparks-of-weight-space-programming) (2026) by Wang et al., *LessWrong*.
6. The weight-reading audit 👉 [*Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids?*](https://arxiv.org/abs/2611.08070) (2026) by Ahmed, *arXiv*.
7. The replication with the temperature comparison 👉 [*Same Fix, Different Weights*](https://arxiv.org/abs/2611.20953) (2026) by Kundu, *arXiv*.
8. The steering-vector comparison 👉 [*Can a Linear Program Do Weight-Space Programming?*](https://nathan.rs/posts/weight-space-lp/) (2026), blogpost.
9. The thinking-off result 👉 [*Weight-Space Programming with Large Language Models: A Survey*](https://www.preprints.org/manuscript/202611.2644) (2026) by Türkoğlu, *Preprints.org*.