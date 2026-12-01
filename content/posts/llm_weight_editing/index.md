---
title: "Direct Weight Editing by LLMs: Black Magic or the Future?"
date: 2026-11-30
math: true
categories: ["recommender systems", "large language models"]
toc: true
---

# Model-Led Model Evolution: Fiction or Reality?

In Marvel's [*VisionQuest*](https://en.wikipedia.org/wiki/VisionQuest), Vision carries five of Tony Stark's old AIs around in his mindspace --- J.A.R.V.I.S., F.R.I.D.A.Y., E.D.I.T.H., DUM-E, and U --- and calls upon them to repair damage, gain new abilities, and reason more deeply about his own mind than he could alone. Patching and enhancing one model with another sounds like black magic.

{{< figure src="https://cms.blavity.com/wp-content/uploads/2026/09/VisionQuest-2-1-scaled.jpg" width="800">}}

On November 2, a team from MIT CSAIL published a [blogpost](https://rikiyat.github.io/blog/weight-space-programming/) showing just that ability --- they handed GPT-6 Astra the weights of a small open model, Qwen3.5-0.8B, and asked it to make Qwen better at math without any training. Astra traced Qwen's tendency to think in circles down to two MLP layers, edited just 0.016% of Qwen's weights in those layers, and improved its MATH-500 score from 7.9% to 48.1%. The authors called this idea *Weight-Space Programming* and predicted that network weights will soon be natively optimized by LLMs that reason about them. The post soon made the rounds in the AI industry. The pushback came within a day.

<!--more-->

Nobody disputed the numbers, but many questioned the implications:

- **Source of insights**: Matthew Honnibal [pointed out](https://honnibal.dev/blog/astra-read-write-misleading) that the Qwen result wasn't weight reading. Without tools, Astra only read raw weights on toy networks with 17K to 172K parameters. On Qwen, it wrote Python to inspect and edit the weights, and ran the model on up to 50 batches of texts and practice problems to record activations and test candidate edits. So the headline result is code-driven agent work, not *insights* from the LLM itself.
- **Novelty**: Sean Goedecke [argued](https://www.seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights/) that the Qwen fix merely follows a recipe any competent researcher knows --- contrast activations on looping vs. non-looping text, then ablate the direction that separates those two cases. Mikhail Belkin's group [showed](https://www.lesswrong.com/posts/PD8Hmzro4N3piJSMP/a-closer-look-at-sparks-of-weight-space-programming) that the edit is mathematically a special case of activation steering, with the direction read off activations rather than weights.
- **Bug fix, not emergent ability**: Qwen3.5-0.8B's poor math scores likely come from a bug --- loops in its thinking mode. Simply turning off thinking yields gains similar to weight editing: in Belkin's runs (1,152 GSM8K and MATH problems), it raised the unedited model's accuracy from 12.3% to 53.3%, close to the 57.7% from Astra's edit. A [survey](https://www.preprints.org/manuscript/202611.2644) of 70 follow-up reports found the same in its own case study, where no-thinking mode recovers 94% of the gain without weight edits. So Astra most likely fixed a bug rather than giving the model an emergent ability. MIT's own Gemma run supports this: with no loops to remove, Gemma's MATH-500 only went from 6.8% to 7.7% at best.

Three weeks later, a team at Pinterest published a paper similar in spirit, where an Opus 5.5 agent directly edits the weights of a *production* two-tower retrieval model without retraining, improving held-out recall@10 by up to 15 points (+24% relative). In week-long A/B tests, that model lifted closeups from the edited retrieval source by 6.7%, and save-oriented variants lifted saves per user by 8.4% to 10.7%. For comparison, the authors say a typical launch only improves around one point. They call this approach [*Weight Coding*](https://arxiv.org/abs/2611.29613).

Taken at face value, the two results seem contradictory --- is letting an LLM directly edit model weights a fad, or a promising new direction? Why did Pinterest's edits hold up in online A/B tests when MIT's result was written off as hype? In this post, let's review what each paper did, how each measured its gains, and when this trick might be worth a try.

# A Closer Look at the MIT and Pinterest Work

## MIT: Weight-Space Programming on Another LLM

In the MIT blogpost, every experiment uses a single "programmer", GPT-6 Astra. The core idea, *Weight-Space Programming* (WSP), is quite bold --- that an LLM "treats a network's weights like a program written in a programming language", which it can read to understand what a network computes and edit to change that computation, without relying on an optimizer. The eight experiments come in three flavors:

- **Reading weights**: Given all 17,253 weights of a small PPO policy as plain text, Astra named the game it was trained on, for all four games it was tested on (Exp 1). It also worked out which shape a tiny diffusion model generates (Exp 2) and, from just the four middle blocks of a small Transformer, which language it was trained on and which heads do the copying (Exp 3, using Python for analysis but never running the model). Reading has limits, though: asked which of two Gemma 3 270M fine-tunes was the sycophant, Astra failed in all 4 attempts from weights alone and only got there once it could look at attention patterns (Exp 7).
- **Writing weights**: Given only the rules and source code of three MinAtar games, Astra wrote policy weights from scratch in one reply --- no data, no gradients, no rollouts. On Breakout, it scored 517.4 vs. 25.3 for PPO trained for 500M steps; on Seaquest and Asterix, it scored between PPO-100M and PPO-500M (Exp 5). With 50 forward passes of feedback, it wrote a 1.48M-parameter 9×9 Go network that beat a PPO baseline (Exp 6).
- **Fixing weights**: Shown one failed episode of a PPO policy that gets stuck while driving a car up a ramp, Astra explained the bug and edited 3.5% of the weights in one reply, taking success from 0 of 256 episodes to 1,024 of 1,024 (Exp 4). And then there's the MIT headline: Astra fixing Qwen's math scores (Exp 8).

In the Qwen experiment, Astra used Python to inspect and edit the model's weights, and a budget of 10, 25, or 50 {{< sidenote "forward passes" >}}One "forward pass" here is a whole batched run: the model answers up to 512 practice problems or reads up to 1,024 texts.{{< /sidenote >}} to run the model on its own texts and on practice problems from the GSM8K and MATH training sets, both to record activations and to test candidate edits. It noticed that the base model loops in thinking mode (85 of its first 96 practice answers ran into the 32,768-token limit), traced the loops to one direction written by the MLPs in layers 15 and 19, and subtracted that direction from 64 output columns in each layer, changing 131,072 weights (0.016% of Qwen3.5-0.8B's weights). The base and edited models were then tested under the same decoding settings (thinking on, temperature 0.6, 32,768-token cap) on benchmarks Astra never saw. Without any retraining, Qwen3.5-0.8B's math scores jumped substantially:

| Qwen3.5-0.8B | MATH-500 | GSM8K | IFEval | Hit token limit |
| :---- | :---- | :---- | :---- | :---- |
| Base | 7.9% | 13.8% | 21.0% | 93.0% |
| Edited, 10 passes | 12.3% | 25.7% | 49.0% | 87.2% |
| Edited, 25 passes | 14.1% | 25.1% | 39.9% | 86.4% |
| Edited, 50 passes | 48.1% | 67.1% | 62.3% | 33.1% |

The math gains depend heavily on removing the loops. With 10 or 25 passes, 86–87% of answers still hit the token limit and MATH-500 only creeps from 7.9% to 12–14%; only at 50 passes do most loops go away, and the score takes off. The authors' own negative result tells the same story: on Gemma 3 270M, which rarely loops, no edit moved MATH-500 by more than a point. So Astra's edit seems to have removed a bug in a small Qwen model rather than added a new ability.

Follow-up work has shed more light on these findings:

- **The edit acts as a steering vector**: The edit is rank-1 in each layer, so all it does is push the residual stream along one direction at every token, $x \leftarrow x + Wh + (v^\top h) u$. In [one write-up](https://nathan.rs/posts/weight-space-lp/), a constant steering vector at the same two layers, with no weight edit at all, scores 50.8 on MATH-500 vs. 50.0 for Astra's edit.
- **Decoding settings matter**: In [Kundu's replication](https://arxiv.org/abs/2611.20953), the *unedited* model scores 7.8% on MATH-500 at temperature 0.6 (MIT's setting) but 19.6% at 1.0 (the model card's general setting for thinking mode). An edit that only rescales the final norm, which acts like a temperature change, already gets to 20.9–22.1%.
- **Turning thinking off removes more loops than the edit**: In [Belkin's runs](https://www.lesswrong.com/posts/PD8Hmzro4N3piJSMP/a-closer-look-at-sparks-of-weight-space-programming), the unedited model's loop rate is 87.0% with thinking on and 4.5% with thinking off, vs. 29.5% with Astra's edit.
- **"Reading" may be shallower than it sounds**: An [audit](https://arxiv.org/abs/2611.08070) of zero-shot weight reading by a different LLM, Claude Opus 5.5, on small CNNs found it's better described as "local arithmetic plus dataset priors" than as tracing a computation through the network.

## Pinterest: Weight Coding on Prod Retrieval Models

The Pinterest paper makes a much humbler claim: you can keep *evolving* a production recommender after training by having an agent propose weight edits and letting an evaluator decide which ones stay.

**The setup**: The agent is Opus 5.5 (with Max thinking) in a sandboxed shell, with access to production code, the training platform, and model artifacts. Engineers set the goals and approve what ships. The main target is the 147M-parameter two-tower retriever for Image Search. On the query side, 35 tokens (user, query Pin, context) go through a two-layer [DHEN](https://arxiv.org/abs/2203.11014), where each layer sums a couple of interaction branches (attention, MLP, [MaskNet](https://arxiv.org/abs/2102.07619)) with a shortcut and applies LayerNorm. A final MLP then produces three L2-normalized output heads. Query and Pin embeddings are scored by cosine similarity.

{{< figure src="https://www.dropbox.com/scl/fi/iw8lh98jzbip40fj2ojvk/Screenshot-2026-11-30-at-12.43.06-PM.png?rlkey=12mi3bwuq9xh3eazfenbdqonb&st=om3edud1&raw=1" caption="Pinterest's Image Search two-tower retriever (a) and the five kinds of edit sites in the query tower's DHEN (b): LayerNorm gains, offsets, branch outputs, the token-mixing shortcut, and the steerable head bias." width="1800">}}

**The agentic loop**: scan 👉 filter 👉 edit or search 👉 validate.

1. **Scan**: Try simple edit primitives (rescale, reset, remove, compress, interpolate, steer) on one module group at a time, for a total of 1,258 edits across 130 module groups in the first pass.
2. **Filter**: Drop any edit whose effect flips sign on a separate filter day.
3. **Edit or search**: When the agent has a hypothesis about *where* to edit but not *what value* to use, it launches an evolution strategy to search a few thousand scalars for the best values.
4. **Validate**: Score the survivors on held-out days that "never guide iteration", then let engineers decide what goes to A/B.

What makes the loop affordable is an edit-evaluate engine that the agent built for itself: run the production model once on the eval data, cache embeddings and intermediate outputs, and then for each candidate, rewrite parameters in GPU memory and recompute only what sits downstream. Forward passes only. In total, the agent scored 2,000+ edit configs and about 190,000 search candidates, and the best model cost roughly 1/4 of the GPU hours of a regular fine-tune.

**What got edited**: The scan covers both towers, but the edits that pay off cluster in the query tower's DHEN and its output heads. None of the edits the paper builds on touch the encoders or the item tower.

{{< figure src="https://www.dropbox.com/scl/fi/3mcgj3imh4337v3ohmil7/Screenshot-2026-11-30-at-2.54.01-PM.png?rlkey=d0j3oos8bsps0zm48kn11kjii&st=ynoduxyp&raw=1" caption="The six kinds of edit sites in Pinterest's Image Search retrieval model." width="1800">}}

| Edit site | What it changes | Example edit |
|---|---|---|
| **LayerNorm gain** | How loud a layer's output is next to what gets added after it (later branches, shared offsets) | Reset L0's gain to 1 (trained value ≈0.36): last-day *training* loss drops from 1.300 to 1.015 |
| **LayerNorm offset** | A vector added to every query alike, which can pull retrieval toward hub Pins | Reset L1's offset together with L0's gain: just 128 values, +10.1 points of recall@10 |
| **Branch output projection** | The on/off switch of a learned interaction branch (attention, MLP, MaskNet) | Zero all four, leaving only token mixing and LayerNorms: +6.1 points, so the trained branches were costing this metric |
| **Token-mixing matrices** | How much each query-side token counts, e.g., L0's shortcut mixes 35 tokens into 16 | Search all 2,064 values in the five matrices: +13.7 points, with token shares spread more evenly |
| **Head bias** | A vector shared by the three output heads; shifting it tilts every query the same way | Add the direction from the non-fresh to the fresh mean Pin embedding: one scalar moves the fresh share of the top 10 between 2% and 70% |
| **Head weights** | The retrieval head's own projection | Mix in 20% of another trained head's weights (one piece of a +8.8-point edit) |

{{< figure src="https://www.dropbox.com/scl/fi/tmt1ps0jstnuzvskyk2b3/Screenshot-2026-11-30-at-12.43.20-PM.png?rlkey=t57m57il5o80au867jhkpeccy&st=6amw1u5a&raw=1" caption="One edit at a time: most of the 1,258 single edits do nothing or hurt (a), but turning LayerNorm gains up (b), turning branches and the shared offset down (c), and spreading out token shares (d) all lift recall@10." width="1800">}}

The wildest experiment: re-initialize the entire 13.6M-parameter DHEN *at random*, search only 2,448 mixing and LayerNorm values, and the model still beats production by 9.8 points. This result suggests that the retrieval model's knowledge mainly sits in the encoders, the output head, and the item index --- the query token representations, the final MLP, and the Pin embeddings were already good. The edits mainly change how the encoders' outputs are combined: the mixing matrices set how much each token counts, and the LayerNorm values set how much each path (shortcut vs. branches) counts.

Offline gains are measured by recall@10 against a fixed corpus. The agent iterates on a dev day, weeds out unstable edits on separate filter days, and evaluates the survivors on held-out days. The best combo of edits resulted in a ~15-point recall@10 gain. In online A/B tests, closeup lifts across the six all-engagement arms tracked their offline recall gains with a Pearson correlation of 0.97. Three save-oriented arms raised saves per user from the edited source by 8.4% to 10.7%.

Some caveats about this paper:

- **Was the agent necessary?** There's no control with random edits or plain evolution strategies for parameter search. The paper compares GPU hours against fine-tuning, but not recall@10.
- **Online gains come with trade-offs**: The save-oriented arms lost 14.6% to 24.9% of long clicks. Five of the six all-engagement arms came in below production on saves (by up to 3.9%), and three on fresh share (by up to 12.3%). It's no free lunch.
- **Edits are fragile**: 23% of edits that moved dev-day recall@10 by more than a point flipped sign on another day, and the searched edits regressed by 4.5 points on average from dev to held-out days, even though they still beat production there.
- **Edits don't transfer from one model to another**: The same recipe only yields +2.31 pp unordered recall@1 on [PinRec](https://arxiv.org/abs/2504.10507), Pinterest's generative retriever, and only a +0.53% utility NDCG gain on a 1.37B-parameter ranking model. The LayerNorm gain reset that helped the two-tower retrieval model *hurts* both.

# What Makes Pinterest's Weight Coding Effective

On paper, the efforts from MIT and Pinterest look alike: an LLM agent, a smaller trained model, and no gradient steps to retrain the latter. The differences lie in who decides what, and who checks the result.

|   | MIT: Weight-Space Programming | Pinterest: Weight Coding |
| :---- | :---- | :---- |
| **Claim** | A capability: LLMs can read and write weights | A method: evolve a production model through weight edits that an evaluator scores |
| **Target** | Qwen3.5-0.8B in thinking mode, where 93% of answers never finish | The 147M-parameter two-tower retriever already serving Image Search |
| **What gets edited** | One direction in the MLP outputs of two layers (131,072 weights) | "How much" knobs: LayerNorm gains and offsets, token-mixing matrices, branch projections, head bias |
| **Who decides** | The LLM picks both the site and the values | The LLM proposes sites; an evaluator keeps or drops each edit, and an evolution strategy searches the values |
| **Feedback** | 10 to 50 forward-pass batches | 2,000+ edit configs and ~190,000 search candidates on a cached engine |
| **Validation** | Benchmarks Astra never saw; no steering or fine-tuning baseline | Filter days, held-out days, then week-long A/B tests |

Here's what I think makes Pinterest's approach work:

- **The LLM proposes, the evaluator disposes**: In MIT's Qwen experiment, the LLM agent picks both *where* to edit and *what values* to write, with at most 50 rounds of feedback. That only works if it truly understands the weights, which is exactly the claim the critics took apart. Pinterest simplifies the asks: the agent proposes a site, and an evolution strategy searches a few thousand scalars for values that maximize recall. Even if an LLM agent that supposedly "understands weights" can pick good single edits, it's often the case that two good edits can't be stacked --- in one case, the Pinterest team found that applying one good edit on top of another reduced the gain from 14.1 to 10.2 points. It's more effective to re-search good combinations together. The agent's contribution is decent hunches about where to look.
- **Evaluation is nearly free and hard to fool**: The agent's hunches are only useful if you can test thousands of them. Retrieval makes that cheap: run the model once, cache everything upstream of an edit, then each candidate edit can be evaluated in an instant. The agent built this eval engine itself, and a full loop takes only 8.6 GPU hours. Cheap isn't enough, though: a diagnostic edit that collapsed the item embeddings *increased* recall@10 from 0.626 to 0.639 by exploiting ties, until tie-breaking was made pessimistic. Separate days for iterating, filtering, and reporting, plus an A/B test at the end, are what make the +15 point gain believable.
- **The knobs mean something**: Pinterest's retrieval model scores by cosine similarity, so only the *direction* of the query embedding matters. The edits that pay off either re-weight signals the model has already computed (LayerNorm gains, token mixing, branch projections) or shift every query by the same vector (LayerNorm offsets, the head bias). Such parameters are few enough for a dumb search, and each maps to concepts RecSys folks reason about daily: for instance, a shared LayerNorm offset is an item's prior (think popularity bias and [logit adjustment](https://arxiv.org/abs/2007.07314)), mixing weights decide how much the model listens to each input feature, and a head bias shift works like the score boost we'd normally add for fresh or shoppable items. By contrast, Astra's Qwen edit is a direction shift that nobody can interpret as "looping less."
- **Retrieval is forgiving, generation isn't**: Top-k retrieval is quite forgiving: one forward pass ranks all candidates and nudging a knob moves recall only a little, which creates a smooth landscape to search over. A language model feeds each sampled token back in, so small errors compound, and the response to an edit moves sharply: Astra's 10- and 25-pass edits barely dented the loops, while the 50-pass edit removed most of them. Pinterest even has an {{< sidenote "accidental control" >}}Not a clean one: PinRec differs from the two-tower model in architecture, training, and metric.{{< /sidenote >}}: on PinRec, its generative retriever, the same kind of LayerNorm gain reset *cost* 8.8 points of recall@10.
- **There was slack to recover**: Pinterest's +15 point gain didn't come from new knowledge. Training had left many model parameters in a bad spot: LayerNorm gains shrunk to a third or less of their initial value, branches that were net-negative for recall, and a gain reset that lowers even the *training* loss. The authors conjecture that a single training schedule can leave these balances poorly set. I'd add that the model is trained on a sampled-softmax surrogate but judged on recall@10, a metric that a black-box search gets to optimize directly. So this is the same limit MIT ran into: both edits fix a bug rather than teach something new. Pinterest just found a bug in a model that was already shipped.

When is an LLM weight edit worth trying? When there's "slack" in model parameters such as LayerNorm gains and token-mixing weights, when eval is cheap and hard to fool, and when the goal is to unlock what a model already knows rather than to teach it something new.

# Where to Take LLM Weight Editing Next

Editing weights without retraining is not a new idea. Researchers have [removed one direction](https://arxiv.org/abs/2406.11717) from an LLM's weights to stop it from refusing requests, [averaged the weights](https://arxiv.org/abs/2203.05482) of several fine-tuned models into a better one, [trained only the BatchNorm parameters](https://arxiv.org/abs/2003.00152) of an otherwise random network to decent accuracy, and optimized models by trial and error with [evolution strategies](https://arxiv.org/abs/1703.03864) instead of gradients. What's new is the *operator* --- a coding agent that pulls from all these toolboxes, builds its own evaluation harness, and tests thousands of hypotheses for a fraction of fine-tuning costs. Here's where I'd point it next:


- **Treat the scan as a diagnosis, not just a cure**: If resetting 128 values beats your fine-tuning, your fine-tuning may have a bug; if zeroing four interaction branches *boosts* recall, the architecture may be carrying dead weights. The best outcome of an edit isn't a patched checkpoint, but a fixed training recipe or a smaller model. In PinRec, weight inspection already exposed biases excluded from weight decay and late updates too small for bfloat16 to represent --- a training bug report was written by reading weights.
- **Let the agent pick the subspace, then bring any optimizer**: The agent's job is to find *which* few thousand parameters matter. Nothing says their values must come from an evolution strategy --- the paper never tries gradients on the same values. Hand that parameter list to backprop, and you get a PEFT method whose trainable subspace is discovered per model instead of fixed by convention, like in LoRA or BitFit. Re-fitting 2,000 values on yesterday's logs could become a quick step after every checkpoint refresh, or a way to adapt to a new surface with little data.
- **Optimize the metric you actually care about**: A forward-only search doesn't need a differentiable loss, so it can directly optimize what we care about: recall@k, a freshness quota, or guardrails on other engagement types. Pinterest tried this with its save-oriented arms. It re-ran the search over the same 2,128 values, but scored candidates on save recall and penalized drops in clicks, long clicks, and products. Without retraining, the same checkpoint turned into a model that favors saves. Online, those arms did raise saves but still lost long clicks, so the guardrails need work. I'd love to see the whole Pareto front traced this way, one search per trade-off, with A/B tests picking the point.
- **Steering as a serving-time dial**: If a scalar on the head bias moves the fresh share of top 10 Pins anywhere between 2% and 70%, we can treat it as a "dial." Since the edit lives in the query tower, the {{< sidenote "item index stays put" >}}My inference: since only the query tower changes, the item index should be reusable. The paper doesn't spell this out.{{< /sidenote >}}, so the dial could in principle be set per surface, per market, or even per request --- more fresh Pins for a trending query, more products for a shopping session. Every dial needs its own guardrails, though: the strongest product steer also raised the share of top 1% popular Pins from 0.10 to 0.42.
- **Hotfixes for oncall**: When a feature pipeline breaks and a signal goes stale, the usual options are a rollback or an emergency retrain. But if token-mixing weights decide how much each input counts, an agent could search for an edit to route around the broken input, and one end-to-end iteration on the two-tower model takes under two hours. A patch you can ship in an afternoon and revert the next day would be a new tool for oncall.

Whatever you try, the house rules stay the same: trust the evaluator's read rather than the LLM's "insights" about a weight, run the boring baselines first (a decoding change, a steering vector, a small fine-tune), and don't ask an edit to teach --- Gemma didn't get better at math.

The AIs in Vision's mindspace don't turn him into someone else; they keep him running and rebalance what's already in there. That's what LLM weight editing is today: less black magic, more a maintenance crew that finds the best and cuts the slack in a trained model.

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