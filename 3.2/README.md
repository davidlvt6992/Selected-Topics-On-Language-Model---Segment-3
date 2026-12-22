# Lab 3-2: Direct preference optimization

## Goal

After your successful application of SFT to post-train a model to be a basic assistant, a client came to you with a request. 
They want a model that auto-generates IMDb-style reviews, so they can unleash it as a bot to promote the movies they like on movie review websites (don't be surprised if you get banned for doing this at home).
Another research engineer gave them a model that was SFT-ed to generate IMDb-style reviews, but they found that it gives balanced reviews, while they want most reviews to be positive. 

That's where you come in: you're going to make the model more positive using a relatively simple **off-policy** method called Direct Preference Optimization (DPO).

Before class you should read the [RLHF paper](https://arxiv.org/abs/2203.02155) and the [DPO paper](https://arxiv.org/abs/2305.18290) - just until the method definition is enough.
Alternatively, for a more direct understanding of DPO, we recommend [this blog post](https://www.tylerromero.com/posts/2024-04-dpo/).
We'll get more into to the difference between off-policy and on-policy training methods in the next labs.

In this lab you will be given the model SFT-ed on IMDb-style reviews, and a dataset of preference pairs (the start of a review, paired with a more positive ("chosen") and a less positive ("rejected") continuation).
By the end of the lab you will have implemented the DPO loss and training step, trained the model with DPO, and measured how much more positive it became.

**Note** on terminology: in this lab we mainly use LM terminology (model, reference model, generation) rather than RL terminology (policy, reference policy, rollout), but you will see the RL terms sometimes (in other labs / in papers). You should be comfortable with both. Most concepts have a parallel in the other terminology (model == policy, completion / generation == rollout, etc).

## Setup

This lab includes the following files:

- `README.md` — this file, containing instructions and questions.
- `lab-3-2-dpo.py` — the lab. Edit the code in this file.
- `test_3_2.py` — basic tests for your implementations.
- `lab-3-2-smollm-imdb-sentiment-sft/` — the SFT model you start from (a LoRA adapter for `SmolLM2-135M`, fine-tuned to continue IMDb reviews).
- `lab-3-2-imdb-sentiment-data/smollm_preference_pairs.jsonl` — training dataset of preference pairs. Each entry is a potential review prefix (prefixes are not unique), paired with two completions: a positive one ("chosen") and a more negative one ("rejected"). "Chosen" and "rejected" are often the terms used in DPO. Each record also holds an external sentiment classifier's probability for positive sentiment for both completions. This lab splits the pairs by the prefix, to avoid train-test contamination: 96 prefixes for training and 32 prefixes for evaluation.
- `lab-3-2-imdb-sentiment-data/eval_prompts.jsonl` — review prefixes with no completions. Used for evaluation.

As usual, the tests are basic and non-comprehensive, and grading uses unseen tests.
As in lab 3-1, run this lab on a GPU.

## TODOs

The code TODOs are marked `# TODO COMPLETE (N)` in `lab-3-2-dpo.py`. Each one is specified by the docstring of the function it sits in. Do them in order.

### The DPO objective

DPO trains on **preference pairs**. Each pair holds a prompt $x$, a **chosen** completion $y_w$ and a **rejected** completion $y_l$. 
DPO keeps two models: the **model** $\pi_\theta$ that you train, and a frozen copy of the starting SFT model, the **reference** $\pi_{\text{ref}}$. 
For one pair, DPO computes how much more the model prefers the chosen completion over the rejected one than the reference does. 
Call this value the **DPO logit** $z$:

$$
z = \beta \left[ \left( \log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x) \right) - \left( \log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x) \right) \right]
$$

The DPO loss of the pair is

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma(z)
$$

where $\sigma$ is the sigmoid function and $\beta > 0$ controls how far the model can move from the reference. 
This is equation 7 of the DPO paper. 
The loss is low when $z$ is large, so the model learns to raise the chosen completion relative to the rejected one, compared to the reference. 
The reference term keeps the model close to the SFT model, so it still writes reviews.

Now let's start building this objective from the bottom up.

### TODO 1: Scoring a completion

Every term in $z$ is the log-probability that a model assigns to a whole completion $y$, given the prompt. 
Formally, a completion $y = (y_1, \dots, y_m)$ has the log-probability

$$
\log \pi(y \mid x) = \sum_{t=1}^{m} \log p\left(y_t \mid x, y_{<t}\right)
$$

Implement `completion_logprob`. It receives a model, a batch of `input_ids` and the matching `labels`, both of shape (batch, seq_len). 
As in lab 3-1, the labels hold `IGNORE_INDEX` at every non-target position. 
The function returns a (batch,) tensor with the computed logprob for each sequence.

Test your implementation:
```
python test_3_2.py 1
```

### TODO 2: The DPO logit

Implement `dpo_logit`. 
It receives four (batch,)-shaped tensors (the log-probabilities of the chosen and the rejected completions under the model and under the reference) and `beta`; and should return the (batch,) tensor of DPO logits $z$ (from the equation above).

Test your implementation:
```
python test_3_2.py 2
```

### TODO 3: The DPO loss

Implement `dpo_loss`. It receives the (batch,)-shaped DPO logits from the previous step and returns a scalar tensor: the mean of $-\log \sigma(z)$ over the batch.

* Hint: For a very negative $z$, $\sigma(z)$ rounds to 0 and its log becomes `-inf`. You should handle this case.

Test your implementation:
```
python test_3_2.py 3
```

### TODO 4: Loading the model and the reference

DPO uses two copies of the SFT model (a trained model and a frozen reference model). Both copies start from the same base model with the SFT-ed LoRA adapter on top of it (that's provided to you).

Implement `load_sft_models`. It returns `(model, reference, tokenizer)`:

- `model` — the SFT model on `config.device`. Only its adapter weights are trainable.
- `reference` — a separate copy of the SFT model on `config.device`. All its parameters are frozen.
- `tokenizer` — the tokenizer of `config.model_name`.

* Hint: The adapter was saved with `peft`. Read about [`PeftModel.from_pretrained`](https://huggingface.co/docs/peft/package_reference/peft_model).

```
python test_3_2.py 4
```

### TODO 5: Tokenizing preference pairs

Let's take a step back and go back to tokenization.
To score a completion, you need its answer tokens (after the prompt's tokens), and labels that mark which positions belong to the completion.

`tokenize_completion` does exactly this. Implement it.
The function receives the tokenizer, a prompt and a completion, and returns `input_ids` (the prompt tokens followed by the completion tokens) and `labels` (`IGNORE_INDEX` at every prompt position, the token id at every completion position). 

**Note**: You must tokenize the prompt and the completion separately, without special tokens. Why? Because if you join the two strings and tokenize the result, the tokenizer can merge tokens across the boundary. The example in the docstring shows such a merge.

Then fill in the `chosen = ...` and `rejected = ...` lines in `tokenize_dpo_example` with calls to `tokenize_completion`.

```
python test_3_2.py 5
```

### TODO 6: Evaluating the SFT model

Now, before we get on to training with DPO, let's measure how positive the SFT model already is (we'll compare against these metrics later).

Read `evaluate_pairwise_preferences` and `evaluate_generated_sentiment` to understand the two evaluations.

- `evaluate_pairwise_preferences` runs on the held-out preference pairs. It measures the fraction of pairs in which the model gives the chosen completion over the rejected one, and the average difference between the logprobs of the chosen and the rejected completions.
- `evaluate_generated_sentiment` samples a continuation for each review prefix in `eval_prompts.jsonl` and scores it with an **external** sentiment classifier. It reports the classifier's average probability that a review is positive and the fraction of reviews that the classifier calls positive. DPO training does not use this classifier directly (in theory, such a classifier can also serve as a reward model, but that's for another time).

Run stage 0 of the lab script. It loads both models with your `load_sft_models`, tokenizes the training pairs and runs the two evaluations on the SFT model. Keep its output. You will compare against it after training:

```
python lab-3-2-dpo.py --stage-0
```

### TODO 7: One DPO training step

Now you will connect TODOs 1–3 into one DPO update. Implement `dpo_train_step`. It receives the model, the reference, one batch of tokenized preference pairs (as built by `make_dataset` and `make_loader`), the optimizer and the config. 
The given `train_dpo` function calls it once per step.
The implementation is similar to other training step functions you implemented, except the loss comes from your `dpo_loss` function.

* Hint: The reference never trains. Compute its log-probabilities without building a computation graph and without computing gradients (`with torch.no_grad():`), to save memory and time.

Test your implementation:

```
python test_3_2.py 7
```

### TODO 8: Diagnosing DPO

One last step before writing the actual training loop: before you train with DPO, you need some form of evaluation.
During training, you will want to see which pairs DPO pushes on the hardest. 
The gradient of the DPO loss for one pair is scaled by the weight $\sigma(-z)$. When the model already prefers the chosen completion much more than the reference does ($z$ is large), the weight is close to 0 and the pair barely changes the model. 
When the model prefers the rejected completion ($z$ is negative), the weight is close to 1. 
Section 4 of the DPO paper ("What does the DPO update do?") explains this.

The given `show_dpo_diagnostics` prints the pairs with the largest, the near-zero and the smallest $z$, at the start of training, during training and at the end. It calls `score_pair` on each pair.

Implement `score_pair`. It receives the model, the reference, one untokenized preference pair (`{"prompt", "chosen", "rejected"}`), the tokenizer and the config. It returns the pair's DPO logit $z$ and its weight $\sigma(-z)$, both as Python floats. Reuse your `tokenize_dpo_example`, `completion_logprob` and `dpo_logit`.

* Hint: `tokenize_dpo_example` returns 1-D tensors, but `completion_logprob` expects a batch dimension.

```
python test_3_2.py 8
```

### TODO 9: Training with DPO

Finally, you are ready to train with DPO. 
Stage 1 prints the diagnostics before training, trains the model for `config.dpo_steps` steps, and prints the DPO loss and diagnostics every few steps:

```
python lab-3-2-dpo.py --stage-1
```

The dpo loss should go down during training, and $z$ of the diagnostic pairs should grow.

**Question:** Compare the stage 1 results with the stage 0 results. Which effect did DPO have on the pairwise metrics and on the sentiment of the generated reviews?

**Answer:** Accuracy barely moved (0.505 → 0.547), a few held-out pairs flipped from wrong to right. On the other hand, mean margin tripled (0.84 → 2.46), so we conclude that the change is mostly in how strongly it ranks pairs, not in how many it ranks correctly. The aggregates alone can't tell whether that comes from a few large margins or a broad shift. Generated sentiment on the other hand moved significantly (mean_positive_probability  0.61 → 0.94, positive_rate  0.61 → 0.94), showing that DPO really aligns the model to reviews  that are closer to what the classifier labels as 'positive'.

**Question:** At the end, stage 1 prints completions of the SFT model and of the DPO model for a few unseen review prefixes. Are the DPO completions still good reviews (fluent, coherent, on topic)? What changed compared to the SFT completions?

**Answer:** We don't see a significant change in fluency or coherence between SFT and DPO (they both aren't great, probably because of what you said in class, that the SFT wasn't very good so the model was off to a bad starting point). Having said that, we definitely see more positive sounding words being used (e.g "peace", "beautiful", "strong" , "loyal"). The topics of the sentences diverge as well, talking about different things.

**Question:** The same sentiment classifier created the preference labels (it decided which completion in each pair is chosen) and also evaluates the model after DPO. Does a higher sentiment score after DPO provide evidence that the model became more positive? Why / Why not?

**Answer:** Not necessarily. The classifier labeled the training pairs, so DPO is optimized toward its judgments, and is relient on how good the classifier is. If it holds any spurious correlations, DPO would be optimized for them as well.

## Lab debrief
**Question:** We're interested in any thoughts you have about this lab so that we can improve this lab for later years, and to inform later labs for this year. Please list any issues that arose or comments you have to improve the lab. Useful things to comment on include the following, but you're not restricted to these:
* Were the instructions clear?
* Was it clear (at least after you completed the lab) what the points of the exercises were?

**Answer:**

## Submission

Collect all the files in this directory into a **flat** zip file (**NO** internal directories) and submit it via Gradescope.

## Further reading

DPO often has problems. One of them is that it can decrease the likelihood of both the chosen and the rejected completions, which leads to a degenerate model. You can read more about it in [Razin et al.](https://arxiv.org/abs/2410.08847).
