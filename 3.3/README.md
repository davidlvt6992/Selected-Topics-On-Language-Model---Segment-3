# Lab 3-3: Online RL with GRPO

## Goal

Quite an aspiring master of post-training, you become.

Your tales of success are becoming well known, and your old buddy from the pre-training team comes by. He wants to try and apply your new mastery of post-training to one of their old evaluations (yes, he wants to train on an evaluation benchmark, that's apparently something they do over there...).
So this time, you're going back to one of the evaluations from the pre-training evaluations lab, and try to improve it! The benchmark we picked is GSM8K, a basic math benchmark that base and reasoning models have been evaluated on since their early days (back in ancient 2023).

The prompts follow the same protocol as the chain-of-thought GSM8K evaluation in lab 2-5. Each prompt starts with two fixed demonstrations from the GSM8K training set. It then gives the new question and starts the answer with the `Let's think step by step` prefix. The two demonstrations show the base model the answer format, so it already solves some questions correctly before training. A completion counts as correct only if the number after its last `####` equals the reference answer. If a completion has no `####` final answer, it counts as wrong. The "parse rate" that the script prints is the fraction of completions that have a `####` final answer.

This time, instead of evaluating a **pre-trained** model on GSM8K, you'll train the model specifically on GSM8K with an **on-policy RL algorithm**: Group Relative Policy Optimization (GRPO). As the name suggests, the main idea behind GRPO is to judge each sampled answer **relative** to the other answers that the model sampled for the same question (its **group**).

Before class you should read the GRPO paper ([DeepSeekMath](https://arxiv.org/abs/2402.03300), specifically section 4.1).

You should also read about the difference between on-policy methods (like GRPO) and off-policy methods (like DPO from lab 3-2) in [Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data](https://arxiv.org/abs/2404.14367), specifically sections 1 and 3.2.

In the lab, you will train a (relatively) small language model (Qwen3-0.6B; yes, we're considering 600 million parameters to be "small") with a LoRA adapter on its attention layers. You will see the strengths (and weaknesses) of on-policy training.

**Note:** training with GRPO is notoriously slow, because at each step you need to generate multiple on-policy samples and evaluate them. This means that the training itself will take time (even on a GPU). Don't try running this lab on a CPU, because it will probably finish only by 2028.

**Note** on terminology: as in lab 3-2, the code uses LM terminology (model, completion) rather than RL terminology (policy). 
We keep one RL term: a **rollout** is one completion that the model samples for some prompt.

## Setup

This lab includes the following files:

- `README.md` — this file, containing instructions and questions.
- `lab-3-3-grpo.py` — the lab. Edit the code in this file.
- `test_3_3.py` — basic tests for your implementations.

To run the tests and the lab:

```
python test_3_3.py 1        # check TODO 1
python test_3_3.py 1 2      # check TODO 1 and TODO 2
python test_3_3.py          # check everything
python lab-3-3-grpo.py
```

The runner accepts several TODO numbers at once. The tests run on a CPU in a few seconds. 
As usual, the tests are basic and non-comprehensive, and grading uses unseen tests.

The full run downloads GSM8K and `Qwen/Qwen3-0.6B-Base`, and runs 100 GRPO updates with a held-out evaluation every 10 updates. Run it on a GPU.

## TODOs

The code TODOs are marked `# TODO COMPLETE (N)` in `lab-3-3-grpo.py`. Each one is specified by the docstring of the function it sits in. Do them in order.

### TODO 1: Calculating advantages by hand

Before we actually get to implement GRPO in code, let's work out some manual calculations, to make sure you understand how it works.

GRPO samples a group of $G$ rollouts for every prompt and gives each rollout a reward $r_i$. The *advantage* of rollout $i$ measures how much better it did than its siblings in the group:

$$
A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + 10^{-4}}
$$

where $\text{std}$ is the population standard deviation.

Calculate the advantages of the example in the docstring of `manual_calculate_grpo_advantage` by hand (no code!). Fill in the numbers in `manual_advantages`, and test your solution:

```
python test_3_3.py 1
```

### TODO 2: Collecting rollouts

You're going to implement GRPO step by step: collect model rollouts, compute rewards, compute advantages, and make one advantage-weighted policy-gradient update. Let's start with the first step: collecting model rollouts.

Implement `sample_rollouts`. The first two lines are given. We use left padding to make every prompt in the batch end at the same position, so the generated tokens of all prompts start at the same index.
To implement the function you might want to read about [`model.generate`](https://huggingface.co/docs/transformers/main_classes/text_generation) and `torch.inference_mode` (we don't need gradients when sampling these completions).

```
python test_3_3.py 2
```

### TODO 3: Rewards

Next step: reward calculation. 
In our setup, the reward is pretty simple: 1 if a rollout got the correct final answer, and 0 otherwise.

Implement `compute_rewards`. Use the given `final_number_from_completion` to parse the final answer of each completion.

```
python test_3_3.py 3
```

**Question:** Each rollout gets a single reward for the whole completion. In pre-training, every next-token prediction gets its own training signal. What is a disadvantage of a single reward over an entire rollout, compared to a signal on every next-token prediction?

**Answer:**

A disadvantage of rewarding entire trajectories is that the policy is measured only on the end result, with no regard for the individual steps leading up to it. 
Every token in the rollout receives the same advantage, so the signal can't tell good steps from bad ones. It's entirely possible that most of a trajectory consists of desirable steps, but if the final answer is wrong the whole trajectory gets a reward of 0. From advantage calculation, this trajectory would get a negative advantage, meaning training pushes down the probability of all of its tokens, the good intermediate steps included. The reverse also happens: a rollout that reaches the right answer through flawed or lucky reasoning has all of its steps reinforced. And when every rollout in a group is wrong, which is common early in training with a base model, all advantages are 0 and that question provides no learning signal at all.

In our context, the model might show promising reasoning and then blunder in the final arithmetic. We would like it to learn from the correct intermediate steps, but with a single outcome reward those steps are penalized along with the mistake. In pre-training, by contrast, every next-token prediction gets its own targeted signal.

### TODO 4: Group-normalized advantages

As in other RL algorithms, the reward isn't directly used to optimize the model. First, it is normalized to *advantages*. In GRPO, the normalization is done within the prompt's group.

Implement `group_normalized_advantages` to compute the advantages out of the rollouts' rewards. Don't forget the epsilon in the denominator (when all the rollouts of a group get the same reward (all correct or all wrong), the standard deviation is 0, and without the epsilon the advantages would explode).

```
python test_3_3.py 4
```

### TODO 5: Scoring a completion

Next, the loss. For a batch of $P$ prompts $q_1, \dots, q_P$ with $G$ rollouts each, let $o_{j,i}$ be rollout $i$ of prompt $q_j$, $|o_{j,i}|$ its number of tokens, and $A_{j,i}$ its advantage. The loss we minimize is

$$
\mathcal{L}(\theta) = -\frac{1}{P G} \sum_{j=1}^{P} \sum_{i=1}^{G} A_{j,i} \cdot \frac{1}{|o_{j,i}|} \log \pi_\theta\left(o_{j,i} \mid q_j\right) = -\frac{1}{P G} \sum_{j=1}^{P} \sum_{i=1}^{G} A_{j,i} \cdot \frac{1}{|o_{j,i}|} \sum_{t=1}^{|o_{j,i}|} \log p_\theta\left(o_{j,i,t} \mid q_j, o_{j,i,<t}\right)
$$

This is a slight alteration of the original GRPO objective (equation 3 in the DeepSeekMath paper). The original objective multiplies the advantage by a probability ratio $\pi_\theta / \pi_{\theta_{old}}$ between the model being trained ($\pi_\theta$) and the model that sampled the rollouts ($\pi_{\theta_{old}}$), and clips that ratio. That is useful when the same rollouts are reused for several updates. We make exactly one update per batch of rollouts, so at the update the two models are the same, and the gradients are equal between both formulations.

The inner part of the loss, $\frac{1}{|o_{j,i}|} \sum_t \log p_\theta(\dots)$, is the mean log-probability of one completion. Implement `completion_mean_logprob` to compute it.

Some hints:
- Tokenize the prompt and the completion separately, then join the two lists of token ids. The model sampled the completion token by token after the prompt's tokens. If you join the two strings and tokenize the result, the tokenizer can merge tokens across the boundary, and you would get token which were never sampled. For example, the prompt `"Let's think step by step.\n"` ends with the token `".\n"` and the completion `"\nShe"` starts with the token `"\n"`. Tokenizing the joined string `"Let's think step by step.\n\nShe"` gives the single token `".\n\n"` instead.
- Read about [`torch.nn.functional.log_softmax`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html) and [`torch.gather`](https://pytorch.org/docs/stable/generated/torch.gather.html).

```
python test_3_3.py 5
```

### TODO 6: One GRPO training step

Finally, it's time to connect everything together and implement a GRPO training step.

Implement `grpo_train_step`, using your functions from TODOs 2–5. The definitions of `rollout_prompts` and `rollout_answers` are given. Fill in the `completions = ...`, `rewards, parsed = ...` and `advantages = ...` lines, then complete the loop by following the TODOs inside it. Everything outside the loop is given.

Briefly test your implementation:
```
python test_3_3.py 6
```

### TODO 7: Training with GRPO

Run the lab script to train the model with GRPO:

```
python lab-3-3-grpo.py
```

The script first evaluates the base model on 256 held-out GSM8K questions, then evaluates again every 10 updates. Make sure you see a decrease in loss over the first steps and a slight increase in evaluation accuracy.

While you wait for the training to finish (which can take some time), think about and answer the questions of TODO 8.

**Question:** Finally, report the held-out accuracy and parse rate before and after training. How much did GRPO improve the model?

**Answer:**

baseline: accuracy=41.0%; parse=82.4%

After GRPO: 49.6%; parse rate: 91.4%

Improvement of about 8.6% in accuracy and 9% in parse rate.

### TODO 8: Questions on GRPO

**Question:** Compare the GRPO you implemented to the original GRPO objective in the DeepSeekMath paper (equation 3). What are *all* the difference between the two setups? When could the parts from the original loss be helpful (beyond what was discussed above)?

**Answer:**

*Differences :*
1. No KL term. Equation 3 subtracts $\beta \, D_{KL}[\pi_\theta \| \pi_{ref}]$ for every token, keeping the current policy close to a reference policy (the SFT model in the paper). We have no reference policy at all.

2. No ratio to the old sampling policy and no clipping. Equation 3 weights every token by $\pi_\theta / \pi_{\theta_{old}}$ and clips that ratio to $[1-\epsilon, 1+\epsilon]$. That's the trade-off between "pure" online learning (sample -> 1 optimizer step -> sample again) and reusing batches (sample -> several optimizer steps, with the sampler policy as a reference point). Since we take exactly one step per batch, $\theta = \theta_{old}$ at the update, so the ratio equals 1 and its gradient $\frac{\pi_\theta}{\pi_{\theta_{old}}} \nabla \log \pi_\theta$ equals $\nabla \log \pi_\theta$. Our log-probability loss therefore gives the same gradient as equation 3 without clipping, but only for that single step. The two objectives are not the same function in general.

3. Equation 3 writes the advantage per token, $\hat{A}_{i,t}$, but only so it covers both supervision types in the paper. With outcome supervision (our case), $\hat{A}_{i,t} = (r_i - \text{mean}(r)) / \text{std}(r)$ for every token of the rollout. It's constant over $t$, so it can be pulled out of the sum over tokens, which gives exactly our $A_i \cdot \frac{1}{|o_i|} \sum_t \log p$. Only with process supervision (a reward per reasoning step) does the advantage differ between tokens: $\hat{A}_{i,t}$ is then the sum of the normalized rewards of the steps from token $t$ onward.

*Helpful:*
1. KL term: makes sure we don't drift too far from the reference policy, so the fine-tuned model doesn't lose its general capabilities. 

2. Ratio and clipping: besides letting us reuse a batch for several optimization steps (which is cheaper than "pure" online learning, where sampling is the expensive part), the ratio corrects for rollouts sampled by a slightly different or stale policy, for example an asynchronous sampler, or a separate inference engine whose probabilities differ slightly from the trainer's. Clipping acts as a trust region: a single rollout with a large advantage can't move the policy too far in one update, which stabilizes training.

3. Per-token advantages (process supervision): rewarding each reasoning step lets the advantage differ within a rollout, so correct intermediate steps of a rollout with a wrong final answer aren't penalized along with the mistake (same case in Question 3).

**Question:** Say you want to use the exact setup of this lab to train the model to implement code (e.g. Python functions). How would you do it? Which parts of your implementation would require changes?

**Answer:**

We would change the following : 

**Question:** Say you want to use the exact setup of this lab to train the model to implement code (e.g. Python functions). How would you do it? Which parts of your implementation would require changes?

**Answer:**
Most of the already implemented GRPO loop would stay the same. We'll replace GSM8K with coding problems that come with unit tests, and reward a rollout by running its code against those tests :

- `compute_rewards` : instead of parsing a final number and comparing it to the reference, extract the code block from each completion and run it against the problem's unit tests (in a sandbox, with a timeout). The reward is 1 if all the tests pass (or the fraction of tests passed), and `answers` become the unit tests instead of numbers.

In the given code, everything specific to GSM8K changes: the dataset (`load_gsm8k`, a coding dataset with tests), the prompt (`gsm8k_prompt`, demonstrations ending in a code block), the parsing (`final_number_from_completion`), `evaluate` (pass@k for all the tests) and a larger `max_new_tokens` since coding problems would generate way more tokens.


**Question:** The rewards you computed were very simple binary rewards. Name one advantage and one disadvantage of using binary rewards compared to continuous rewards.

**Answer:**

*Advantage:* 
simplicity and reliability. Either the answer is correct or it isn't, and that can be checked exactly against the reference. The reward is noise-free, uniform across all answers, and hard to game (there's no learned reward model to exploit), and it measures exactly what we care about.

*Disadvantage:*
 it's too coarse. It doesn't account for degrees of being "right" or "wrong", so we lose resolution. additionaly as discussed in previous sections, if every rollout of a question is wrong, all advantages are 0 and that question gives no learning signal, so hard questions teach nothing until the model solves one by chance. For math with one final number this may be acceptable. For code, a solution that passes 9 of 10 tests gets the same 0 as one that doesn't run, and other criteria we may care about (style, efficiency, simplicity) can't be expressed at all.

## Lab debrief
**Question:** We're interested in any thoughts you have about this lab so that we can improve this lab for later years, and to inform later labs for this year. Please list any issues that arose or comments you have to improve the lab. Useful things to comment on include the following, but you're not restricted to these:
* Was the lab too long or too short?
* Were the instructions clear?
* Was it clear (at least after you completed the lab) what the points of the exercises were?

**Answer:**

## Submission

Collect all the files in this directory into a **flat** zip file (**NO** internal directories) and submit it via Gradescope.

## Further reading

Rewards from verifiable outcomes (RLVR), a method that combines with GRPO to create the current State-of-the-art approach to training language models on code and math (or at least, it was SoTA when this lab was written...):
- [Tülu 3 (Lambert et al.)](https://arxiv.org/abs/2411.15124)
