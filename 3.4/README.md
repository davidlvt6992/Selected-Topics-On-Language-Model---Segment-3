# Lab 3-4: Evaluating post-trained models

## Goal

You've post-trained models with SFT, DPO and GRPO. Now, time to ask an uncomfortable question: does post-training actually help?

So far, every evaluation in this course gave the model one attempt to answer each question: one greedy/sampled completion leading to a single parsed answer. 
Now, you're going to explore how sampling many different solutions to a single question can help, how it is used in evaluation, and how a seemingly-innocent choice like "how many answers to sample" can make an LM seem better than another LM.

In the first part of this lab, you will take a small RL-trained model (trained with GRPO on math problems) and compare greedy decoding with sampling and majority voting on GSM8K. 
In the second part, you will compare a 7B *base* model with its *RL-trained* version on a harder math benchmark ([Minerva](https://arxiv.org/abs/2206.14858)), and see how the number of samples per question affects evaluation.

Before class, read the following materials:
- Majority voting over sampled reasoning paths: [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171).
- Using the pass@k metric, and identifying it with an unbiased estimator: Section 2.1@[Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374).

## Setup

This lab includes the following files:

- `README.md` — this file, containing instructions and questions.
- `lab-3-4-post-training-evaluations.py` — the lab. Edit the code in this file.
- `test_3_4.py` — basic tests for your implementations.
- `minerva_7b_crossover_bundle.zip` — pre-computed Minerva Math rollouts of two 7B models and the grading code for them. DO NOT UNZIP IT.

The lab script has two parts, each with its own flag. 

```
python lab-3-4-post-training-evaluations.py --stage1   # GSM8K: greedy decoding, sampling and majority voting
python lab-3-4-post-training-evaluations.py --stage2   # Minerva Math: pass@K of a base model and an RL model
```

Note: **A GPU is required** for the first part. You should work either on a Google Colab notebook / on the Lambda cluster GPUs given to you / any other GPU setup you have and find comfortable to work with.

## TODOs

The code TODOs are marked `# TODO COMPLETE (N)` in `lab-3-4-post-training-evaluations.py`. Do them in order.

## Stage 1: Greedy decoding vs. sampling on GSM8K

In labs 2-5 and 3-3, you evaluated GSM8K with **greedy decoding**: at every step, the model completes its highest-probability next token (note that this does NOT mean the entire completion is the highest-probability completion. Think why not.).
Greedy decoding is deterministic, so the model gets exactly one completion per question.
This completion is often good because of its high probability, but it might fail: if the model makes a slip at some step (e.g. reading the input incorrectly), it makes the whole answer wrong, even if the model would solve the question correctly most of the times you let it sample.

With **sampling**, the model draws every next token from its predicted distribution over tokens, so every run likely gives a different solution. 
We call each such completion a **sample** (or a **rollout**). 

The strongest knob over sampling is the **temperature** $T > 0$, which controls how random the samples are (remember it from lab-1-2?). The model divides its logits $z$ by $T$ before the softmax, so the probability of token $i$ is

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

$T = 1$ samples from the model's own distribution. $T < 1$ makes the distribution sharper, and as $T \to 0$ sampling becomes greedy decoding. $T > 1$ makes the distribution flatter, so unlikely tokens get picked more often.

Once you have several samples for the same question, you need a rule that turns them into a score of how well the model did. 
In this stage, you will compare greedy decoding with sampling, and see how the score changes with the number of samples per question.

### TODO 1: Majority voting

You are given the function `generate_gsm8k` (similar to ones you previously used). Read it first to make sure you remember and understand every step in it.
This function generates `num_samples` completions per question: greedy completions if `temperature` is `None`, sampled completions otherwise. 
It stops each completion at its first final answer (`#### <number>`), parses that answer, and returns a dict that maps a question id to its list of `Completion` objects.

With $K$ samples per question, you can score a question in two ways:

- **maj@K** (majority voting, or **self-consistency**): return the most frequent answer among the $K$ samples, and check if it is correct. 
- **pass@K**: count the question as solved if *at least one* of the $K$ samples is correct.

When $K=1$, both metrics are identical and equal to the plain accuracy.

Start by implementing the `vote` function (which returns the most frequent parsed answer of a question's samples). Completions without a parsed answer don't count, and if there's a tie, the winner is the answer that appears first.

Test your implementation:
```
python test_3_4.py 1
```

### TODO 2: Scoring a sampling budget

For each question, you'll draw $K$ samples. This $K$ is called the **sampling budget**. 
More samples cost more compute but they give the vote more answers to choose from.
The script generates 4 samples per question one time, and then scores the first $K$ of them for $K = 1, 2, 4$ (to compare only the sampling budget on the same samples and reduce a confounder + save up sampling time).

To evaluate the different sampling budgets, implement `evaluate_sample_budget`. 
For a sampling budget $K$, it takes the first $K$ samples of every question, and returns a dict with the maj@K, the pass@K, the fraction of samples with a parsed answer, and the mean number of generated tokens per question. 

Test your implementation:
```
python test_3_4.py 2
```

Now, run the first part of the script:

```
python lab-3-4-post-training-evaluations.py --stage1
```

**Question:** Compare the greedy row with the sampling rows. Did sampling help over greedy decoding? Do you think this will always happen? Give a one-line hypothesis on why or why not.

**Answer:** The results are:
| Decoding | K | maj@K | pass@K |
| --- | --- | --- | --- |
| Greedy  | 1  | 50.0% | 50.0% |
| T=0.6, top-p=0.95 | 1 | 46.9% | 46.9% |
| T=0.6, top-p=0.95 | 2 | 46.9% | 56.2% |
| T=0.6, top-p=0.95 | 4 | 46.9% | 68.8% |

The answer depends on how we choose a final answer - in the majority vote scenario sampling doesn't help, in the pass@K it seems to help and improve performance. The pass@K scenario makes sense and we think that it would recur since sampling gives more chances of arriving at the right answer even if the greedy path produces a wrong answer. 
As for the maj@K path, the whole system depends on 3 variables (K, T and top-p) which can all vary the results by a lot (for example very high temperature will induce very noisy results and the majority would not say a lot, even to the point of K different answers), so can't say for sure.

### TODO 3: Sampling settings

The given run samples with temperature $T=0.6$ and top-p $0.95$. These two hyperparameters control how random the samples are:

- **Temperature** $T$, as defined in the stage 1 introduction. $T < 1$ makes the samples closer to greedy decoding. $T > 1$ makes them more random.
- **Top-p** (used in nucleus sampling, one of many possible sampling methods) keeps only the smallest set of most likely tokens whose total probability is at least $p$, renormalizes them to sum to $1$, and samples from that set. 
A low $p$ cuts off the long tail of unlikely tokens.

Higher randomness gives more *diverse* samples, so the chance that at least one of them is correct goes up. 
However, every single sample also gets worse, so the vote can get worse. 

Complete `try_sampling_settings`. The function is given, except for the list of settings to try. 
Set `TEMP_AND_P_SWEEP` to a list of several new temperature and top-p pairs. 

Run stage 1 again:

```
python lab-3-4-post-training-evaluations.py --stage1
```

### TODO 4: Does sampling help?

**Question:** Let's revisit our question from before. Does sampling always help over greedy decoding? Why or why not? Was your hypothesis from TODO 2 correct? Support your answer with numbers from your runs (maj@K and pass@K, for every K and every setting you tried). Keep in mind that the model sees only 32 questions, so a change of one question moves the accuracy by about 3 points, and a different random seed (`seed` in `Config`) can change the results.

**Answer:** Results:  
| Decoding | K | maj@K | pass@K |
| --- | --- | --- | --- |
| T=0.6, top-p=0.95 | 4 | 46.9% | 68.8% |
| T=0.2, top-p=0.95 | 4 | 50.0% | 62.5% |
| T=1, top-p=0.95 | 4 | 50.0% | 68.8% |
| T=1.3, top-p=0.95 | 4 | 46.9% | 53.1% |
| T=1, top-p=0.7 | 4 | 62.5% | 68.8% |

The results support what we said in the previous question - when we change the sampling hyperparameters we get very different results across runs. First we see that as we guessed before, pass@K is much higher for sampling runs compared to greedy across the board, supporting the hypothesis that sampling gives the model more chances to get the answer right.
In the maj@K case, as we guessed beforehand - results change by a lot with different sampling hyperparameters, notably - the run with T=1, top-p=0.7 dramatically outperforms both the greedy run and the other sampling runs, while the others sometimes outperform greedy, sometimes are on par and sometimes fall short, indicating that the hyperparameters play a role here.

**Question:** Which other idea could you implement to get better results from a fixed budget of samples?

**Answer:** As you mentioned above, sometimes the greedy answer sequence is not necessarily the highest probability trajectory (e.g a sequence with probabilities (0.8, 0.01, 0.01) might get picked over one with (0.5, 0.5, 0.5) while having a lower total probability). We suggest picking an answer based on the highest total probability (mean, so we don't introduce length bias) instead of naive majority vote. This might produce answers that are overall more likely and thus more likely to be correct based on the LLM's knowledge.

## Stage 2: Base model vs. RL model

RL post-training (such as the GRPO you implemented in lab 3-3) makes a model much better on the tasks it was trained for, if you measure it with one sample per question.
Now we ask a different question: does RL post-training *always* help, even on the tasks it is meant for?

You will compare two 7B models on **Minerva Math**, a benchmark of 272 undergraduate STEM problems (physics, chemistry, astronomy and more): `Qwen2.5-7B` (a base model, with no post-training) and `Qwen-2.5-7B-SimpleRL-Zoo` (the same base model after RL training on math problems). It is the 7B version of the model you used in stage 1.

Generating many long samples with 7B models will take you too much time, so we give you the samples. 
The zip file holds 256 pre-computed rollouts per question for each model (sampled with $T=0.6$ and top-p $0.95$), and each rollout was already scored by the Minerva grader.
The script loads one Boolean matrix per model, of shape (questions, 256), where entry $[q, i]$ is `True` if rollout $i$ of question $q$ is correct.

With one sample per question, the RL model solves about 35% of the questions, and the base model about 23%. By this measure, RL post-training helps a lot. But in stage 1 you saw that the score of a model can change with the number of samples per question. Does the RL model stay ahead when both models get more samples? Let's check.

### TODO 5: Estimating pass@K

In stage 1, you computed pass@K on the first $K$ samples of every question. That estimate depends on which samples happen to come first (thus adding variance, depending on K). 
With $n$ samples per question, you can do better: average over *every* subset of $K$ samples out of the $n$.

Try to remember what you learned in your discrete math course: for a question with $c$ correct samples out of $n$, what is the fraction of $K$-sized subsets that contain no correct sample? Thus, what is the fraction that contain at least one correct sample (i.e. the pass@k of one question)?

**Pass@K estimation derivation:**
* Total is $\binom{n}{k} = \frac{n!}{(n-k)!k!}$ 
* incorrect only is $\binom{n-c}{k}=\frac{(n-c)!}{(n-c-k)!k!}$
* So the frac is $\frac{(n-c)!(n-k)!}{(n-c-k)!n!}= \frac{(n - c)!}{(n - c - k)!} \frac{(n-k)!}{n!}=\prod_{i=n-c-k+1}^{n-c}i \cdot \prod_{i=n-k+1}^{n} \frac{1}{i}$ 
* Substitute $j=i+c$ and get $=\prod_{j=n-k+1}^{n}(j -c) \cdot \prod_{j=n-k+1}^{n} \frac{1}{j}=\prod_{j=n-k+1}^{n}(1- \frac{c}{j})$
* And then the fraction that contains at least one correct sampe is $1-\prod_{j=n-k+1}^{n}(1- \frac{c}{j})$ when $n-c\ge k$ otherwise $1$

Think about it a little, and if you give up re-read Section 2.1 in the [Codex paper](https://arxiv.org/abs/2107.03374) to find the answer.

The pass@K of a model is the mean of this value over all questions. 
When the model is usually correct and the number of incorrect samples ($n - c$) is less than $K$, every $K$-subset contains a correct sample, and the resulting pass@k is 1.

Implement `estimate_pass_at_k_per_question`. It receives the Boolean score matrix of one model, of shape (questions, $n$), and a sequence of $K$ values. It returns a float array of shape (questions, number of $K$ values) with the pass@k estimate for every question and every $K$.

Test your implementation:
```
python test_3_4.py 5
```

### TODO 6: Comparing the models across sampling budgets

To answer if RL-training always increases evaluation performance over base model, you will compare the two models (RL-trained and base model) at every sampling budget.

Implement `compare_base_to_rl_model` and `plot_minerva_curves`. 

In `compare_base_to_rl_model`:
1. Choose the $K$ values to compare. You should check all available K values (because it is cheap).
2. Estimate pass@K per question for each model with your `estimate_pass_at_k_per_question`, and compute the average over questions to get a single evaluation curve (score per K) per model.
3. Check if there is a sampling budget $K$ where the base model beats the RL model at. Find the **crossover** $K$: the first $K$ where the base model's pass@K is higher than the RL model's. If the RL model stays ahead at every $K$, the crossover is `None`.

In `plot_minerva_curves`, plot both curves on the same axes and save the figure to `figure_path`. You don't have to match any particular style, as long as you can read the answer to TODO 7 simply from your plot.

Test your implementation:
```
python test_3_4.py 6
```

Then run stage 2:

```
python lab-3-4-post-training-evaluations.py --stage2
```

The script saves your pass@K plot, `lab-3-4-minerva-pass-at-k.png`. Look at the plot you generated. Your curves should start at the pass@1 values above (about 23% for the base model and 35% for the RL model).

### TODO 7: Does RL post-training help?

**Question:** What is your main conclusion from the plot? Does RL post-training always help, or does the answer depend on the sampling budget $K$?

**Answer:** As we can see in the plot, at k=11 the base model surpasses the RL post trained one. So no, for larger sampling budgets (in our case) it seems like RL finetuning is not better in terms of pass@k performance. For small values of K though it does perform better.

**Question:** How does the pass@K of a single question with very few correct rollouts (small $c$) change with $K$, compared to a question with many correct rollouts (larger $c$)? 

**Answer:** The formula for the pass@K estimation is $1-\prod_{j=n-k+1}^{n}(1- \frac{c}{j})$. let's take for example $c_1=2, c_2 = 100$,  with $n=256$.
Now for a K=1 we would get $\frac{2}{256}$ for $c_1$ (less than 0.01) and $\frac{100}{256}$ for $c_2$ (almost 0.4).
Then as we enlarge K we get more factors in the product $\prod_{j=n-k+1}^{n}(1- \frac{c}{j})$, which for $c_1$ is  $\leq 1- \frac{2}{256} \approx 0.99$ , and for $c_2$ is $\leq 1- \frac{100}{256} \approx 0.6$

So the smaller this value gets the higher pass@K we get.  
This means that for a large $c$, we start with a higher value and the small factor decays the product quicker (so we'll get to a high pass@K without needing to choose a very high K) and with small $c$ we start pretty low and the large factor decays the product much slower, so we'll need a high value of K in order to get to a high pass@K score.


The script also saves a histogram which shows, for each model, how many questions have no correct rollouts, a few correct rollouts, or many correct rollouts (`lab-3-4-minerva-success-counts.png`). 
Look at it and answer the following question based on it:

**Question:** What does the histogram (and your previous answer) suggest about how RL training changed the distribution of correct rollouts over the questions?

**Answer:** It looks like it pushes the model to both extremes of the distribution, where questions either get very high $c$ values (almost all rollouts), or very low ones (mostly 0). Connecting to the previous question, pushing higher valued $c$ questions to 256 boosts small K pass@K (and saturates quickly so no real difference in larger K values). But pushing smaller valued $c$ questions to 0 really hurts larger valued K. This explains the crossover we see in the pass@K plot.

Also answer the following questions:

**Question:** What does observing zero successes in 256 attempts tell us about a question? Does it mean the model can't answer the question?

**Answer:** No, it might be for several reasons. While it could stem from the model being undertrained or lacking parametric knowledge, it might also just indicate the question is ill-posed, or that the hyperparameters are badly chosen (as we talked about in TODO 4).

**Question:** Does an equal $K$ imply an equal inference cost for both models? 

**Answer:** Not necessarily, if one model is more aligned to more verbose, long answers, even with the same K the inference cost would be much higher

## Lab debrief
**Question:** We're interested in any thoughts you have about this lab so that we can improve this lab for later years, and to inform later labs for this year. Please list any issues that arose or comments you have to improve the lab. Useful things to comment on include the following, but you're not restricted to these:
* Was the lab too long or too short?
* Were the instructions clear?
* Was it clear (at least after you completed the lab) what the points of the exercises were?

**Answer:**

## Submission

Collect all the files in this directory into a **flat** zip file (**NO** internal directories) and submit it via Gradescope.

## Further reading
- The paper showing that voting over the answers to several *wordings* of the same question (instead of several samples of one prompt) can improve performance: [Paraphrase and Solve](https://arxiv.org/abs/2404.11500).
- The paper whose main experiment you reproduced in the second part, showing what RL post-training adds to a base model: [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837).