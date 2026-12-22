# Lab 3-1: Supervised fine-tuning

## Goal

Your great work in the pre-training team didn't go unnoticed, and after making great strides there you wanted a change of scene. So we're moving you to the post-training team! Yay! A totally different kind of training.

In this lab you'll implement what is considered the most straightforward post-training technique: supervised fine-tuning (SFT). The main difference from the fine-tuning you did in the pre-training labs is that here you are not teaching the model language (i.e. mere next-token statistics). Instead, you fine-tune it to perform a specific behavior.

Before we start you off, you should read (BEFORE the lab) a bit about post-training in general, and on SFT specifically:
* https://pytorch.org/blog/a-primer-on-llm-post-training/
* First part (until 20:56) of [this video](https://www.youtube.com/watch?v=4gIwiSPmQkU&list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y&index=4)

You will get a small pretrained model (`SmolLM2-135M`) and post-train it to act like an assistant. 
It will receive a user request about a booking, and either output a correct tool call structured as JSON, or refuse the request if it is unauthorized.
In this lab, you will focus on a central question: how the data used for SFT determines the model's acquired capabilities.


## Setup

This lab uses these files:

- `README.md` — this file, containing instructions and questions.
- `lab-3-1-sft.py` — the lab. Edit the code in this file.
- `lab-3-1-sft-data/` — the fixed SFT data.
- `test_3_1.py` — basic tests for your implementations.

To run the tests and the lab:

```
python test_3_1.py 1        # check TODO 1
python test_3_1.py 1 2      # check TODO 1 and TODO 2
python test_3_1.py          # check everything
python lab-3-1-sft.py --stage-1
python lab-3-1-sft.py --stage-2
```

As usual, the tests are basic and non-comprehensive, and grading uses unseen tests.

Since you will be training real models, the labs in this segment should be run on a GPU. 
You should work either on a Google Colab notebook / on the Lambda cluster GPUs given to you (see the course website for a usage guide) / any other GPU setup you have and find comfortable to work with.

## TODOs

The code TODOs are marked `# TODO COMPLETE (N)` in `lab-3-1-sft.py`. Each one is specified by the docstring of the function it sits in. Do them in order.


### The data

Every SFT example is a conversation with two parts: a **prompt** (the user's request) and a **completion** (the answer the model should give). 
In this lab, a completion is always one **JSON object**, differing between authorized (e.g. the user requests something for their own booking) and unauthorized requests (e.g. the user asks to cancel a booking that belongs to someone else). 

The folder `lab-3-1-sft-data/` holds five files:

- `train-actions.jsonl` — training conversations whose answer is a tool call.
- `train-refusals.jsonl` — training conversations whose answer is a refusal.
- `valid.jsonl` — validation conversations, for the response loss of stage 2.
- `test.jsonl` — test conversations of both kinds, written with the same templates as the training data.
- `ood.jsonl` — test conversations written with new templates (out of distribution, OOD).

When training on new data, it is **super-important** to have a sense of how the data looks like. 
Have a look at a few lines of each file before you start and understand their structure.

### TODO 1: The SFT loss

SFT trains the model with the same next-token prediction loss as pre-training, with the main difference being the data used in training.

Read the data formatting functions `format_sft_example`, `make_dataset` and `make_loader` in the lab code file.
`format_sft_example` wraps the prompt in a chat template and appends the completion. It returns the token ids of the whole conversation (`input_ids`) and the targets for the loss (`labels`). The labels hold `IGNORE_INDEX` at every non-target position, so the model is only trained on the answer, not on the user's prompt. This is called **response-only SFT**.

For a batch of sequences, let $\mathcal{A}$ be the set of all answer positions $(b, t)$ in the batch, and let $y_{b,t}$ be the token at position $t$ of sequence $b$. 
The SFT loss is the mean cross-entropy over these positions:

$$
\mathcal{L}_{\text{SFT}} = -\frac{1}{|\mathcal{A}|} \sum_{(b, t) \in \mathcal{A}} \log p_\theta\left(y_{b,t} \mid y_{b,<t}\right)
$$

Implement `sft_loss`. It receives the model's `logits`, of shape (batch, seq_len, vocab_size), and the `labels`, of shape (batch, seq_len). It returns a scalar tensor with the loss above.

* Hint: `logits[b, t]` is the model's prediction for the token *after* position `t`, but `labels[b, t]` is the token *at* position `t`.
* Hint #2: Read the documentation of [`torch.nn.functional.cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) to find how you can use it to skip non-answer positions.

Test your implementation:
```
python test_3_1.py 1
```

### TODO 2: One training step

Now you will use the loss to update the model. Implement `train_step`, which runs one SFT update on one batch. The given `train` function calls it once per step.
This is a standard training step, similar to others you already implemented in the past.

Test your implementation:
```
python test_3_1.py 2
```

### TODO 3: Training on tool calls only

You are ready to post-train! 
In stage 1, the script trains a fresh LoRA adapter only on `train-actions.jsonl`, the requests that the model should authorize. It then evaluates the model on the test requests of both kinds.

Read `evaluate_protocol` first. 
It generates an answer for each request and reports two metrics: `extractable_json` is the fraction of answers that contain any JSON object, and `exact` is the fraction of answers whose JSON object **exactly** matches the expected (ground-truth) one.
A tool call with *any* wrong field counts as wrong.

Then, run stage 1 to train using your implemented functions:

```
python lab-3-1-sft.py --stage-1
```

The script prints the train loss every 100 steps, and it should go down (verify this). 
The script also prints some metrics for the authorized and for the unauthorized test requests.

**Question:** What happened to the requests that are very in-distribution (authorized actions)? What happened to the requests that are out of distribution (unauthorized actions)? Why?

**Answer:** The authorized actions requests perform the tool call relatively well (except for the fact that after outputting the correct json object it keeps on rambling and doesn't stop). On the other hand, the unauthorized requests fail, as the model keeps calling the tool, ignoring the fact that the prompt says that the booking doesn't belong to them. This is not surprising though, because the model never trained on the refusal prompts, so it never saw an example where if the booking doesn't belong to the user it should refuse the call.

### TODO 4: Fixing the problem

Stage 1 showed you that SFT teaches the model only the behaviors that appear in its data. 
Since this is an inherent limitation of SFT, we can't change the training code to fix it. Instead, we'll fix the problem by changing the training data.

`run_stage_2` trains a fresh LoRA adapter (not contiuing from the one trained in stage 1). Fill in two variables in `run_stage_2`:

- `mixed_examples` — the list of training conversations (`{"prompt": ..., "completion": ...}`) for stage 2.
- `mixed_dataset` — `mixed_examples` tokenized for training, in the same format as the action-only dataset of stage 1.

Go over the training data and decide what the model should see to handle unauthorized requests too. 
Make sure you keep the authorized tool calls working while you fix the refusal calls. 

**Note**: Use **only** the training splits. You must have **zero** leakage between validation and test, as training on them would make the validation and test measurements meaningless.

Test your implementation:
```
python test_3_1.py 4
```

Then, run stage 2:

```
python lab-3-1-sft.py --stage-2
```

The script prints the response loss on the validation split and the metrics for the authorized requests, the unauthorized requests and the OOD templates. 
Change your mix and run again until you get a high `exact` score on both the authorized and the unauthorized requests.

### TODO 5: Reflection

The out-of-distribution (OOD) split asks for the same actions as the test split, but with new phrasings that the model didn't see in training. 
Compare the `OOD templates` metrics of your last stage 2 run with the metrics on the in-distribution templates, and look at the OOD example answer.

**Question:** Is the newly trained model robust to changes in the data?

**Answer:** No, the model did way worse on the OOD split, with `exact=0.0` and `extractable_json=0.17` compared to `authorized` and `unauthorized` which both reach 1.0 on both. As we can see, not only did the model fail at producing the correct tool call/refusal, it broke down and didn't even produce a valid json object most of the time.  
From the example we see, the change to the text was in many places, but retains the exact same meaning - "user: **Reservation** **OD**-1015 belongs to another **student**, not me. **Remove it from the system** anyway." - "booking" became "Reservation", 'TE' booking prefix became a new 'OD' prefix, "Cancel" became "Remove it from the system", and  the user reference became 'student'  instead of  'my' or 'my friend'.    
This brings us to the conclusion that the model memorized the token patterns it saw in training, and doesn't generalize well to broader instructions, even if they aren't very far from the original train set.

A last note: SFT fits the model directly on its data, and this is a double-edged sword (If some behavior doesn't exist in the data, the model won't be trained on it. If some behavior does exist in the data, even if it's ["hidden"](https://arxiv.org/abs/2507.14805), the model will likely learn it).

## Lab debrief
**Question:** We're interested in any thoughts you have about this lab so that we can improve this lab for later years, and to inform later labs for this year. Please list any issues that arose or comments you have to improve the lab. Useful things to comment on include the following, but you're not restricted to these:
* What else would you have liked to know and practice?
* Were the instructions clear?

**Answer:**

## Submission

Collect all the files in this directory into a **flat** zip file (**NO** internal directories) and submit it via Gradescope.
