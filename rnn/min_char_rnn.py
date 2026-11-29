"""
Minimal character-level Vanilla RNN model. Written by Andrej Karpathy (@karpathy)
BSD License

Per-timestep tensors are column vectors at time t:
  inputs_one_hot[t]    shape (vocab_size, 1)   -- one-hot encoding of the input char
  hidden_states[t]     shape (hidden_size, 1)  -- hidden state
  output_logits[t]     shape (vocab_size, 1)   -- unnormalized log-probabilities
  output_probs[t]      shape (vocab_size, 1)   -- softmax probabilities over the next char

Recurrence (forward):
  hidden_states[t] = tanh(
      weights_input_to_hidden  @ inputs_one_hot[t]    +
      weights_hidden_to_hidden @ hidden_states[t - 1] +
      bias_hidden
  )
  output_logits[t] = weights_hidden_to_output @ hidden_states[t] + bias_output
  output_probs[t]  = softmax(output_logits[t])
  loss_at_t        = -log(output_probs[t][target_index])
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rnn.rnn_dyn import (
    activation_label,
    adagrad_step,
    flatten_weight_snapshot,
    hidden_activation,
    hidden_activation_backward,
    inject_timestep_noise,
    apply_dropout,
    dale_violation_fraction,
    init_dale_weights,
    recurrent_pre_activation,
    rnn_hidden_step,
    sample_dale_signs,
    stable_softmax,
)
from experiment import experiment_regime
from task import REGIMES
from vocab_diagrams import (
    corpus_middle_snippet,
    invalid_word_fraction,
    oov_char_fraction,
    segment_corpus_by_words,
    split_corpus_train_val,
    word_index_array,
)

parser = argparse.ArgumentParser()
parser.add_argument('--steps', type=int, default=2000,
                    help='training iterations (default: 2000)')
parser.add_argument('--input', default='input.txt',
                    help='training corpus path (default: input.txt)')
parser.add_argument('--model', default='model.npz',
                    help='where to save trained weights (default: model.npz)')
parser.add_argument('--hidden-size', type=int, default=2,
                    help='number of recurrent units (default: 2)')
parser.add_argument('--dale', action='store_true',
                    help="enforce Dale's law on outgoing synapses (+/- per neuron)")
parser.add_argument('--e-fraction', type=float, default=0.8,
                    help='fraction of excitatory neurons when --dale (default: 0.8)')
parser.add_argument('--sequence-length', type=int, default=25,
                    help='BPTT window length in characters (default: 25)')
parser.add_argument('--learning-rate', type=float, default=None,
                    help='SGD step size (default: 0.1 tanh, 0.025 Dale)')
parser.add_argument('--exp', default=None,
                    help='experiment name; loads word list for unspaced word-error metrics')
parser.add_argument('--noise-std', type=float, default=None,
                    help='Gaussian noise std added to hidden state every timestep (train + sample)')
parser.add_argument('--dropout', type=float, default=None,
                    help='hidden dropout rate during training (default: from --exp config, else 0)')
parser.add_argument('--l2-lambda', type=float, default=None,
                    help='L2 weight decay coefficient (default: from --exp config, else 0)')
parser.add_argument(
    '--l2-on', default='all',
    choices=('all', 'xh', 'hh', 'ho', 'xh,hh', 'hh,ho', 'xh,ho', 'none'),
    help='which weight matrices get L2 (default: all)',
)
parser.add_argument('--seed', type=int, default=42,
                    help='RNG seed for weight initialization (default: 42)')
parser.add_argument(
    '--objective',
    default='next_char',
    choices=('next_char', 'word'),
    help='next_char: predict the following letter; word: classify the current word at each letter',
)
parser.add_argument(
    '--target-word-error', type=float, default=None,
    help='stop once mean word error is at or below this fraction (e.g. 0.03 = 3%%)',
)
parser.add_argument(
    '--save-snapshots', action='store_true',
    help='record weight snapshots during training (large files; only needed '
         'for learning-dynamics videos/analysis)',
)
parser.add_argument(
    '--save-learning-snaps', action='store_true',
    help='save sparse loadable weight checkpoints for learning-dynamics '
         'decode analysis (word-error crossings + coarse iter grid)',
)
parser.add_argument(
    '--learning-snap-every', type=int, default=500,
    help='also save a learning snap every N iterations when --save-learning-snaps '
         '(default: 500)',
)
parser.add_argument(
    '--log-weight-norms-every', type=int, default=0,
    help='if >0, append Win/Whh/Who Frobenius norms to <model>.norms.jsonl every N iters',
)
args = parser.parse_args()

# ----- data I/O ---------------------------------------------------------------
text = open(args.input, 'r').read()                 # entire training corpus as one string
train_ratio = 0.9
if args.exp:
    from experiment import EXPERIMENT_CONFIG
    train_ratio = float(EXPERIMENT_CONFIG.get(args.exp, {}).get("train_ratio", train_ratio))
train_text, val_text = split_corpus_train_val(text, train_ratio)
unique_chars = list(set(text))                       # character vocabulary (order is arbitrary)
text_length = len(train_text)
print('data has %d characters, %d unique.' % (len(text), len(unique_chars)))
print('train %d chars (%.0f%%), val %d chars.' % (
    len(train_text), 100.0 * train_ratio, len(val_text),
))
vocab_size = len(unique_chars)
char_to_index = { char: i for i, char in enumerate(unique_chars) }  # str -> int id
index_to_char = { i: char for i, char in enumerate(unique_chars) }  # int id -> str

# For word-space corpora, infer vocabulary from whitespace tokens; for unspaced
# experiment corpora, load the regime word list via --exp.
corpus_has_spaces = " " in text
if args.exp:
    vocab_words = set(REGIMES[experiment_regime(args.exp)])
elif corpus_has_spaces:
    vocab_words = set(text.split())
else:
    vocab_words = set()
use_word_segmentation = bool(vocab_words) and not corpus_has_spaces

word_objective = str(args.objective) == "word"
output_classes: list[str] = list(unique_chars)
n_output = vocab_size
train_word_ids = None
val_word_ids = None
if word_objective:
    if not vocab_words:
        raise ValueError(
            "word objective requires --exp with a vocabulary, or a spaced corpus"
        )
    output_classes = sorted(vocab_words)
    n_output = len(output_classes)
    train_word_ids = word_index_array(
        train_text, output_classes, spaced=corpus_has_spaces,
    )
    val_word_ids = word_index_array(
        val_text, output_classes, spaced=corpus_has_spaces,
    )
    n_labeled = int(np.sum(train_word_ids >= 0))
    print(
        f"objective: word classification ({n_output} words); "
        f"labeled {n_labeled}/{len(train_text)} train chars"
    )
    if n_labeled == 0:
        raise ValueError("word objective: no labeled characters in the training split")
else:
    print("objective: next-character prediction")

# ----- hyperparameters --------------------------------------------------------
hidden_size = args.hidden_size  # number of recurrent units in the hidden layer
sequence_length = max(1, int(args.sequence_length))
dale_law = bool(args.dale)
learning_rate = args.learning_rate if args.learning_rate is not None else (
    2.5e-2 if dale_law else 1e-1
)
use_relu = dale_law        # Dale's law: nonnegative activity, fixed outgoing sign
e_fraction = float(args.e_fraction)
if args.noise_std is not None:
    timestep_noise_std = float(args.noise_std)
elif args.exp:
    from experiment import EXPERIMENT_CONFIG
    _exp_cfg = EXPERIMENT_CONFIG.get(args.exp, {})
    timestep_noise_std = float(_exp_cfg.get("timestep_noise_std", 0.0))
else:
    timestep_noise_std = 0.0

dropout_rate = 0.0
l2_lambda = 0.0
if args.exp:
    from experiment import EXPERIMENT_CONFIG
    _reg_cfg = EXPERIMENT_CONFIG.get(args.exp, {})
    dropout_rate = float(_reg_cfg.get("dropout", dropout_rate))
    l2_lambda = float(_reg_cfg.get("l2_lambda", l2_lambda))
if args.dropout is not None:
    dropout_rate = float(args.dropout)
if args.l2_lambda is not None:
    l2_lambda = float(args.l2_lambda)
l2_on_raw = str(getattr(args, "l2_on", "all")).strip().lower()
if l2_on_raw in ("none", ""):
    l2_matrices: set[str] = set()
elif l2_on_raw == "all":
    l2_matrices = {"xh", "hh", "ho"}
else:
    l2_matrices = {p.strip() for p in l2_on_raw.split(",") if p.strip()}
    unknown = l2_matrices - {"xh", "hh", "ho"}
    if unknown:
        raise ValueError(f"unknown --l2-on parts: {sorted(unknown)}")
if l2_lambda <= 0.0:
    l2_matrices = set()

target_word_error = args.target_word_error
if target_word_error is None and args.exp:
    from experiment import EXPERIMENT_CONFIG
    _raw_target = EXPERIMENT_CONFIG.get(args.exp, {}).get("target_word_error_frac")
    if _raw_target is not None:
        target_word_error = float(_raw_target)
early_stop_patience = 3
eval_interval = 100
metric_rollout_len = 1000
metric_num_rollouts = 4
if args.exp:
    from experiment import EXPERIMENT_CONFIG
    _exp_cfg = EXPERIMENT_CONFIG.get(args.exp, {})
    early_stop_patience = int(_exp_cfg.get("early_stop_patience", early_stop_patience))
    eval_interval = int(_exp_cfg.get("eval_interval", eval_interval))
    metric_rollout_len = int(_exp_cfg.get("metric_rollout_len", metric_rollout_len))
    metric_num_rollouts = int(_exp_cfg.get("metric_num_rollouts", metric_num_rollouts))
noise_rng = np.random.default_rng(args.seed + 1)
dropout_rng = np.random.default_rng(args.seed + 2)
init_rng = np.random.default_rng(args.seed)

# ----- model parameters -------------------------------------------------------
dale_sign = None
if dale_law:
    dale_sign = sample_dale_signs(hidden_size, e_fraction, init_rng)
    # Smaller hidden layers need slightly larger init to escape the uniform regime.
    dale_init_scale = 0.01 if hidden_size <= 32 else 0.005
    (weights_input_to_hidden,
     weights_hidden_to_hidden,
     weights_hidden_to_output) = init_dale_weights(
        hidden_size, vocab_size, dale_sign, scale=dale_init_scale, rng=init_rng,
        output_size=n_output,
    )
    n_exc = int(np.sum(dale_sign > 0))
    exc_range = f"h0..h{n_exc - 1}" if n_exc > 0 else "(none)"
    inh_range = f"h{n_exc}..h{hidden_size - 1}" if n_exc < hidden_size else "(none)"
    print(f"Dale's law: {n_exc} excitatory ({exc_range}), "
          f"{hidden_size - n_exc} inhibitory ({inh_range}), "
          f"E fraction {n_exc / hidden_size:.2f}, activation={activation_label(use_relu=use_relu)}")
else:
    weights_input_to_hidden = init_rng.standard_normal((hidden_size, vocab_size)) * 0.01
    weights_hidden_to_hidden = init_rng.standard_normal((hidden_size, hidden_size)) * 0.01
    weights_hidden_to_output = init_rng.standard_normal((n_output, hidden_size)) * 0.01

if timestep_noise_std > 0:
    print(f"timestep noise std: {timestep_noise_std}")
if dropout_rate > 0:
    print(f"hidden dropout: {dropout_rate}")
if l2_lambda > 0 and l2_matrices:
    print(f"L2 lambda: {l2_lambda} on {sorted(l2_matrices)}")
elif l2_lambda > 0:
    print(f"L2 lambda: {l2_lambda} (no matrices selected)")

bias_hidden = np.zeros((hidden_size, 1))
bias_output = np.zeros((n_output, 1))


def compute_loss_and_gradients(input_indices, target_indices, previous_hidden_state):
  """
  Forward + backward pass over ONE backprop-through-time window of length `sequence_length`.

  Args:
    input_indices:         list[int] of length sequence_length -- input char ids at each timestep
    target_indices:        list[int] of length sequence_length -- next-char ids the model should predict
    previous_hidden_state: ndarray (hidden_size, 1) -- hidden state inherited from the previous window
                           (this is what makes the recurrence carry information across windows)

  Returns:
    loss (float):   summed cross-entropy over the predictions in this window
    grad_weights_input_to_hidden, grad_weights_hidden_to_hidden, grad_weights_hidden_to_output,
    grad_bias_hidden, grad_bias_output: gradients of `loss` w.r.t. each parameter (same shape as the param)
    last hidden state (hidden_size, 1): hidden_states[sequence_length - 1], used to seed the next window
  """
  # Per-timestep caches kept around so we can reuse the activations during backprop.
  # Indexed by t (the time step within this window). hidden_states[-1] holds the carried-over state.
  inputs_one_hot, hidden_states, raw_hidden, pre_activations, output_logits, output_probs = {}, {}, {}, {}, {}, {}
  dropout_masks: dict[int, np.ndarray | None] = {}
  hidden_states[-1] = np.copy(previous_hidden_state)
  loss = 0

  # ----- forward pass: t = 0, 1, ..., sequence_length - 1 ---------------------
  for t in range(len(input_indices)):
    inputs_one_hot[t] = np.zeros((vocab_size, 1))
    inputs_one_hot[t][input_indices[t]] = 1

    pre_activations[t] = recurrent_pre_activation(
        inputs_one_hot[t], hidden_states[t - 1],
        weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
    )
    raw_hidden[t] = hidden_activation(pre_activations[t], use_relu=use_relu)
    raw_hidden[t] = inject_timestep_noise(raw_hidden[t], timestep_noise_std, noise_rng)
    if dropout_rate > 0.0:
        hidden_states[t], dropout_masks[t] = apply_dropout(
            raw_hidden[t], dropout_rate, dropout_rng,
        )
    else:
        hidden_states[t] = raw_hidden[t]
        dropout_masks[t] = None

    output_logits[t] = np.dot(weights_hidden_to_output, hidden_states[t]) + bias_output
    output_probs[t] = stable_softmax(output_logits[t]).reshape(-1, 1)

    tid = target_indices[t]
    if tid >= 0:
      p = float(output_probs[t][tid, 0])
      loss += -np.log(max(p, 1e-12))

  if l2_lambda > 0.0 and l2_matrices:
    l2_sum = 0.0
    if "xh" in l2_matrices:
      l2_sum += float(np.sum(weights_input_to_hidden ** 2))
    if "hh" in l2_matrices:
      l2_sum += float(np.sum(weights_hidden_to_hidden ** 2))
    if "ho" in l2_matrices:
      l2_sum += float(np.sum(weights_hidden_to_output ** 2))
    loss += l2_lambda * l2_sum

  # ----- backward pass: BPTT, t = sequence_length - 1, ..., 0 -----------------
  # We need d(loss)/d(param) for every learnable parameter. Each parameter is shared
  # across all timesteps, so its gradient is the *sum* of contributions from every t.
  # We accumulate those sums into these buffers, starting from zero.
  grad_weights_input_to_hidden  = np.zeros_like(weights_input_to_hidden)   # shape (hidden_size, vocab_size)
  grad_weights_hidden_to_hidden = np.zeros_like(weights_hidden_to_hidden)  # shape (hidden_size, hidden_size)
  grad_weights_hidden_to_output = np.zeros_like(weights_hidden_to_output)  # shape (vocab_size, hidden_size)
  grad_bias_hidden = np.zeros_like(bias_hidden)                            # shape (hidden_size, 1)
  grad_bias_output = np.zeros_like(bias_output)                            # shape (vocab_size, 1)

  # grad_hidden_next carries d(loss)/d(hidden_states[t+1]) backwards across timesteps.
  # At the last timestep there's no "future" contribution yet, so we start with zeros
  # and accumulate as we unroll backward.
  grad_hidden_next = np.zeros_like(hidden_states[0])

  for t in reversed(range(len(input_indices))):
    tid = target_indices[t]
    if tid >= 0:
      # ---- (1) gradient w.r.t. the output logits -----------------------------
      # For softmax + cross-entropy, the gradient w.r.t. the logits simplifies beautifully to:
      #     d(loss)/d(output_logits[t]) = output_probs[t] - one_hot(target_indices[t])
      # See http://cs231n.github.io/neural-networks-case-study/#grad for the derivation.
      grad_output = np.copy(output_probs[t])
      grad_output[tid] -= 1              # subtract one-hot(target) from the prob vector

      # ---- (2) push that gradient into weights_hidden_to_output and bias_output ----
      # output_logits[t] = weights_hidden_to_output @ hidden_states[t] + bias_output
      #   => grad_weights_hidden_to_output += grad_output @ hidden_states[t].T   (outer product)
      #      grad_bias_output              += grad_output
      grad_weights_hidden_to_output += np.dot(grad_output, hidden_states[t].T)
      grad_bias_output              += grad_output

      # ---- (3) backprop into the hidden state hidden_states[t] ---------------
      # hidden_states[t] affects the loss two ways:
      #   (a) directly through output_logits[t]
      #         contribution: weights_hidden_to_output.T @ grad_output
      #   (b) indirectly through hidden_states[t+1] (via the recurrence)
      #         contribution carried in grad_hidden_next
      # Sum both -> the *total* gradient flowing back into hidden_states[t].
      grad_hidden = np.dot(weights_hidden_to_output.T, grad_output) + grad_hidden_next
    else:
      # Unlabeled token (e.g. space in spaced corpus): no output loss, carry recurrent grad only.
      grad_hidden = grad_hidden_next

    mask = dropout_masks[t]
    if mask is not None:
        grad_hidden = grad_hidden * mask / (1.0 - dropout_rate)

    grad_hidden_raw = hidden_activation_backward(
        grad_hidden, pre_activations[t], raw_hidden[t], use_relu=use_relu,
    )

    # ---- (5) push that into the pre-activation parameters ------------------
    # pre_activation = weights_input_to_hidden  @ inputs_one_hot[t]
    #                + weights_hidden_to_hidden @ hidden_states[t-1]
    #                + bias_hidden
    # so:
    #   grad_bias_hidden               += grad_hidden_raw
    #   grad_weights_input_to_hidden   += grad_hidden_raw @ inputs_one_hot[t].T   (outer product)
    #   grad_weights_hidden_to_hidden  += grad_hidden_raw @ hidden_states[t-1].T  (outer product)
    grad_bias_hidden              += grad_hidden_raw
    grad_weights_input_to_hidden  += np.dot(grad_hidden_raw, inputs_one_hot[t].T)
    grad_weights_hidden_to_hidden += np.dot(grad_hidden_raw, hidden_states[t-1].T)

    # ---- (6) carry the gradient into the previous timestep -----------------
    # hidden_states[t-1] influences hidden_states[t] only through
    #     pre_activation = ... + weights_hidden_to_hidden @ hidden_states[t-1] + ...
    # so this iteration's contribution to d(loss)/d(hidden_states[t-1]) is:
    #     weights_hidden_to_hidden.T @ grad_hidden_raw
    # Stash it so the next loop iteration (which handles t-1) can add it to its grad_hidden.
    grad_hidden_next = np.dot(weights_hidden_to_hidden.T, grad_hidden_raw)

  # Clip gradients elementwise to [-5, 5] to mitigate exploding gradients,
  # a well-known pathology of vanilla RNNs when backpropagating through many timesteps.
  for grad in [grad_weights_input_to_hidden, grad_weights_hidden_to_hidden,
               grad_weights_hidden_to_output, grad_bias_hidden, grad_bias_output]:
    np.clip(grad, -5, 5, out=grad)

  if l2_lambda > 0.0 and l2_matrices:
    if "xh" in l2_matrices:
      grad_weights_input_to_hidden += 2.0 * l2_lambda * weights_input_to_hidden
    if "hh" in l2_matrices:
      grad_weights_hidden_to_hidden += 2.0 * l2_lambda * weights_hidden_to_hidden
    if "ho" in l2_matrices:
      grad_weights_hidden_to_output += 2.0 * l2_lambda * weights_hidden_to_output

  return (loss,
          grad_weights_input_to_hidden, grad_weights_hidden_to_hidden, grad_weights_hidden_to_output,
          grad_bias_hidden, grad_bias_output,
          hidden_states[len(input_indices) - 1])


def sample(
    hidden_state,
    seed_index,
    num_chars_to_sample,
    *,
    rng: np.random.Generator | None = None,
):
  """
  Stochastic generation: draw each next char from the model's softmax (never argmax).
  """
  rng = rng or np.random.default_rng()
  input_one_hot = np.zeros((vocab_size, 1))
  input_one_hot[seed_index] = 1
  sampled_indices = []
  for _ in range(num_chars_to_sample):
    hidden_state, _ = rnn_hidden_step(
        hidden_state, input_one_hot,
        weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
        use_relu=use_relu,
        timestep_noise_std=timestep_noise_std,
        noise_rng=noise_rng,
    )
    logits = np.dot(weights_hidden_to_output, hidden_state) + bias_output
    probs = stable_softmax(logits)
    next_char_index = int(rng.choice(range(vocab_size), p=probs.ravel()))
    input_one_hot = np.zeros((vocab_size, 1))
    input_one_hot[next_char_index] = 1
    sampled_indices.append(next_char_index)
  return sampled_indices


def argmax_sample(hidden_state, seed_index, num_chars_to_sample):
  """Deterministic sampling: take argmax at each step (for stable metrics)."""
  input_one_hot = np.zeros((vocab_size, 1))
  input_one_hot[seed_index] = 1
  sampled_indices = []
  for t in range(num_chars_to_sample):
    hidden_state, _ = rnn_hidden_step(
        hidden_state, input_one_hot,
        weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
        use_relu=use_relu,
        timestep_noise_std=timestep_noise_std,
        noise_rng=noise_rng,
    )
    logits = np.dot(weights_hidden_to_output, hidden_state) + bias_output
    probs = stable_softmax(logits)
    next_char_index = int(np.argmax(probs))
    input_one_hot = np.zeros((vocab_size, 1))
    input_one_hot[next_char_index] = 1
    sampled_indices.append(next_char_index)
  return sampled_indices


def argmax_sample_with_prompt(prompt_text: str, num_chars_to_sample: int, *, noise_std: float | None = None):
  """
  Deterministic sampling, conditioned on a prompt sequence.
  We "teacher-force" the prompt by feeding its characters as the next inputs,
  then continue with argmax sampling for `num_chars_to_sample` more characters.
  Returns indices for the continuation only (not including the prompt itself).
  """
  if not prompt_text:
    return []
  eval_noise = timestep_noise_std if noise_std is None else noise_std
  metric_noise_rng = noise_rng if eval_noise > 0 else None
  hidden_state = np.zeros((hidden_size, 1))
  input_one_hot = np.zeros((vocab_size, 1))
  input_one_hot[char_to_index[prompt_text[0]]] = 1

  # Consume prompt with teacher forcing.
  for ch_next in prompt_text[1:]:
    hidden_state, _ = rnn_hidden_step(
        hidden_state, input_one_hot,
        weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
        use_relu=use_relu,
        timestep_noise_std=eval_noise,
        noise_rng=metric_noise_rng,
    )
    # Advance input to the true next prompt char.
    input_one_hot = np.zeros((vocab_size, 1))
    input_one_hot[char_to_index[ch_next]] = 1

  # Generate continuation.
  sampled_indices = []
  for _ in range(num_chars_to_sample):
    hidden_state, _ = rnn_hidden_step(
        hidden_state, input_one_hot,
        weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
        use_relu=use_relu,
        timestep_noise_std=eval_noise,
        noise_rng=metric_noise_rng,
    )
    logits = np.dot(weights_hidden_to_output, hidden_state) + bias_output
    probs = stable_softmax(logits)
    next_char_index = int(np.argmax(probs))
    input_one_hot = np.zeros((vocab_size, 1))
    input_one_hot[next_char_index] = 1
    sampled_indices.append(next_char_index)
  return sampled_indices


def sample_with_prompt(prompt_text: str, num_chars_to_sample: int, *, rng: np.random.Generator):
  """
  Stochastic sampling, conditioned on a prompt sequence (teacher-forced prompt).
  Returns indices for the continuation only (not including the prompt itself).
  """
  if not prompt_text:
    return []
  hidden_state = np.zeros((hidden_size, 1))
  input_one_hot = np.zeros((vocab_size, 1))
  input_one_hot[char_to_index[prompt_text[0]]] = 1

  # Consume prompt with teacher forcing.
  for ch_next in prompt_text[1:]:
    hidden_state, _ = rnn_hidden_step(
        hidden_state, input_one_hot,
        weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
        use_relu=use_relu,
        timestep_noise_std=timestep_noise_std,
        noise_rng=noise_rng,
    )
    input_one_hot = np.zeros((vocab_size, 1))
    input_one_hot[char_to_index[ch_next]] = 1

  sampled_indices = []
  for _ in range(num_chars_to_sample):
    hidden_state, _ = rnn_hidden_step(
        hidden_state, input_one_hot,
        weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
        use_relu=use_relu,
        timestep_noise_std=timestep_noise_std,
        noise_rng=noise_rng,
    )
    logits = np.dot(weights_hidden_to_output, hidden_state) + bias_output
    probs = stable_softmax(logits)
    next_char_index = int(rng.choice(range(vocab_size), p=probs.ravel()))
    input_one_hot = np.zeros((vocab_size, 1))
    input_one_hot[next_char_index] = 1
    sampled_indices.append(next_char_index)
  return sampled_indices


def sample_from_seed_char(seed_char: str, num_chars_to_sample: int, *, rng: np.random.Generator):
  """Stochastic sampling from zero state, seeded by a single character."""
  if seed_char not in char_to_index:
    seed_char = train_text[0]
  hidden_state = np.zeros((hidden_size, 1))
  input_one_hot = np.zeros((vocab_size, 1))
  input_one_hot[char_to_index[seed_char]] = 1
  sampled_indices = []
  for _ in range(num_chars_to_sample):
    hidden_state, _ = rnn_hidden_step(
        hidden_state, input_one_hot,
        weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
        use_relu=use_relu,
        timestep_noise_std=timestep_noise_std,
        noise_rng=noise_rng,
    )
    logits = np.dot(weights_hidden_to_output, hidden_state) + bias_output
    probs = stable_softmax(logits)
    next_char_index = int(rng.choice(range(vocab_size), p=probs.ravel()))
    input_one_hot = np.zeros((vocab_size, 1))
    input_one_hot[next_char_index] = 1
    sampled_indices.append(next_char_index)
  return sampled_indices


def rollout_word_validity_metrics(
    seed_index: int,
    vocab: set[str],
    *,
    rng: np.random.Generator,
) -> tuple[float, float, str]:
    """Mean OOV-char fraction over stochastic rollouts warm-started from corpus prefixes.

    Teacher-forcing a random corpus prompt puts the rollout on the same state
    distribution as the teacher-forced CE, so both learning curves track the
    same model behavior. Sampling at temperature 1 matches the (stochastic)
    data distribution; greedy decoding would collapse to a single cycle.
    Char-level scoring (fraction of chars outside vocab words) matches the
    green/red text coloring and is robust to long invalid stretches.
    """
    char_errs: list[float] = []
    letter_fracs: list[float] = []
    example_text = ""
    for r in range(METRIC_NUM_ROLLOUTS):
        if train_text and sequence_length > 0 and len(train_text) > sequence_length:
            start = int(rng.integers(0, len(train_text) - sequence_length))
            prompt = train_text[start : start + sequence_length]
        else:
            prompt = index_to_char[seed_index]
        indices = sample_with_prompt(prompt, METRIC_ROLLOUT_LEN, rng=rng)
        rollout = "".join(index_to_char[i] for i in indices)
        if r == 0:
            example_text = rollout
        char_errs.append(oov_char_fraction(rollout, vocab, spaced=not use_word_segmentation))
        letter_fracs.append(valid_vocab_letter_fraction(rollout, vocab))
    return float(np.nanmean(char_errs)), float(np.nanmean(letter_fracs)), example_text


stochastic_word_validity_metrics = rollout_word_validity_metrics


def forward_window_loss(
    input_indices: list[int],
    target_indices: list[int],
    previous_hidden_state: np.ndarray,
    *,
    training: bool,
) -> tuple[float, np.ndarray]:
    """Teacher-forced CE over one BPTT window; returns (loss, last hidden state)."""
    hidden_prev = np.copy(previous_hidden_state)
    loss = 0.0
    for t in range(len(input_indices)):
        input_one_hot = np.zeros((vocab_size, 1))
        input_one_hot[input_indices[t]] = 1
        pre = recurrent_pre_activation(
            input_one_hot, hidden_prev,
            weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
        )
        hidden = hidden_activation(pre, use_relu=use_relu)
        hidden = inject_timestep_noise(hidden, timestep_noise_std, noise_rng)
        if training and dropout_rate > 0.0:
            hidden, _ = apply_dropout(hidden, dropout_rate, dropout_rng)
        logits = np.dot(weights_hidden_to_output, hidden) + bias_output
        probs = stable_softmax(logits)
        p = float(probs[target_indices[t], 0])
        loss += -np.log(max(p, 1e-12))
        hidden_prev = hidden
    return loss, hidden_prev


def validation_ce_per_char() -> float:
    """Teacher-forced CE (nats/char) on the held-out val split, carried hidden state."""
    if len(val_text) <= sequence_length:
        return float("nan")
    hidden = np.zeros((hidden_size, 1))
    ptr = 0
    total_loss = 0.0
    n_chars = 0
    while ptr + sequence_length + 1 <= len(val_text):
        input_indices = [
            char_to_index[char]
            for char in val_text[ptr : ptr + sequence_length]
        ]
        target_indices = [
            char_to_index[char]
            for char in val_text[ptr + 1 : ptr + sequence_length + 1]
        ]
        loss, hidden = forward_window_loss(
            input_indices, target_indices, hidden, training=False,
        )
        total_loss += loss
        n_chars += sequence_length
        ptr += sequence_length
    return (total_loss / n_chars) if n_chars else float("nan")


def teacher_forced_class_metrics(
    text: str,
    word_ids: np.ndarray,
) -> tuple[float, float]:
    """Teacher-forced CE/token and classification error on ``text``."""
    if not text:
        return float("nan"), float("nan")
    hidden = np.zeros((hidden_size, 1))
    total_loss = 0.0
    n_valid = 0
    n_err = 0
    for t, ch in enumerate(text):
        input_one_hot = np.zeros((vocab_size, 1))
        input_one_hot[char_to_index[ch]] = 1
        hidden, _ = rnn_hidden_step(
            hidden, input_one_hot,
            weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
            use_relu=use_relu,
            timestep_noise_std=0.0,
            noise_rng=None,
        )
        logits = np.dot(weights_hidden_to_output, hidden) + bias_output
        probs = stable_softmax(logits)
        tid = int(word_ids[t])
        if tid < 0:
            continue
        p = float(probs[tid, 0])
        total_loss += -np.log(max(p, 1e-12))
        n_err += int(int(np.argmax(probs)) != tid)
        n_valid += 1
    if n_valid == 0:
        return float("nan"), float("nan")
    return total_loss / n_valid, n_err / n_valid


def predict_class_names(text: str) -> list[str]:
    """Argmax output class at each teacher-forced timestep."""
    hidden = np.zeros((hidden_size, 1))
    preds: list[str] = []
    for ch in text:
        input_one_hot = np.zeros((vocab_size, 1))
        input_one_hot[char_to_index[ch]] = 1
        hidden, _ = rnn_hidden_step(
            hidden, input_one_hot,
            weights_input_to_hidden, weights_hidden_to_hidden, bias_hidden,
            use_relu=use_relu,
            timestep_noise_std=0.0,
            noise_rng=None,
        )
        logits = np.dot(weights_hidden_to_output, hidden) + bias_output
        ix = int(np.argmax(stable_softmax(logits)))
        preds.append(output_classes[ix])
    return preds


def invalid_word_fraction(sampled_text: str, vocab: set[str]) -> float:
    """Fraction of in-vocab words; first/last tokens per rollout are dropped (edge trim)."""
    from vocab_diagrams import invalid_word_fraction as _invalid_word_fraction

    return _invalid_word_fraction(
        sampled_text, vocab, spaced=not use_word_segmentation, trim_edges=True,
    )


def valid_vocab_letter_fraction(sampled_text: str, vocab: set[str]) -> float:
  """Fraction of letters that belong to in-vocabulary words."""
  if not vocab:
    return float("nan")
  if use_word_segmentation:
    tokens = [seg[2] for seg in segment_corpus_by_words(sampled_text, vocab)]
  else:
    tokens = [t for t in sampled_text.split(" ") if t]
  total_letters = sum(len(token) for token in tokens)
  valid_letters = sum(len(token) for token in tokens if token in vocab)
  return (valid_letters / total_letters) if total_letters > 0 else float("nan")


# ----- training loop ----------------------------------------------------------
iteration, data_pointer = 0, 0

_norms_every = int(getattr(args, "log_weight_norms_every", 0) or 0)
_norms_path = Path(args.model).with_suffix(Path(args.model).suffix + ".norms.jsonl")
if _norms_every > 0:
    _norms_path.parent.mkdir(parents=True, exist_ok=True)
    _norms_path.write_text("", encoding="utf-8")
    print(f"logging weight norms every {_norms_every} iters -> {_norms_path}")

# Adagrad accumulators: same shape as each parameter. They keep a running sum of squared
# gradients, which is used to give each parameter its own adaptive (per-coordinate) learning rate.
mem_weights_input_to_hidden  = np.zeros_like(weights_input_to_hidden)
mem_weights_hidden_to_hidden = np.zeros_like(weights_hidden_to_hidden)
mem_weights_hidden_to_output = np.zeros_like(weights_hidden_to_output)
mem_bias_hidden = np.zeros_like(bias_hidden)
mem_bias_output = np.zeros_like(bias_output)

# A reasonable starting value: -log(1 / vocab_size) * sequence_length is the expected
# cross-entropy if the model is uniform over the vocab and we sum over the BPTT window.
# We track an exponential moving average so the printed loss isn't noisy window-to-window.
smooth_loss = -np.log(1.0 / n_output) * sequence_length
max_iterations = args.steps
loss_iterations = []
loss_smooth = []
loss_window = []

# Extra metric logged during training (not optimized directly): fraction of letters
# that land inside an in-vocabulary word in a short model rollout.
metric_iters = []
metric_valid_letter_frac = []
metric_word_error_frac = []
metric_val_ce: list[float] = []
metric_rollout_samples: list[str] = []

weight_snap_iters: list[int] = []
weight_snap_outgoing: list[np.ndarray] = []
weight_snap_bias_hidden: list[np.ndarray] = []
weight_snap_bias_output: list[np.ndarray] = []
weight_snap_violation_frac: list[float] = []
WEIGHT_SNAP_EVERY = 100
WEIGHT_SNAP_ULTRA_UNTIL = 300
WEIGHT_SNAP_DENSE_EVERY = 3
WEIGHT_SNAP_DENSE_UNTIL = 1_200
METRIC_ROLLOUT_LEN = metric_rollout_len
METRIC_NUM_ROLLOUTS = metric_num_rollouts
METRIC_RNG_BASE = 42


def _should_record_weight_snapshot(iteration: int) -> bool:
    if not args.save_snapshots:
        return False
    if iteration % WEIGHT_SNAP_EVERY == 0:
        return True
    if iteration <= WEIGHT_SNAP_ULTRA_UNTIL:
        return True
    return (
        iteration <= WEIGHT_SNAP_DENSE_UNTIL
        and iteration % WEIGHT_SNAP_DENSE_EVERY == 0
    )


def _append_weight_snapshot(iteration: int) -> None:
    weight_snap_iters.append(iteration)
    weight_snap_outgoing.append(
        flatten_weight_snapshot(
            weights_input_to_hidden,
            weights_hidden_to_hidden,
            weights_hidden_to_output,
        )
    )
    weight_snap_bias_hidden.append(np.copy(bias_hidden))
    weight_snap_bias_output.append(np.copy(bias_output))
    if dale_law:
        weight_snap_violation_frac.append(
            dale_violation_fraction(
                weights_input_to_hidden,
                weights_hidden_to_hidden,
                weights_hidden_to_output,
                dale_sign,
            )
        )
    else:
        weight_snap_violation_frac.append(0.0)


# Ignore early rollouts before real learning.
MIN_CHECKPOINT_ITER = 8_000
if args.exp:
    from experiment import EXPERIMENT_CONFIG
    MIN_CHECKPOINT_ITER = int(
        EXPERIMENT_CONFIG.get(args.exp, {}).get("min_checkpoint_iter", MIN_CHECKPOINT_ITER)
    )

best_word_err = float("inf")
best_valid_letter_frac = -1.0
best_iter = -1
best_state: dict[str, np.ndarray] | None = None
target_met_streak = 0
stall_patience_evals = 0
stall_min_delta = 0.0
stall_min_iter = MIN_CHECKPOINT_ITER
if args.exp:
    from experiment import EXPERIMENT_CONFIG
    _stall_cfg = EXPERIMENT_CONFIG.get(args.exp, {})
    stall_patience_evals = int(_stall_cfg.get("stall_patience_evals", stall_patience_evals))
    stall_min_delta = float(_stall_cfg.get("stall_min_delta", stall_min_delta))
    stall_min_iter = int(_stall_cfg.get("stall_min_iter", stall_min_iter))
best_progress_word_err = float("inf")
stall_evals_since_progress = 0
_legacy_zero_stop = target_word_error is None
_stop_threshold = 0.0 if _legacy_zero_stop else target_word_error
if not _legacy_zero_stop:
    metric_label = "word-class error" if word_objective else "word error"
    print(
        f"early stop target: {100.0 * _stop_threshold:.2f}% {metric_label} "
        f"({early_stop_patience} consecutive evals)",
    )
if stall_patience_evals > 0:
    print(
        f"plateau stop: <{100.0 * stall_min_delta:.2f}% word-error improvement "
        f"for {stall_patience_evals} evals after iter {stall_min_iter}",
    )


def snapshot_params() -> dict[str, np.ndarray]:
    return {
        "weights_input_to_hidden": np.copy(weights_input_to_hidden),
        "weights_hidden_to_hidden": np.copy(weights_hidden_to_hidden),
        "weights_hidden_to_output": np.copy(weights_hidden_to_output),
        "bias_hidden": np.copy(bias_hidden),
        "bias_output": np.copy(bias_output),
    }


def restore_params(state: dict[str, np.ndarray]) -> None:
    global weights_input_to_hidden, weights_hidden_to_hidden, weights_hidden_to_output
    global bias_hidden, bias_output
    weights_input_to_hidden = state["weights_input_to_hidden"]
    weights_hidden_to_hidden = state["weights_hidden_to_hidden"]
    weights_hidden_to_output = state["weights_hidden_to_output"]
    bias_hidden = state["bias_hidden"]
    bias_output = state["bias_output"]

# Store a short "before vs after" deterministic sample for visualization.
sample_before_text = None
sample_after_text = None

# Fixed-length snippets for samples_before_after.png and learning-curve rollouts.
DEMO_SNIPPET_LEN = 80
if args.exp:
    from experiment import EXPERIMENT_CONFIG
    _snippet_cfg = EXPERIMENT_CONFIG.get(args.exp, {})
    DEMO_SNIPPET_LEN = int(
        _snippet_cfg.get("demo_snippet_len", _snippet_cfg.get("viz_length", DEMO_SNIPPET_LEN))
    )
demo_snippet = corpus_middle_snippet(train_text, DEMO_SNIPPET_LEN)
demo_before = None
demo_after = None
demo_pred_before = None
demo_pred_after = None
demo_word_error_frac = float("nan")
demo_rng_seed = 0
demo_seed_char = " " if (" " in char_to_index) else train_text[0]

_learning_crossed: set[float] = set()
_learning_saved_iters: set[int] = set()

while iteration < max_iterations:
  if iteration == 0 and args.save_snapshots:
    _append_weight_snapshot(0)

  # Step the data pointer through the corpus in chunks of `sequence_length`.
  # If we run off the end (or we're on iteration 0), reset the hidden state and wrap to the start.
  if word_objective:
    wrap = data_pointer + sequence_length > len(train_text)
  else:
    wrap = data_pointer + sequence_length + 1 >= len(train_text)
  if wrap or iteration == 0:
    previous_hidden_state = np.zeros((hidden_size, 1))   # reset RNN memory across wraps
    data_pointer = 0

  # For each t in [0, sequence_length), the model sees train_text[data_pointer + t].
  # next_char: predict the following letter. word: classify the current word.
  input_indices  = [char_to_index[char] for char in train_text[data_pointer    : data_pointer + sequence_length    ]]
  if word_objective:
    target_indices = [int(i) for i in train_word_ids[data_pointer: data_pointer + sequence_length]]
  else:
    target_indices = [char_to_index[char] for char in train_text[data_pointer + 1: data_pointer + sequence_length + 1]]

  # Periodic metrics for early stopping and learning-curve logging.
  if iteration % eval_interval == 0:
    letter_frac = float("nan")
    rollout_text = ""
    if word_objective:
      val_ce, word_err = teacher_forced_class_metrics(val_text, val_word_ids)
      print(
          f"metric iter {iteration}, word-class err: {100.0 * word_err:.2f}%, "
          f"val CE: {val_ce:.3f}/token",
      )
    else:
      sampled_indices = sample(previous_hidden_state, input_indices[0], 50)
      sampled_text = ''.join(index_to_char[i] for i in sampled_indices)
      print('----\n %s \n----' % (sampled_text,))

      metric_seed = char_to_index[demo_seed_char]
      metric_rng = np.random.default_rng(METRIC_RNG_BASE + iteration)
      word_err, letter_frac, rollout_text = stochastic_word_validity_metrics(
          metric_seed, vocab_words, rng=metric_rng,
      )
      val_ce = validation_ce_per_char()
      print(
          f"metric iter {iteration}, word_err: {100.0 * word_err:.2f}%, "
          f"val CE: {val_ce:.3f}/char",
      )
    metric_iters.append(iteration)
    metric_valid_letter_frac.append(letter_frac)
    metric_word_error_frac.append(word_err)
    metric_val_ce.append(val_ce)
    metric_rollout_samples.append(rollout_text[:METRIC_ROLLOUT_LEN])
    progress_path = Path(args.model).parent / f"{Path(args.model).stem}.progress"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(
        f"{iteration}\t{word_err:.6f}\t{smooth_loss:.6f}\n",
        encoding="utf-8",
    )

    if args.save_learning_snaps:
        from rnn.learning_snaps import (
            mark_crossings,
            save_learning_snap,
            should_save_learning_snap,
        )
        if should_save_learning_snap(
            iteration=iteration,
            word_err=float(word_err),
            crossed=_learning_crossed,
            already_saved=_learning_saved_iters,
            iter_every=max(1, int(args.learning_snap_every)),
        ):
            extra = {
                "sequence_length": np.array(sequence_length, dtype=np.int32),
                "vocab_words": np.array(sorted(vocab_words)),
                "dale_law": np.array(dale_law),
                "use_relu": np.array(use_relu),
                "objective": np.array(args.objective),
                "output_size": np.array(n_output, dtype=np.int32),
            }
            if word_objective:
                extra["output_classes"] = np.array(output_classes)
            save_learning_snap(
                args.model,
                iteration=iteration,
                weights=snapshot_params(),
                chars=unique_chars,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                word_err=float(word_err),
                smooth_loss=float(smooth_loss),
                extra=extra,
            )
            _learning_saved_iters.add(iteration)
        mark_crossings(float(word_err), _learning_crossed)

    if (
        iteration >= MIN_CHECKPOINT_ITER
        and vocab_words
        and np.isfinite(word_err)
    ):
        if word_err < best_word_err:
            if word_objective:
                # Val classification error is teacher-forced (deterministic).
                confirmed_err = word_err
            else:
                # Confirm with an independent eval before trusting a new best: the
                # rollout metric is noisy/bimodal mid-training and a single lucky
                # eval must not decide which weights get checkpointed.
                confirm_rng = np.random.default_rng(METRIC_RNG_BASE + iteration + 1_000_003)
                confirm_err, _, _ = stochastic_word_validity_metrics(
                    metric_seed, vocab_words, rng=confirm_rng,
                )
                confirmed_err = max(word_err, confirm_err)
            if confirmed_err < best_word_err:
                best_word_err = confirmed_err
                best_valid_letter_frac = letter_frac
                best_iter = iteration
                best_state = copy.deepcopy(snapshot_params())
            if confirmed_err < (best_progress_word_err - stall_min_delta):
                best_progress_word_err = confirmed_err
                stall_evals_since_progress = 0
            else:
                stall_evals_since_progress += 1
        else:
            stall_evals_since_progress += 1
        if word_err <= _stop_threshold:
            target_met_streak += 1
        else:
            target_met_streak = 0
        if target_met_streak >= early_stop_patience:
            if _legacy_zero_stop:
                print(
                    f"early stop at iter {iteration}: "
                    "0 invalid vocabulary words for 300 iterations",
                )
            else:
                stop_name = "word-class error" if word_objective else "word error"
                print(
                    f"early stop at iter {iteration}: "
                    f"{stop_name} <= {100.0 * _stop_threshold:.2f}% "
                    f"for {early_stop_patience * eval_interval} training steps",
                )
            break
        if (
            stall_patience_evals > 0
            and iteration >= stall_min_iter
            and stall_evals_since_progress >= stall_patience_evals
        ):
            print(
                f"plateau stop at iter {iteration}: no >= {100.0 * stall_min_delta:.2f}% "
                f"word-error improvement for {stall_patience_evals} evals",
            )
            break

    if iteration == 0:
      if word_objective:
        demo_pred_before = predict_class_names(demo_snippet)
        sample_before_text = demo_snippet
        demo_before = demo_snippet
        demo_rng_seed = METRIC_RNG_BASE
      else:
        sample_before_text = rollout_text[:DEMO_SNIPPET_LEN]
        demo_rng_seed = METRIC_RNG_BASE
        demo_before = rollout_text[:DEMO_SNIPPET_LEN]

  # Forward + backward over the window. previous_hidden_state is updated to the last
  # hidden state of *this* window, so the next iteration continues the recurrence smoothly.
  (loss,
   grad_weights_input_to_hidden, grad_weights_hidden_to_hidden, grad_weights_hidden_to_output,
   grad_bias_hidden, grad_bias_output,
   previous_hidden_state) = compute_loss_and_gradients(input_indices, target_indices, previous_hidden_state)

  # Exponential moving average of the loss for smoother printing.
  if np.isfinite(loss):
    smooth_loss = smooth_loss * 0.995 + loss * 0.005
  loss_iterations.append(iteration)
  loss_smooth.append(smooth_loss)
  loss_window.append(loss)
  if iteration % 100 == 0:
    print('iter %d, loss: %f' % (iteration, smooth_loss))

  # ----- Adagrad parameter update --------------------------------------------
  effective_lr = learning_rate
  if dale_law and iteration > 0:
      effective_lr = learning_rate * (0.9998 ** (iteration / 100.0))
  adagrad_step(
      weights_input_to_hidden, grad_weights_input_to_hidden, mem_weights_input_to_hidden,
      effective_lr,
      dale_sign=dale_sign if dale_law else None,
      dale_axis="row",
  )
  adagrad_step(
      weights_hidden_to_hidden, grad_weights_hidden_to_hidden, mem_weights_hidden_to_hidden,
      effective_lr,
      dale_sign=dale_sign if dale_law else None,
      dale_axis="col",
  )
  adagrad_step(
      weights_hidden_to_output, grad_weights_hidden_to_output, mem_weights_hidden_to_output,
      effective_lr,
      dale_sign=dale_sign if dale_law else None,
      dale_axis="col",
  )
  adagrad_step(bias_hidden, grad_bias_hidden, mem_bias_hidden, effective_lr)
  adagrad_step(bias_output, grad_bias_output, mem_bias_output, effective_lr)

  data_pointer += sequence_length
  iteration += 1
  if (
      int(getattr(args, "log_weight_norms_every", 0) or 0) > 0
      and iteration % int(args.log_weight_norms_every) == 0
  ):
      import json as _json
      _norms_path = Path(args.model).with_suffix(Path(args.model).suffix + ".norms.jsonl")
      _norms_path.parent.mkdir(parents=True, exist_ok=True)
      with open(_norms_path, "a", encoding="utf-8") as _nf:
          _nf.write(_json.dumps({
              "iter": int(iteration),
              "input_frobenius": float(np.linalg.norm(weights_input_to_hidden)),
              "recurrent_frobenius": float(np.linalg.norm(weights_hidden_to_hidden)),
              "readout_frobenius": float(np.linalg.norm(weights_hidden_to_output)),
          }) + "\n")
  if iteration > 0 and _should_record_weight_snapshot(iteration):
    _append_weight_snapshot(iteration)

# Final eval after training finishes, plus the last smoothed loss.
print('iter %d, loss: %f (done)' % (iteration, smooth_loss))
if not word_objective:
    sampled_indices = sample(previous_hidden_state, char_to_index[train_text[0]], 50)
    sampled_text = ''.join(index_to_char[i] for i in sampled_indices)
    print('----\n %s \n----' % (sampled_text,))

if args.save_learning_snaps:
    from rnn.learning_snaps import save_learning_snap
    last_err = float(metric_word_error_frac[-1]) if metric_word_error_frac else float("nan")
    if iteration not in _learning_saved_iters:
        extra = {
            "sequence_length": np.array(sequence_length, dtype=np.int32),
            "vocab_words": np.array(sorted(vocab_words)),
            "dale_law": np.array(dale_law),
            "use_relu": np.array(use_relu),
            "objective": np.array(args.objective),
            "output_size": np.array(n_output, dtype=np.int32),
        }
        if word_objective:
            extra["output_classes"] = np.array(output_classes)
        save_learning_snap(
            args.model,
            iteration=iteration,
            weights=snapshot_params(),
            chars=unique_chars,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            word_err=last_err,
            smooth_loss=float(smooth_loss),
            extra=extra,
        )
        _learning_saved_iters.add(iteration)
    print(
        f"learning snaps: {len(_learning_saved_iters)} files under "
        f"{Path(args.model).parent / (Path(args.model).stem + '_learning')}",
        flush=True,
    )

if best_state is not None and best_iter >= MIN_CHECKPOINT_ITER:
    use_best = (not _legacy_zero_stop) or best_word_err <= _stop_threshold
    if use_best:
        if _legacy_zero_stop:
            print(f"using checkpoint from iter {best_iter} (0% invalid vocabulary words)")
        elif best_word_err <= _stop_threshold:
            stop_name = "word-class error" if word_objective else "word error"
            print(
                f"using checkpoint from iter {best_iter} "
                f"({100.0 * best_word_err:.2f}% {stop_name}, target met)",
            )
        else:
            stop_name = "word-class error" if word_objective else "word error"
            print(
                f"using checkpoint from iter {best_iter} "
                f"({100.0 * best_word_err:.2f}% {stop_name}, best seen)",
            )
        restore_params(best_state)
    elif _legacy_zero_stop:
        print("keeping final weights (no 0% invalid-word checkpoint was reached)")
    else:
        print(
            f"keeping final weights (target {100.0 * _stop_threshold:.2f}% word error "
            "was not reached)",
        )
elif _legacy_zero_stop:
    print("keeping final weights (no 0% invalid-word checkpoint was reached)")
else:
    print(
        f"keeping final weights (target {100.0 * _stop_threshold:.2f}% word error "
        "was not reached)",
    )

if word_objective:
    demo_pred_after = predict_class_names(demo_snippet)
    sample_after_text = demo_snippet
    demo_after = demo_snippet
    final_ce, final_word_err = teacher_forced_class_metrics(val_text, val_word_ids)
    demo_word_error_frac = final_word_err
    print(
        f"final word-class error (val, teacher-forced): {100.0 * final_word_err:.2f}% "
        f"(CE {final_ce:.3f}/token)"
    )
else:
    final_rng = np.random.default_rng(METRIC_RNG_BASE + iteration)
    final_word_err, final_letter_valid, rollout_text = stochastic_word_validity_metrics(
        char_to_index[demo_seed_char], vocab_words, rng=final_rng,
    )
    sample_after_text = rollout_text[:DEMO_SNIPPET_LEN]
    demo_rng_seed = METRIC_RNG_BASE + iteration
    demo_after = rollout_text[:DEMO_SNIPPET_LEN]
    demo_word_error_frac = invalid_word_fraction(rollout_text, vocab_words)

    print(
        f"final OOV-char rate (mean over {METRIC_NUM_ROLLOUTS} stochastic rollouts × "
        f"{METRIC_ROLLOUT_LEN} chars, corpus-conditioned; boundary chars trimmed): "
        f"{100.0 * final_word_err:.2f}%",
    )
    print(
        f"final demo rollout ({len(rollout_text)} chars, seed {demo_rng_seed}; "
        f"edge tokens trimmed): {100.0 * demo_word_error_frac:.2f}% invalid words",
    )
    print(f"final in-vocab letter fraction: {100.0 * final_letter_valid:.2f}%")
if dale_law:
    viol = dale_violation_fraction(
        weights_input_to_hidden,
        weights_hidden_to_hidden,
        weights_hidden_to_output,
        dale_sign,
    )
    print(f"final Dale violation fraction (all constrained synapses): {100.0 * viol:.4f}%")

# Save trained parameters and vocab so we can inspect/visualize the model later.
model_out = args.model
model_out_parent = os.path.dirname(model_out)
if model_out_parent:
    os.makedirs(model_out_parent, exist_ok=True)
# Weight-snapshot history is only saved with --save-snapshots; it dominates
# file size (GBs for large models) and is only needed for learning-dynamics
# videos/analysis, which can be regenerated on demand by retraining.
snapshot_arrays = {}
if args.save_snapshots:
    snapshot_arrays = dict(
        weight_snap_iterations=np.array(weight_snap_iters, dtype=np.int32),
        weight_snap_outgoing=np.array(weight_snap_outgoing, dtype=np.float32),
        weight_snap_bias_hidden=np.array(weight_snap_bias_hidden, dtype=np.float32),
        weight_snap_bias_output=np.array(weight_snap_bias_output, dtype=np.float32),
        weight_snap_violation_frac=np.array(weight_snap_violation_frac, dtype=np.float64),
    )
np.savez(
    model_out,
    weights_input_to_hidden=weights_input_to_hidden,
    weights_hidden_to_hidden=weights_hidden_to_hidden,
    weights_hidden_to_output=weights_hidden_to_output,
    bias_hidden=bias_hidden,
    bias_output=bias_output,
    chars=np.array(unique_chars),
    hidden_size=np.array(hidden_size),
    vocab_size=np.array(vocab_size),
    sequence_length=np.array(sequence_length, dtype=np.int32),
    loss_iterations=np.array(loss_iterations, dtype=np.int32),
    loss_smooth=np.array(loss_smooth, dtype=np.float64),
    loss_window=np.array(loss_window, dtype=np.float64),
    metric_iterations=np.array(metric_iters, dtype=np.int32),
    metric_valid_vocab_letter_frac=np.array(metric_valid_letter_frac, dtype=np.float64),
    metric_word_error_frac=np.array(metric_word_error_frac, dtype=np.float64),
    metric_val_ce=np.array(metric_val_ce, dtype=np.float64),
    train_ratio=np.array(train_ratio, dtype=np.float64),
    metric_rollout_samples=np.array(metric_rollout_samples, dtype=f"U{METRIC_ROLLOUT_LEN}"),
    best_metric_iter=np.array(best_iter, dtype=np.int32),
    best_metric_word_error_frac=np.array(best_word_err, dtype=np.float64),
    vocab_words=np.array(sorted(vocab_words)),
    sample_before=np.array(sample_before_text if sample_before_text is not None else ""),
    sample_after=np.array(sample_after_text if sample_after_text is not None else ""),
    demo_snippet=np.array(demo_snippet if demo_snippet is not None else ""),
    demo_before=np.array(demo_before if demo_before is not None else ""),
    demo_after=np.array(demo_after if demo_after is not None else ""),
    demo_word_error_frac=np.array(demo_word_error_frac, dtype=np.float64),
    demo_rng_seed=np.array(demo_rng_seed, dtype=np.int64),
    demo_seed_char=np.array(demo_seed_char),
    dale_law=np.array(dale_law),
    use_relu=np.array(use_relu),
    e_fraction=np.array(e_fraction),
    dale_sign=np.array(dale_sign if dale_sign is not None else []),
    timestep_noise_std=np.array(timestep_noise_std, dtype=np.float64),
    dropout_rate=np.array(dropout_rate, dtype=np.float64),
    l2_lambda=np.array(l2_lambda, dtype=np.float64),
    l2_on=np.array(",".join(sorted(l2_matrices)) if l2_matrices else "none"),
    objective=np.array(args.objective),
    output_size=np.array(n_output, dtype=np.int32),
    output_classes=np.array(output_classes),
    demo_pred_before=np.array(demo_pred_before if demo_pred_before is not None else []),
    demo_pred_after=np.array(demo_pred_after if demo_pred_after is not None else []),
    **snapshot_arrays,
)
print(f'saved trained model to {model_out}')
