"""GPU-accelerated character RNN training (PyTorch). Writes the same .npz format as min_char_rnn.py."""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment import experiment_regime
from rnn.rollout_metrics import METRIC_RNG_BASE, stochastic_word_validity_metrics
from task import REGIMES
from vocab_diagrams import (
    invalid_word_fraction,
    split_corpus_train_val,
    word_index_array,
)


class VanillaCharRNN(torch.nn.Module):
    """Column-vector RNN matching min_char_rnn weight layout (H x V, H x H, O x H)."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        output_size: int | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.output_size = vocab_size if output_size is None else int(output_size)
        self.W_ih = torch.nn.Parameter(torch.randn(hidden_size, vocab_size) * 0.01)
        self.W_hh = torch.nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.01)
        self.W_ho = torch.nn.Parameter(torch.randn(self.output_size, hidden_size) * 0.01)
        self.bias_h = torch.nn.Parameter(torch.zeros(hidden_size, 1))
        self.bias_o = torch.nn.Parameter(torch.zeros(self.output_size, 1))

    def forward_sequence(
        self,
        input_indices: torch.Tensor,
        target_indices: torch.Tensor,
        h0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = h0
        total_loss = torch.zeros((), device=h0.device)
        seq_len = int(input_indices.shape[0])
        for t in range(seq_len):
            x = F.one_hot(input_indices[t], self.vocab_size).to(h.dtype).unsqueeze(1)
            h = torch.tanh(self.W_ih @ x + self.W_hh @ h + self.bias_h)
            tid = target_indices[t]
            if int(tid) >= 0:
                logits = self.W_ho @ h + self.bias_o
                total_loss = total_loss + F.cross_entropy(logits.squeeze(1), tid)
        return total_loss, h

    @torch.no_grad()
    def eval_class_metrics(
        self,
        input_indices: torch.Tensor,
        word_ids: np.ndarray,
    ) -> tuple[float, float]:
        """Teacher-forced CE/token and classification error on an index sequence."""
        n = int(input_indices.shape[0])
        if n == 0:
            return float("nan"), float("nan")
        h = torch.zeros(self.hidden_size, 1, device=self.W_ih.device, dtype=self.W_ih.dtype)
        total_loss = 0.0
        n_valid = 0
        n_err = 0
        for t in range(n):
            x = F.one_hot(input_indices[t], self.vocab_size).to(h.dtype).unsqueeze(1)
            h = torch.tanh(self.W_ih @ x + self.W_hh @ h + self.bias_h)
            tid = int(word_ids[t])
            if tid < 0:
                continue
            logits = (self.W_ho @ h + self.bias_o).squeeze(1)
            log_probs = F.log_softmax(logits, dim=0)
            total_loss += float(-log_probs[tid].item())
            n_err += int(int(torch.argmax(logits).item()) != tid)
            n_valid += 1
        if n_valid == 0:
            return float("nan"), float("nan")
        return total_loss / n_valid, n_err / n_valid

    @torch.no_grad()
    def predict_class_names(
        self,
        input_indices: torch.Tensor,
        output_classes: list[str],
    ) -> list[str]:
        h = torch.zeros(self.hidden_size, 1, device=self.W_ih.device, dtype=self.W_ih.dtype)
        preds: list[str] = []
        for t in range(int(input_indices.shape[0])):
            x = F.one_hot(input_indices[t], self.vocab_size).to(h.dtype).unsqueeze(1)
            h = torch.tanh(self.W_ih @ x + self.W_hh @ h + self.bias_h)
            logits = (self.W_ho @ h + self.bias_o).squeeze(1)
            preds.append(output_classes[int(torch.argmax(logits).item())])
        return preds

    def numpy_weights(self) -> dict[str, np.ndarray]:
        return {
            "weights_input_to_hidden": self.W_ih.detach().cpu().numpy(),
            "weights_hidden_to_hidden": self.W_hh.detach().cpu().numpy(),
            "weights_hidden_to_output": self.W_ho.detach().cpu().numpy(),
            "bias_hidden": self.bias_h.detach().cpu().numpy(),
            "bias_output": self.bias_o.detach().cpu().numpy(),
        }

    def load_numpy_weights(self, weights: dict[str, np.ndarray]) -> None:
        self.W_ih.data.copy_(torch.as_tensor(weights["weights_input_to_hidden"]))
        self.W_hh.data.copy_(torch.as_tensor(weights["weights_hidden_to_hidden"]))
        self.W_ho.data.copy_(torch.as_tensor(weights["weights_hidden_to_output"]))
        self.bias_h.data.copy_(torch.as_tensor(weights["bias_hidden"]))
        self.bias_o.data.copy_(torch.as_tensor(weights["bias_output"]))


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--input", default="input.txt")
    parser.add_argument("--model", default="model.npz")
    parser.add_argument("--hidden-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-1)
    parser.add_argument("--exp", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--objective",
        default="next_char",
        choices=("next_char", "word"),
        help="next_char: predict next letter; word: classify current word at each letter",
    )
    parser.add_argument("--target-word-error", type=float, default=None)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--save-snapshots", action="store_true")
    parser.add_argument(
        "--save-learning-snaps", action="store_true",
        help="sparse loadable checkpoints for learning-dynamics decode analysis",
    )
    parser.add_argument("--learning-snap-every", type=int, default=500)
    args = parser.parse_args()

    if args.save_snapshots:
        raise SystemExit("GPU trainer does not support --save-snapshots; use CPU min_char_rnn.py")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        print(f"device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"device: {device}")

    text = Path(args.input).read_text(encoding="utf-8")
    train_ratio = 0.9
    if args.exp:
        from experiment import EXPERIMENT_CONFIG
        train_ratio = float(EXPERIMENT_CONFIG.get(args.exp, {}).get("train_ratio", train_ratio))
    train_text, val_text = split_corpus_train_val(text, train_ratio)
    unique_chars = list(set(text))
    vocab_size = len(unique_chars)
    char_to_index = {ch: i for i, ch in enumerate(unique_chars)}
    index_to_char = {i: ch for i, ch in enumerate(unique_chars)}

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
    val_indices_t = None
    if word_objective:
        if not vocab_words:
            raise ValueError("word objective requires --exp with a vocabulary, or a spaced corpus")
        output_classes = sorted(vocab_words)
        n_output = len(output_classes)
        train_word_ids = word_index_array(train_text, output_classes, spaced=corpus_has_spaces)
        val_word_ids = word_index_array(val_text, output_classes, spaced=corpus_has_spaces)
        n_labeled = int(np.sum(train_word_ids >= 0))
        if n_labeled == 0:
            raise ValueError("word objective: no labeled characters in the training split")
        text_length = len(train_text)
        text_indices = np.array([char_to_index[ch] for ch in train_text], dtype=np.int64)
        val_indices_t = torch.as_tensor(
            np.array([char_to_index[ch] for ch in val_text], dtype=np.int64),
            device=device,
        )
        print(
            f"data has {len(text)} characters, {vocab_size} unique; "
            f"objective: word classification ({n_output} words), "
            f"labeled {n_labeled}/{len(train_text)} train chars"
        )
    else:
        text_length = len(text)
        text_indices = np.array([char_to_index[ch] for ch in text], dtype=np.int64)
        print(f"data has {text_length} characters, {vocab_size} unique.")

    hidden_size = args.hidden_size
    sequence_length = max(1, int(args.sequence_length))
    learning_rate = float(args.learning_rate)

    early_stop_patience = 3
    min_checkpoint_iter = 8_000
    if args.exp:
        from experiment import EXPERIMENT_CONFIG
        cfg = EXPERIMENT_CONFIG.get(args.exp, {})
        early_stop_patience = int(cfg.get("early_stop_patience", early_stop_patience))
        min_checkpoint_iter = int(cfg.get("min_checkpoint_iter", min_checkpoint_iter))
        if args.target_word_error is None and cfg.get("target_word_error_frac") is not None:
            args.target_word_error = float(cfg["target_word_error_frac"])

    model = VanillaCharRNN(vocab_size, hidden_size, output_size=n_output).to(device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=learning_rate)

    smooth_loss = -np.log(1.0 / n_output) * sequence_length
    loss_iterations: list[int] = []
    loss_smooth: list[float] = []
    loss_window: list[float] = []
    metric_iters: list[int] = []
    metric_valid_letter_frac: list[float] = []
    metric_word_error_frac: list[float] = []
    metric_val_ce: list[float] = []

    best_word_err = float("inf")
    best_iter = -1
    best_state: dict[str, np.ndarray] | None = None
    target_met_streak = 0
    stall_patience_evals = 0
    stall_min_delta = 0.0
    stall_min_iter = min_checkpoint_iter
    if args.exp:
        stall_patience_evals = int(cfg.get("stall_patience_evals", stall_patience_evals))
        stall_min_delta = float(cfg.get("stall_min_delta", stall_min_delta))
        stall_min_iter = int(cfg.get("stall_min_iter", stall_min_iter))
    best_progress_word_err = float("inf")
    stall_evals_since_progress = 0
    stop_threshold = args.target_word_error if args.target_word_error is not None else 0.03
    if args.target_word_error is not None:
        print(f"early stop target: {100.0 * stop_threshold:.2f}% word error ({early_stop_patience} consecutive evals)")
    if stall_patience_evals > 0:
        print(
            f"plateau stop: <{100.0 * stall_min_delta:.2f}% word-error improvement "
            f"for {stall_patience_evals} evals after iter {stall_min_iter}"
        )

    demo_seed_char = " " if " " in char_to_index else text[0]
    demo_snippet = text[:50]
    demo_snippet_t = torch.as_tensor(
        np.array([char_to_index[ch] for ch in demo_snippet], dtype=np.int64),
        device=device,
    )
    sample_before_text = ""
    demo_before = ""
    demo_pred_before: list[str] | None = None
    demo_pred_after: list[str] | None = None
    demo_rng_seed = METRIC_RNG_BASE
    _learning_crossed: set[float] = set()
    _learning_saved_iters: set[int] = set()

    data_pointer = 0
    h = torch.zeros(hidden_size, 1, device=device)
    iteration = 0

    while iteration < args.steps:
        wrap = (
            data_pointer + sequence_length > text_length
            if word_objective
            else data_pointer + sequence_length + 1 >= text_length
        )
        if wrap or iteration == 0:
            h.zero_()
            data_pointer = 0

        inp = text_indices[data_pointer: data_pointer + sequence_length]
        if word_objective:
            tgt = train_word_ids[data_pointer: data_pointer + sequence_length].astype(np.int64)
        else:
            tgt = text_indices[data_pointer + 1: data_pointer + sequence_length + 1]
        input_t = torch.as_tensor(inp, device=device)
        target_t = torch.as_tensor(tgt, device=device)

        optimizer.zero_grad(set_to_none=True)
        loss_t, h = model.forward_sequence(input_t, target_t, h)
        loss_t.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        h = h.detach()

        loss_val = float(loss_t.detach().cpu())
        if np.isfinite(loss_val):
            smooth_loss = smooth_loss * 0.995 + loss_val * 0.005
        loss_iterations.append(iteration)
        loss_smooth.append(smooth_loss)
        loss_window.append(loss_val)

        if iteration % 100 == 0:
            print(f"iter {iteration}, loss: {smooth_loss:.6f}")
            weights = model.numpy_weights()
            letter_frac = float("nan")
            rollout_text = ""
            if word_objective:
                val_ce, word_err = model.eval_class_metrics(val_indices_t, val_word_ids)
                print(
                    f"metric iter {iteration}, word-class err: {100.0 * word_err:.2f}%, "
                    f"val CE: {val_ce:.3f}/token"
                )
            else:
                metric_rng = np.random.default_rng(METRIC_RNG_BASE + iteration)
                word_err, letter_frac, rollout_text = stochastic_word_validity_metrics(
                    weights,
                    hidden_size=hidden_size,
                    vocab_size=vocab_size,
                    index_to_char=index_to_char,
                    char_to_index=char_to_index,
                    seed_index=char_to_index[demo_seed_char],
                    vocab=vocab_words,
                    use_word_segmentation=use_word_segmentation,
                    use_relu=False,
                    rng=metric_rng,
                    corpus_text=text,
                    prompt_len=sequence_length,
                )
                val_ce = float("nan")
            metric_iters.append(iteration)
            metric_valid_letter_frac.append(letter_frac)
            metric_word_error_frac.append(word_err)
            metric_val_ce.append(val_ce)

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
                        "dale_law": np.array(False),
                        "use_relu": np.array(False),
                        "objective": np.array(args.objective),
                        "output_size": np.array(n_output, dtype=np.int32),
                    }
                    if word_objective:
                        extra["output_classes"] = np.array(output_classes)
                    save_learning_snap(
                        args.model,
                        iteration=iteration,
                        weights=weights,
                        chars=unique_chars,
                        hidden_size=hidden_size,
                        vocab_size=vocab_size,
                        word_err=float(word_err),
                        smooth_loss=float(smooth_loss),
                        extra=extra,
                    )
                    _learning_saved_iters.add(iteration)
                mark_crossings(float(word_err), _learning_crossed)

            if iteration >= min_checkpoint_iter and vocab_words and np.isfinite(word_err):
                if word_err < best_word_err:
                    if word_objective:
                        confirmed_err = word_err
                    else:
                        # Confirm with an independent eval; the rollout metric is
                        # noisy and one lucky eval must not pick the checkpoint.
                        confirm_rng = np.random.default_rng(METRIC_RNG_BASE + iteration + 1_000_003)
                        confirm_err, _, _ = stochastic_word_validity_metrics(
                            weights,
                            hidden_size=hidden_size,
                            vocab_size=vocab_size,
                            index_to_char=index_to_char,
                            char_to_index=char_to_index,
                            seed_index=char_to_index[demo_seed_char],
                            vocab=vocab_words,
                            use_word_segmentation=use_word_segmentation,
                            use_relu=False,
                            rng=confirm_rng,
                            corpus_text=text,
                            prompt_len=sequence_length,
                        )
                        confirmed_err = max(word_err, confirm_err)
                    if confirmed_err < best_word_err:
                        best_word_err = confirmed_err
                        best_iter = iteration
                        best_state = copy.deepcopy(weights)
                    if confirmed_err < (best_progress_word_err - stall_min_delta):
                        best_progress_word_err = confirmed_err
                        stall_evals_since_progress = 0
                    else:
                        stall_evals_since_progress += 1
                else:
                    stall_evals_since_progress += 1
                if word_err <= stop_threshold:
                    target_met_streak += 1
                else:
                    target_met_streak = 0
                if target_met_streak >= early_stop_patience:
                    stop_name = "word-class error" if word_objective else "word error"
                    print(
                        f"early stop at iter {iteration}: "
                        f"{stop_name} <= {100.0 * stop_threshold:.2f}% "
                        f"for {early_stop_patience * 100} iterations",
                    )
                    break
                if (
                    stall_patience_evals > 0
                    and iteration >= stall_min_iter
                    and stall_evals_since_progress >= stall_patience_evals
                ):
                    print(
                        f"plateau stop at iter {iteration}: no >= {100.0 * stall_min_delta:.2f}% "
                        f"word-error improvement for {stall_patience_evals} evals"
                    )
                    break

            if iteration == 0:
                if word_objective:
                    demo_pred_before = model.predict_class_names(demo_snippet_t, output_classes)
                    sample_before_text = demo_snippet
                    demo_before = demo_snippet
                else:
                    sample_before_text = rollout_text[:50]
                    demo_before = rollout_text[:50]
                demo_rng_seed = METRIC_RNG_BASE

        data_pointer += sequence_length
        iteration += 1

    if args.save_learning_snaps:
        from rnn.learning_snaps import save_learning_snap
        last_err = float(metric_word_error_frac[-1]) if metric_word_error_frac else float("nan")
        live = model.numpy_weights()
        if iteration not in _learning_saved_iters:
            extra = {
                "sequence_length": np.array(sequence_length, dtype=np.int32),
                "vocab_words": np.array(sorted(vocab_words)),
                "dale_law": np.array(False),
                "use_relu": np.array(False),
                "objective": np.array(args.objective),
                "output_size": np.array(n_output, dtype=np.int32),
            }
            if word_objective:
                extra["output_classes"] = np.array(output_classes)
            save_learning_snap(
                args.model,
                iteration=iteration,
                weights=live,
                chars=unique_chars,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                word_err=last_err,
                smooth_loss=float(smooth_loss),
                extra=extra,
            )
            _learning_saved_iters.add(iteration)
        print(f"learning snaps: {len(_learning_saved_iters)} files", flush=True)

    if best_state is not None and best_iter >= min_checkpoint_iter:
        stop_name = "word-class error" if word_objective else "word error"
        print(
            f"using checkpoint from iter {best_iter} "
            f"({100.0 * best_word_err:.2f}% {stop_name}, best seen)",
        )
        model.load_numpy_weights(best_state)
    else:
        print(f"keeping final weights (target {100.0 * stop_threshold:.2f}% word error was not reached)")

    final_weights = model.numpy_weights()
    if word_objective:
        demo_pred_after = model.predict_class_names(demo_snippet_t, output_classes)
        sample_after_text = demo_snippet
        demo_after_text = demo_snippet
        final_ce, final_word_err = model.eval_class_metrics(val_indices_t, val_word_ids)
        demo_word_error_frac = final_word_err
        print(
            f"final word-class error (val, teacher-forced): {100.0 * final_word_err:.2f}% "
            f"(CE {final_ce:.3f}/token)"
        )
    else:
        final_rng = np.random.default_rng(METRIC_RNG_BASE + iteration)
        final_word_err, final_letter_valid, rollout_text = stochastic_word_validity_metrics(
            final_weights,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            index_to_char=index_to_char,
            char_to_index=char_to_index,
            seed_index=char_to_index[demo_seed_char],
            vocab=vocab_words,
            use_word_segmentation=use_word_segmentation,
            use_relu=False,
            rng=final_rng,
            corpus_text=text,
            prompt_len=sequence_length,
        )
        sample_after_text = rollout_text[:50]
        demo_after_text = rollout_text[:50]
        demo_word_error_frac = invalid_word_fraction(
            rollout_text, vocab_words, spaced=not use_word_segmentation, trim_edges=True,
        )
        print(f"final word error rate: {100.0 * final_word_err:.2f}%")

    model_out = args.model
    model_out_parent = os.path.dirname(model_out)
    if model_out_parent:
        os.makedirs(model_out_parent, exist_ok=True)

    np.savez(
        model_out,
        **final_weights,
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
        best_metric_iter=np.array(best_iter, dtype=np.int32),
        best_metric_word_error_frac=np.array(best_word_err, dtype=np.float64),
        vocab_words=np.array(sorted(vocab_words)),
        sample_before=np.array(sample_before_text),
        sample_after=np.array(sample_after_text),
        demo_snippet=np.array(demo_snippet),
        demo_before=np.array(demo_before),
        demo_after=np.array(demo_after_text),
        demo_word_error_frac=np.array(demo_word_error_frac, dtype=np.float64),
        demo_rng_seed=np.array(demo_rng_seed, dtype=np.int64),
        demo_seed_char=np.array(demo_seed_char),
        dale_law=np.array(False),
        use_relu=np.array(False),
        e_fraction=np.array(0.0),
        dale_sign=np.array([]),
        timestep_noise_std=np.array(0.0, dtype=np.float64),
        objective=np.array(args.objective),
        output_size=np.array(n_output, dtype=np.int32),
        output_classes=np.array(output_classes),
        demo_pred_before=np.array(demo_pred_before if demo_pred_before is not None else []),
        demo_pred_after=np.array(demo_pred_after if demo_pred_after is not None else []),
        trainer=np.array("torch"),
        device=np.array(str(device)),
    )
    print(f"saved trained model to {model_out}")


if __name__ == "__main__":
    main()