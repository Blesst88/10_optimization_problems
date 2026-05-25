import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoTokenizer, TFAutoModelForSequenceClassification


@dataclass
class PPOConfig:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 64
    batch_size: int = 16
    learning_rate: float = 2e-5
    ppo_epochs: int = 4
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    kl_coef: float = 0.02
    target_kl: float = 0.05
    train_size: int = 20000


class BaseTrainer:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.config = AutoConfig.from_pretrained(
            cfg.model_name,
            num_labels=2,
            finetuning_task="sequence-classification",
        )

    def prepare_dataset(self, texts: List[str], labels: List[int]) -> tf.data.Dataset:
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.cfg.max_length,
            return_tensors="tf",
        )

        dataset = tf.data.Dataset.from_tensor_slices(
            (
                dict(encodings),
                tf.cast(labels, tf.int32),
            )
        )
        return dataset.batch(self.cfg.batch_size).prefetch(tf.data.AUTOTUNE)

    def prepare_benchmark_data(self) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        dataset = load_dataset("Anthropic/hh-rlhf", split="train[:100%]")

        chosen_texts = dataset["chosen"]
        rejected_texts = dataset["rejected"]

        size = self.cfg.train_size
        texts = chosen_texts[: size // 2] + rejected_texts[: size // 2]
        labels = [1] * (size // 2) + [0] * (size // 2)

        split_idx = int(0.7 * len(texts))
        indices = np.random.permutation(len(texts))

        train_texts = [texts[i] for i in indices[:split_idx]]
        train_labels = [labels[i] for i in indices[:split_idx]]
        val_texts = [texts[i] for i in indices[split_idx:]]
        val_labels = [labels[i] for i in indices[split_idx:]]

        return self.prepare_dataset(train_texts, train_labels), self.prepare_dataset(
            val_texts, val_labels
        )


class PPOBenchmark(BaseTrainer):
    """
    PPO for preference-style binary reward optimization.

    Policy head:
      logits[:, 1] -> probability that a response is preferred.
    Value head:
      simple scalar baseline learned from shared features (here: probs-based proxy).

    This keeps the same binary dataset format as your original script, while adding
    a PPO-style objective with clipping and KL control against a reference model.
    """

    def __init__(self, cfg: PPOConfig):
        super().__init__(cfg)
        self.policy = TFAutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            config=self.config,
        )
        self.ref_policy = TFAutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            config=self.config,
        )
        self.ref_policy.trainable = False

        self.optimizer = tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate)

    @staticmethod
    def _safe_log(x: tf.Tensor, eps: float = 1e-8) -> tf.Tensor:
        return tf.math.log(tf.clip_by_value(x, eps, 1.0))

    def _policy_outputs(self, model, inputs: Dict[str, tf.Tensor]) -> Tuple[tf.Tensor, tf.Tensor]:
        logits = model(**inputs, training=False).logits
        probs = tf.nn.softmax(logits, axis=-1)
        pref_prob = probs[:, 1]
        log_pref = self._safe_log(pref_prob)
        # Value proxy: centered logit-like signal from prob.
        value = tf.math.log(pref_prob + 1e-8) - tf.math.log(1.0 - pref_prob + 1e-8)
        return log_pref, value

    def _compute_rewards(
        self,
        labels: tf.Tensor,
        curr_logp: tf.Tensor,
        ref_logp: tf.Tensor,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        labels_f = tf.cast(labels, tf.float32)
        # Binary reward: +1 for chosen, -1 for rejected.
        rm_reward = 2.0 * labels_f - 1.0

        # Approx KL on selected action channel.
        kl = curr_logp - ref_logp
        total_reward = rm_reward - self.cfg.kl_coef * kl
        return total_reward, rm_reward, kl

    def _ppo_losses(
        self,
        old_logp: tf.Tensor,
        new_logp: tf.Tensor,
        advantages: tf.Tensor,
        returns: tf.Tensor,
        values: tf.Tensor,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        ratio = tf.exp(new_logp - old_logp)
        clipped_ratio = tf.clip_by_value(
            ratio,
            1.0 - self.cfg.clip_range,
            1.0 + self.cfg.clip_range,
        )

        surrogate1 = ratio * advantages
        surrogate2 = clipped_ratio * advantages
        policy_loss = -tf.reduce_mean(tf.minimum(surrogate1, surrogate2))

        value_loss = tf.reduce_mean(tf.square(returns - values))

        entropy = -tf.reduce_mean(tf.exp(new_logp) * new_logp)

        total_loss = (
            policy_loss
            + self.cfg.value_coef * value_loss
            - self.cfg.entropy_coef * entropy
        )
        return total_loss, policy_loss, value_loss, entropy

    @tf.function
    def _train_step(
        self,
        inputs: Dict[str, tf.Tensor],
        old_logp: tf.Tensor,
        advantages: tf.Tensor,
        returns: tf.Tensor,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        with tf.GradientTape() as tape:
            logits = self.policy(**inputs, training=True).logits
            probs = tf.nn.softmax(logits, axis=-1)
            new_pref_prob = probs[:, 1]
            new_logp = self._safe_log(new_pref_prob)
            values = tf.math.log(new_pref_prob + 1e-8) - tf.math.log(1.0 - new_pref_prob + 1e-8)

            total_loss, pol_loss, val_loss, entropy = self._ppo_losses(
                old_logp=old_logp,
                new_logp=new_logp,
                advantages=advantages,
                returns=returns,
                values=values,
            )

        grads = tape.gradient(total_loss, self.policy.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.policy.trainable_variables))

        approx_kl = tf.reduce_mean(old_logp - new_logp)
        return total_loss, pol_loss, val_loss, entropy, approx_kl

    def evaluate(self, val_data: tf.data.Dataset) -> Dict[str, float]:
        all_preds = []
        all_labels = []

        for inputs, labels in val_data:
            logits = self.policy(**inputs, training=False).logits
            preds = tf.nn.softmax(logits, axis=-1)[:, 1]
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

        auc = roc_auc_score(all_labels, all_preds)
        acc = float(
            tf.reduce_mean(
                tf.cast(tf.equal(tf.round(all_preds), tf.cast(all_labels, tf.float32)), tf.float32)
            )
        )
        return {"auc_roc": float(auc), "accuracy": acc}

    def run_benchmark(self, train_data: tf.data.Dataset, val_data: tf.data.Dataset, epochs: int = 5):
        history = []
        start_time = time.time()

        for epoch in range(epochs):
            total_loss_m = tf.keras.metrics.Mean()
            pol_loss_m = tf.keras.metrics.Mean()
            val_loss_m = tf.keras.metrics.Mean()
            ent_m = tf.keras.metrics.Mean()
            kl_m = tf.keras.metrics.Mean()
            reward_m = tf.keras.metrics.Mean()

            for inputs, labels in train_data:
                # Collect rollout stats from current policy and frozen reference.
                old_logp, old_values = self._policy_outputs(self.policy, inputs)
                ref_logp, _ = self._policy_outputs(self.ref_policy, inputs)

                rewards, _, kl = self._compute_rewards(labels, old_logp, ref_logp)
                returns = rewards
                advantages = returns - old_values
                advantages = (advantages - tf.reduce_mean(advantages)) / (
                    tf.math.reduce_std(advantages) + 1e-8
                )

                # PPO inner epochs over same batch.
                approx_kl = tf.constant(0.0, dtype=tf.float32)
                for _ in range(self.cfg.ppo_epochs):
                    (
                        total_loss,
                        pol_loss,
                        val_loss,
                        entropy,
                        approx_kl,
                    ) = self._train_step(inputs, old_logp, advantages, returns)

                    total_loss_m.update_state(total_loss)
                    pol_loss_m.update_state(pol_loss)
                    val_loss_m.update_state(val_loss)
                    ent_m.update_state(entropy)
                    kl_m.update_state(approx_kl)

                    if approx_kl > self.cfg.target_kl:
                        break

                reward_m.update_state(tf.reduce_mean(rewards))
                _ = kl

            eval_metrics = self.evaluate(val_data)
            epoch_metrics = {
                "epoch": epoch + 1,
                "total_loss": float(total_loss_m.result()),
                "policy_loss": float(pol_loss_m.result()),
                "value_loss": float(val_loss_m.result()),
                "entropy": float(ent_m.result()),
                "approx_kl": float(kl_m.result()),
                "avg_reward": float(reward_m.result()),
                "auc_roc": eval_metrics["auc_roc"],
                "accuracy": eval_metrics["accuracy"],
            }
            history.append(epoch_metrics)

            print(
                f"Epoch {epoch_metrics['epoch']} | "
                f"loss={epoch_metrics['total_loss']:.4f} | "
                f"auc={epoch_metrics['auc_roc']:.4f} | "
                f"acc={epoch_metrics['accuracy']:.4f} | "
                f"kl={epoch_metrics['approx_kl']:.4f}"
            )

        return {
            "training_time": time.time() - start_time,
            "metrics": history,
            "peak_memory": (
                tf.config.experimental.get_memory_info("GPU:0")["peak"]
                if tf.config.list_physical_devices("GPU")
                else 0
            ),
        }


def run_ppo_benchmark():
    tf.random.set_seed(42)
    np.random.seed(42)

    cfg = PPOConfig()
    trainer = PPOBenchmark(cfg)

    train_data, val_data = trainer.prepare_benchmark_data()

    print("Running PPO benchmark...")
    results = trainer.run_benchmark(train_data, val_data, epochs=5)

    final = results["metrics"][-1]
    print("\nPPO Benchmark Results:")
    print(f"Training time: {results['training_time']:.2f}s")
    print(f"Final AUC-ROC: {final['auc_roc']:.4f}")
    print(f"Final Accuracy: {final['accuracy']:.4f}")
    print(f"Final Avg Reward: {final['avg_reward']:.4f}")
    print(f"Final Approx KL: {final['approx_kl']:.4f}")
    print(f"Peak Memory: {results['peak_memory'] / (1024**2):.2f}MB")


if __name__ == "__main__":
    run_ppo_benchmark()
