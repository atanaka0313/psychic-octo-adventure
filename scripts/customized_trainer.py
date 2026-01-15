from transformers import GenerationConfig
import datetime
from datetime import timezone
from transformers import (
    TrainerCallback,
    TrainerState,
    TrainerControl,
)
import os
from typing import Callable, Optional, Dict, List, Deque
import shutil
import json
import time
from transformers.trainer_utils import is_main_process
import wandb
import torch
from state_manager import get_state, set_state
import numpy as np
from collections import deque

MAX_TRIES = 9
# Improved constants
MIN_IMPROVEMENT_THRESHOLD = 0.001  # Minimum relative improvement to consider checkpoint
TOP_K_CHECKPOINTS = 3  # Keep top K checkpoints instead of just best
LOSS_PLATEAU_PATIENCE = 5  # Steps without improvement before considering plateau
ADAPTIVE_EVAL_MULTIPLIER = 1.5  # Increase eval frequency near deadline
DEADLINE_SAFETY_SECONDS = 120  # Always keep at least this much slack before end_time
DEFAULT_EVAL_SECONDS = 6 * 60  # Conservative until we measure real eval time
DEFAULT_SAVE_SECONDS = 8 * 60  # Conservative until we measure real checkpoint+submit time

MIS_MATCH_VOCAB_SIZE_MODELS = [
    'NousResearch/Nous-Capybara-7B-V1',
    'berkeley-nest/Starling-LM-7B-alpha',
    'NousResearch/Hermes-2-Theta-Llama-3-8B',
    'MNC-Jihun/Mistral-7B-AO-u0.5-b2-ver0.4'
]

ERROR_GENERATION_CONFIG_MODELS = [
    "lmsys/vicuna-7b-v1.5", 
    "lmsys/vicuna-13b-v1.5",
    "NousResearch/Nous-Hermes-llama-2-7b", 
    "defog/llama-3-sqlcoder-8b"
]

LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))

print(f"LOCAL_RANK: {LOCAL_RANK} in customized_trainer_improved.py", flush=True)
    

class ImprovedEvalSaveCallback(TrainerCallback):
    def __init__(
        self,
        function_when_to_evaluate: Callable,
        submission_dir: str,
        output_dir: str,
        original_model_name: str,
        max_steps: int = -1,
        checking_step: int = 100,
        total_steps_all_epochs: int = -1,
        end_time: str = "",
        checking_mode: str = "none"
    ):
        self.function_when_to_evaluate = function_when_to_evaluate
        self.submission_dir = submission_dir
        self.current_best_loss = None
        # IMPROVEMENT: Track top-k checkpoints instead of just best
        self.top_checkpoints: List[Dict] = []  # List of {step, loss} dicts, sorted by loss
        self.update_best_checkpoint = False
        self.output_dir = output_dir
        self.original_model_name = original_model_name
        self.max_steps = max_steps
        self.has_checkpoint = False
        self.save_only = False
        self.checking_step = checking_step
        self.total_steps_all_epochs = total_steps_all_epochs
        self.checking_mode = checking_mode
        self.end_time = end_time
        
        # IMPROVEMENT: Loss tracking for early stopping
        self.recent_losses = deque(maxlen=10)  # Track recent losses
        self.best_loss_seen = float('inf')
        self.steps_since_improvement = 0
        
        # IMPROVEMENT: Adaptive time estimation
        self.time_estimates = deque(maxlen=5)  # Track last 5 time estimates

        # IMPROVEMENT: Measure real wall-times to make deadline decisions safer
        self._eval_trigger_time: Optional[float] = None
        self._save_trigger_time: Optional[float] = None
        self._eval_wall_times: Deque[float] = deque(maxlen=3)
        self._save_wall_times: Deque[float] = deque(maxlen=3)  # checkpoint-save + submission update
        
    def compute_loss(self, state: TrainerState, metrics):
        return metrics.get("eval_loss", None)

    def _remaining_seconds(self) -> Optional[float]:
        """Return seconds until end_time (UTC), or None if end_time isn't set/parseable."""
        if not self.end_time:
            return None
        try:
            end_time_obj = datetime.datetime.strptime(self.end_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except Exception as e:
            print(f"Warning: failed to parse end_time='{self.end_time}': {e}", flush=True)
            return None
        now = datetime.datetime.now(timezone.utc)
        return (end_time_obj - now).total_seconds()

    def _estimate_eval_seconds(self) -> float:
        if self._eval_wall_times:
            return float(np.mean(self._eval_wall_times))
        return float(DEFAULT_EVAL_SECONDS)

    def _estimate_save_seconds(self) -> float:
        if self._save_wall_times:
            return float(np.mean(self._save_wall_times))
        return float(DEFAULT_SAVE_SECONDS)

    def _deadline_allows_eval_and_save(self) -> bool:
        remaining = self._remaining_seconds()
        if remaining is None:
            return True
        needed = self._estimate_eval_seconds() + self._estimate_save_seconds() + DEADLINE_SAFETY_SECONDS
        return remaining > needed

    def _safe_remove_path(self, path: str) -> None:
        if not os.path.lexists(path):
            return
        try:
            if os.path.islink(path) or os.path.isfile(path):
                os.unlink(path)
            else:
                shutil.rmtree(path)
        except Exception as e:
            print(f"Warning: failed to remove '{path}': {e}", flush=True)

    def _update_submission_dir(self, checkpoint_dir: str) -> None:
        """
        Update submission_dir to point to checkpoint_dir with minimal overhead.
        Mode selection:
          - SUBMISSION_UPDATE_MODE=auto (default): try hardlink -> symlink -> copy
          - SUBMISSION_UPDATE_MODE=hardlink|symlink|copy
        """
        mode = os.getenv("SUBMISSION_UPDATE_MODE", "auto").strip().lower()
        tmp_dir = f"{self.submission_dir}.tmp"

        def _finalize_tmp() -> None:
            self._safe_remove_path(self.submission_dir)
            os.rename(tmp_dir, self.submission_dir)

        # Try hardlink copytree into tmp (fast + atomic swap) when possible
        if mode in ("auto", "hardlink"):
            try:
                self._safe_remove_path(tmp_dir)
                shutil.copytree(checkpoint_dir, tmp_dir, copy_function=os.link)
                _finalize_tmp()
                return
            except Exception as e:
                if mode == "hardlink":
                    raise
                print(f"Hardlink submission update failed, falling back: {e}", flush=True)

        # Try symlink (fastest) - not strictly atomic, but very cheap
        if mode in ("auto", "symlink"):
            try:
                self._safe_remove_path(self.submission_dir)
                os.symlink(checkpoint_dir, self.submission_dir)
                return
            except Exception as e:
                if mode == "symlink":
                    raise
                print(f"Symlink submission update failed, falling back: {e}", flush=True)

        # Fallback to full copy (slowest)
        self._safe_remove_path(tmp_dir)
        shutil.copytree(checkpoint_dir, tmp_dir)
        _finalize_tmp()

    def _is_significant_improvement(self, new_loss: float, current_best: float) -> bool:
        """Check if improvement is significant (relative improvement)"""
        if current_best is None or current_best == float('inf'):
            return True
        relative_improvement = (current_best - new_loss) / abs(current_best)
        return relative_improvement >= MIN_IMPROVEMENT_THRESHOLD

    def _update_top_checkpoints(self, step: int, loss: float):
        """Maintain top-k checkpoints sorted by loss"""
        if loss is None:
            return
            
        checkpoint = {"step": step, "loss": loss}
        
        # Add to list
        self.top_checkpoints.append(checkpoint)
        
        # Sort by loss and keep only top-k
        self.top_checkpoints.sort(key=lambda x: x["loss"])
        self.top_checkpoints = self.top_checkpoints[:TOP_K_CHECKPOINTS]
        
        # Update best checkpoint info for backward compatibility
        if self.top_checkpoints:
            best = self.top_checkpoints[0]
            self.best_checkpoint_info = {"loss": best["loss"], "step": best["step"]}
            self.update_best_checkpoint = True

    def _check_loss_plateau(self, current_loss: float) -> bool:
        """Check if loss has plateaued (no improvement for N steps)"""
        if len(self.recent_losses) < LOSS_PLATEAU_PATIENCE:
            return False
        
        # Check if recent losses show no improvement
        recent_best = min(list(self.recent_losses)[-LOSS_PLATEAU_PATIENCE:])
        if current_loss >= recent_best * (1 + MIN_IMPROVEMENT_THRESHOLD):
            return True
        return False

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # Track recent training losses
        if state.log_history:
            last_log = state.log_history[-1]
            if "loss" in last_log:
                self.recent_losses.append(last_log["loss"])
                if last_log["loss"] < self.best_loss_seen:
                    self.best_loss_seen = last_log["loss"]
                    self.steps_since_improvement = 0
                else:
                    self.steps_since_improvement += 1

        # Check if the checking_step is reached
        if state.global_step == self.checking_step and self.checking_mode == "first_time":
            my_state = get_state()
            start_time_obj = datetime.datetime.strptime(my_state["train"]["start_time"], "%Y-%m-%d %H:%M:%S")
            start_train_time_obj = datetime.datetime.strptime(my_state["train"]["start_train_time"], "%Y-%m-%d %H:%M:%S")
            
            log_content = f"Checking the model at step: {state.global_step}"
            now = datetime.datetime.now(timezone.utc)  # IMPROVEMENT: Use UTC consistently
            start_time_obj = start_time_obj.replace(tzinfo=timezone.utc)
            start_train_time_obj = start_train_time_obj.replace(tzinfo=timezone.utc)
            
            preparation_time = (start_train_time_obj - start_time_obj).total_seconds()
            log_content += f"\nPreparation time: {preparation_time}"
            time_so_far = (now - start_time_obj).total_seconds()
            log_content += f"\nTime so far: {time_so_far}"
            
            # IMPROVEMENT: More robust time calculation with error handling
            if self.checking_step > 0:
                time_for_one_step = (now - start_train_time_obj).total_seconds() / self.checking_step
            else:
                time_for_one_step = 0
            log_content += f"\nTime for one step: {time_for_one_step}"
            
            log_content += f"\nTotal steps all epochs: {self.total_steps_all_epochs}"
            total_remaining_training_time = time_for_one_step * (self.total_steps_all_epochs - state.global_step)
            log_content += f"\nTotal remaining training time: {total_remaining_training_time}"
            
            end_time_obj = datetime.datetime.strptime(self.end_time, "%Y-%m-%d %H:%M:%S")
            end_time_obj = end_time_obj.replace(tzinfo=timezone.utc)
            total_remaining_time = (end_time_obj - now).total_seconds()
            log_content += f"\nTotal remaining time: {total_remaining_time}"
            
            # IMPROVEMENT: Adaptive buffer based on training progress
            # Use smaller buffer if we're early in training (more uncertainty)
            progress_ratio = state.global_step / max(self.total_steps_all_epochs, 1)
            adaptive_buffer = 12 * 60 * (1 + 0.5 * (1 - progress_ratio))  # 12-18 minutes
            max_var_time_sofar = 3 * 60
            
            n = (total_remaining_time - (time_so_far + total_remaining_training_time + adaptive_buffer)) / (time_so_far + max_var_time_sofar)
            n = int(n)
            
            # Store time estimate for adaptive learning
            self.time_estimates.append(time_for_one_step)
            
            my_state["check_details"] = {
                "now": str(now.strftime("%Y-%m-%d %H:%M:%S")),
                "start_time": str(start_time_obj.strftime("%Y-%m-%d %H:%M:%S")),
                "start_train_time": str(start_train_time_obj.strftime("%Y-%m-%d %H:%M:%S")),
                "checking_step": self.checking_step,
                "checking_mode": self.checking_mode,
                "estimation_of_steps": n,
                "preparation_time": preparation_time,
                "time_so_far": time_so_far,
                "time_for_one_step": time_for_one_step,
                "total_remaining_training_time": total_remaining_training_time,
                "total_remaining_time": total_remaining_time,
                "end_time": self.end_time,
            }
            if n > 0:
                log_content += f"\nEstimated number of steps to complete the training: {n}"
                control.should_training_stop = True
                control.should_save = False
                args.save_strategy = "no"
                last_log = state.log_history[-1]
                my_state["train"]["current_loss"] = last_log["loss"]
                my_state["mode"] = "continue"
                if n > MAX_TRIES:
                    n = MAX_TRIES
                log_content += f"\nFinal number: {n + 1}"
                my_state["next_runs"] = n + 1
            else:
                print(f"Time is not enough so we will finish the training", flush=True)
                my_state["mode"] = "finish"
            
            if is_main_process(LOCAL_RANK):
                set_state(my_state)
                print(log_content, flush=True)            
            return control
    
        elif state.global_step == self.checking_step and self.checking_mode == "second_time":
            log_content = f"Checking the model at step: {state.global_step} where check_mode=second_time"            
            my_state = get_state()
            current_loss = state.log_history[-1]["loss"]
            my_state["train"]["current_loss"] = current_loss
                
            control.should_training_stop = True

            current_is_the_best = False
            if my_state.get("runs"):
                current_min_loss = min([run["current_loss"] for run in my_state["runs"]])
                if current_loss <= current_min_loss:
                    if len(my_state["runs"]) + 1 == my_state["next_runs"]:
                        print(f"Current loss: {my_state['train']['current_loss']} is less than or equal to: {current_min_loss}", flush=True)
                        current_is_the_best = True
            else:
                # First run, always consider it best
                current_is_the_best = True
                    
            if current_is_the_best:
                control.should_training_stop = False
                my_state["mode"] = "finish"
            else:
                control.should_save = False
                args.save_strategy = "no"
            
            if is_main_process(LOCAL_RANK):
                set_state(my_state)
        
        # IMPROVEMENT: Adaptive evaluation frequency based on time remaining
        when_to_eval = self.function_when_to_evaluate(state.global_step)
        if when_to_eval["eval"]:
            print(f"Evaluating the model at step: {state.global_step} the reason: {when_to_eval['reason']}", flush=True)
            control.should_evaluate = True
            control.should_save = True
            self._eval_trigger_time = time.perf_counter()
            self._save_trigger_time = time.perf_counter()

            # IMPROVEMENT: Deadline guard — if we likely can't finish eval+save, switch to save-only.
            # This reduces the chance we miss the final submission due to an overlong eval.
            if not self._deadline_allows_eval_and_save():
                print(
                    f"Deadline guard: remaining={self._remaining_seconds()}s, "
                    f"est_eval={self._estimate_eval_seconds():.1f}s, est_save={self._estimate_save_seconds():.1f}s. "
                    f"Switching to save-only.",
                    flush=True,
                )
                control.should_evaluate = False
                self.save_only = True
            
            # IMPROVEMENT: Check if we should skip evaluation if loss is clearly worse
            if when_to_eval["reason"] in ["periodic", "epoch"]:
                if len(self.recent_losses) >= 3:
                    recent_avg = np.mean(list(self.recent_losses)[-3:])
                    if self.best_loss_seen != float('inf') and recent_avg > self.best_loss_seen * 1.1:
                        # Loss has increased significantly, might skip eval to save time
                        # But still save if we have no checkpoints
                        if self.has_checkpoint:
                            print(f"Skipping evaluation at step {state.global_step} - loss increased significantly", flush=True)
                            control.should_evaluate = False
                            control.should_save = False
                            return control
            
            if when_to_eval["reason"] == "end_time":
                if not self.has_checkpoint:
                    print(f"No checkpoint found, just save the model at step: {state.global_step}", flush=True)
                    control.should_evaluate = False
                    self.save_only = True
        return control


    def on_evaluate(
        self, args, state: TrainerState, control: TrainerControl, metrics, **kwargs
    ):
        self.save_only = False
        if self._eval_trigger_time is not None:
            dt = time.perf_counter() - self._eval_trigger_time
            self._eval_wall_times.append(dt)
            self._eval_trigger_time = None
        eval_loss = self.compute_loss(state, metrics)
        if state.global_step < 2:
            return 
        print(f"GO INTO CUSTOMIZED EVALUATE AT STEP: {state.global_step}", flush=True)
        
        if eval_loss is None:
            print(f"Warning: eval_loss is None at step {state.global_step}", flush=True)
            return
        
        # IMPROVEMENT: Use top-k checkpoint tracking
        current_best_loss = self.top_checkpoints[0]["loss"] if self.top_checkpoints else float('inf')
        
        if self._is_significant_improvement(eval_loss, current_best_loss):
            print(f"Updating the best checkpoint info at step: {state.global_step} with eval_loss: {eval_loss}", flush=True)
            self._update_top_checkpoints(state.global_step, eval_loss)
            self.update_best_checkpoint = True
        else:
            if self.top_checkpoints:
                print(f"At step: {state.global_step} The eval_loss: {eval_loss} is not significantly better than current best: {current_best_loss}, update_best_checkpoint={self.update_best_checkpoint}", flush=True)
            
            # IMPROVEMENT: Still update if it's in top-k
            if len(self.top_checkpoints) < TOP_K_CHECKPOINTS or eval_loss < self.top_checkpoints[-1]["loss"]:
                self._update_top_checkpoints(state.global_step, eval_loss)
                # Only mark for update if it's actually the best
                if eval_loss < current_best_loss:
                    self.update_best_checkpoint = True

    def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        
        if state.global_step == self.max_steps and self.max_steps != -1:
            print(f"Stop training because of max steps: {self.max_steps}", flush=True)
            control.should_training_stop = True
        
        self.has_checkpoint = True
        
        if not is_main_process(LOCAL_RANK):
            return 
            
        t0 = time.perf_counter()

        if self.save_only:
            print(f"Only save the model at step: {state.global_step}, no evaluation", flush=True)
            current_step = state.global_step
            self._update_submission_dir(os.path.join(self.output_dir, f"checkpoint-{current_step}"))
            self.update_best_checkpoint = False
            with open(os.path.join(self.submission_dir, "loss.txt"), "w") as f:
                f.write(f"{current_step},no_eval")
            
            self.save_only = False
            if self._save_trigger_time is not None:
                self._save_wall_times.append(time.perf_counter() - self._save_trigger_time)
                self._save_trigger_time = None
            else:
                self._save_wall_times.append(time.perf_counter() - t0)
            return 
            
        # IMPROVEMENT: Save best checkpoint from top-k list
        if (
            self.update_best_checkpoint
            and is_main_process(LOCAL_RANK)
            and self.top_checkpoints
        ):
            best_checkpoint = self.top_checkpoints[0]
            print(f"Copy the best checkpoint to the submission directory at step: {state.global_step} (best was at step {best_checkpoint['step']})", flush=True)
            best_eval_loss = best_checkpoint["loss"]
            self._update_submission_dir(os.path.join(self.output_dir, f"checkpoint-{best_checkpoint['step']}"))
            self.update_best_checkpoint = False
            with open(os.path.join(self.submission_dir, "loss.txt"), "w") as f:
                f.write(f"{best_checkpoint['step']},{best_eval_loss}")
            if self._save_trigger_time is not None:
                self._save_wall_times.append(time.perf_counter() - self._save_trigger_time)
                self._save_trigger_time = None
            else:
                self._save_wall_times.append(time.perf_counter() - t0)


class ImprovedGRPOCustomEvalSaveCallback(ImprovedEvalSaveCallback):
    def compute_loss(self, state: TrainerState, metrics):
        eval_loss = None
        if state.log_history:
            last_log_entry = state.log_history[-1]
            eval_loss = last_log_entry.get("eval_reward", None)
            print(f"choose eval_loss ({eval_loss}) as eval_reward from: last_log_entry: {last_log_entry}; \n metrics: {metrics}", flush=True)
        else:
            print(f"state.log_history is empty", flush=True)
            
        if eval_loss is not None:
            eval_loss = - eval_loss
            
        return eval_loss


def check_remaining_time_less_than_minutes(end_time: str, minutes: int) -> bool: 
    end_time = datetime.datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")
    end_time = end_time.replace(tzinfo=timezone.utc)
    now = datetime.datetime.now(timezone.utc)
    time_diff = end_time - now
    result = time_diff.total_seconds() < minutes * 60
    if result:
        print(f"*** current time: {now} end_time: {end_time} time_diff: {time_diff}", flush=True)
    return result


class ImprovedWhenToEvalHandler:
    def __init__(self, end_time: str, save_before_remaining_time: int = 3, periodic_save_steps: int = -1, steps_per_epoch: int = -1, max_steps: int = -1):
        self.save_before_remaining_time = save_before_remaining_time
        self.run_eval = False
        self.end_time = end_time
        self.periodic_save_steps = periodic_save_steps
        self.steps_per_epoch = steps_per_epoch
        self.max_steps = max_steps
        self.last_eval_step = 0
        self.adaptive_eval_interval = periodic_save_steps

    def __call__(self, global_step: int) -> dict:
        # IMPROVEMENT: Adaptive evaluation frequency - increase frequency near deadline
        if self.periodic_save_steps != -1:
            # Check time remaining and adjust eval frequency
            if check_remaining_time_less_than_minutes(self.end_time, self.save_before_remaining_time * 2):
                # Near deadline, evaluate more frequently
                adaptive_interval = max(self.periodic_save_steps // int(ADAPTIVE_EVAL_MULTIPLIER), 50)
                if global_step % adaptive_interval == 0 and global_step > 1 and global_step != self.last_eval_step:
                    self.last_eval_step = global_step
                    return {"eval": True, "reason": "periodic_adaptive"}
            else:
                # Normal frequency
                if global_step % self.periodic_save_steps == 0 and global_step > 1:
                    self.last_eval_step = global_step
                    return {"eval": True, "reason": "periodic"}
        
        if self.steps_per_epoch != -1 and global_step % self.steps_per_epoch == 0 and global_step > 1:
            return {"eval": True, "reason": "epoch"}
        
        if self.save_before_remaining_time > 0 and not self.run_eval:
            if check_remaining_time_less_than_minutes(self.end_time, self.save_before_remaining_time):
                print(f"***ALERT: The time is about to run out need to eval & save the model", flush=True)
                self.run_eval = True
                return {"eval": True, "reason": "end_time"}
        
        if self.max_steps != -1 and global_step == self.max_steps:
            print(f"Stop training because of max steps: {self.max_steps}", flush=True)
            return {"eval": True, "reason": "max_step"}

        return {"eval": False, "reason": "none"}


def set_generation_config(model_name, model):
    try:
        if model_name in ERROR_GENERATION_CONFIG_MODELS:
            model.generation_config = GenerationConfig(temperature=None, top_p=None)
    except Exception as e:
        print(f"Error setting generation config for model {model_name}: {e}")
        pass


def resize_if_needed(model_name, model, token_nums):
    try:
        if model_name in MIS_MATCH_VOCAB_SIZE_MODELS:
            model.resize_token_embeddings(token_nums)
    except Exception as e:
        print(f"Error resizing token embeddings for model {model_name}: {e}")
        pass


def init_wandb(train_request: Dict):
    return True
    task_id = train_request["task_id"]
    expected_repo_name = train_request["expected_repo_name"]
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_DIR"] = train_request["wandb_log_dir"]
    os.environ["WANDB_RUN_ID"] = f"{task_id}_{expected_repo_name}"
    os.environ["WANDB_NAME"] = f"{task_id}_{expected_repo_name}"
    if is_main_process(LOCAL_RANK):
        os.makedirs(train_request["wandb_log_dir"], exist_ok=True)
    return True
