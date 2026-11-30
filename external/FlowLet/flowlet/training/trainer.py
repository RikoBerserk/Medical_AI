import os
import time
from contextlib import nullcontext

import wandb
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from ..utils.logging_utils import get_logger
from ..evaluation import visualize_flow_generation, visualize_multi_condition_samples

logger = get_logger(__name__)


def _unwrap_flow_net(flow_net):
    """Return the underlying module, removing DDP and/or torch.compile wrappers."""
    module = flow_net
    if isinstance(module, DDP):
        module = module.module
    if hasattr(module, "_orig_mod"):
        module = module._orig_mod
    return module


def train_wavelet_flow_matching(
    wfm_model,
    train_loader,
    val_loader,
    num_epochs,
    lr,
    use_wandb,
    checkpoint_dir,
    resume_from_path_arg,
    early_stop_patience,
    model_output_size,
    condition_ranges,
    grad_clip_norm=1.0,
    device=None,
    viz_every=1,
    gradient_accumulation_steps=1,
):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_cuda = device.type == "cuda"
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    is_main_process = rank == 0

    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1")

    wfm_model.to(device)

    # Wrap only the trainable U-Net. WaveletFlowMatching.loss() calls flow_net internally.
    if distributed:
        device_id = device.index
        wfm_model.flow_net = DDP(
            wfm_model.flow_net,
            device_ids=[device_id],
            output_device=device_id,
            broadcast_buffers=False,
	    find_unused_parameters=True,
        )

    optimizer = torch.optim.AdamW(
        wfm_model.flow_net.parameters(),
        lr=lr,
        weight_decay=1e-5,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=1e-7,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    ckpt_path = os.path.join(checkpoint_dir, "fmw_best.pth")
    last_ckpt_path = os.path.join(checkpoint_dir, "fmw_last.pth")

    if is_main_process:
        os.makedirs(checkpoint_dir, exist_ok=True)
    if distributed:
        dist.barrier()

    # ============================================================
    # RESUME / FINE-TUNING CHECKPOINT
    # ============================================================
    resume_path_to_load = None

    if resume_from_path_arg:
        if os.path.isfile(resume_from_path_arg):
            resume_path_to_load = resume_from_path_arg
            if is_main_process:
                logger.info(f"Resume training explicitly requested from: {resume_path_to_load}")
        else:
            if is_main_process:
                logger.error(
                    f"Specified resume checkpoint not found: {resume_from_path_arg}. "
                    "Starting training from scratch."
                )

    if resume_path_to_load:
        try:
            if is_main_process:
                logger.info(f"Loading FlowLet checkpoint from {resume_path_to_load}")

            ckpt = torch.load(resume_path_to_load, map_location=device)

            if "flow_net_state_dict" not in ckpt:
                raise KeyError("flow_net_state_dict not found in checkpoint.")

            # Checkpoints are always saved unwrapped.
            _unwrap_flow_net(wfm_model.flow_net).load_state_dict(
                ckpt["flow_net_state_dict"]
            )

            if is_main_process:
                logger.info("FlowLet model weights loaded successfully.")

            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])

                if "scaler_state_dict" in ckpt:
                    scaler.load_state_dict(ckpt["scaler_state_dict"])

                if "scheduler_state_dict" in ckpt:
                    try:
                        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                        if scheduler.T_max != num_epochs:
                            scheduler.T_max = num_epochs
                    except Exception as e:
                        if is_main_process:
                            logger.warning(
                                f"Could not load scheduler state: {e}. Using fresh scheduler."
                            )
                        scheduler = CosineAnnealingLR(
                            optimizer, T_max=num_epochs, eta_min=1e-7
                        )

                best_val_loss = ckpt.get("best_val_loss", float("inf"))
                start_epoch = ckpt.get("epoch", -1) + 1
                epochs_without_improvement = ckpt.get(
                    "epochs_without_improvement", 0
                )

                if is_main_process:
                    logger.info(
                        f"Standard resume from epoch {start_epoch}. "
                        f"Best Val Loss: {best_val_loss:.6f}. "
                        f"Patience: {epochs_without_improvement}"
                    )
            else:
                # Clean fine-tuning checkpoint: weights only.
                start_epoch = 0
                best_val_loss = float("inf")
                epochs_without_improvement = 0
                if is_main_process:
                    logger.info("Clean fine-tuning checkpoint detected.")
                    logger.info("Training state reset; using fresh optimizer/scheduler/scaler.")

        except Exception as e:
            if is_main_process:
                logger.error(
                    f"Failed to load FlowLet checkpoint {resume_path_to_load}: {e}. "
                    "Starting completely fresh.",
                    exc_info=True,
                )

            start_epoch = 0
            best_val_loss = float("inf")
            epochs_without_improvement = 0

            optimizer = torch.optim.AdamW(
                wfm_model.flow_net.parameters(),
                lr=lr,
                weight_decay=1e-5,
            )
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=num_epochs,
                eta_min=1e-7,
            )
            scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    total_params = sum(
        p.numel() for p in wfm_model.flow_net.parameters() if p.requires_grad
    )

    if is_main_process:
        logger.info(
            f"Starting Wavelet Flow Matching Training "
            f"({num_epochs} epochs from epoch {start_epoch})."
        )
        logger.info(
            f"Flowlet (U-Net) Trainable Params: {total_params:,}. LR={lr}."
        )
        logger.info(
            f"DDP={distributed}, world_size={world_size}, "
            f"gradient_accumulation_steps={gradient_accumulation_steps}, "
            f"local_batch_size={getattr(train_loader, 'batch_size', 'unknown')}"
        )

    # W&B must only be active on rank 0.
    use_wandb_rank = bool(use_wandb and is_main_process)
    if use_wandb_rank:
        wandb.watch(_unwrap_flow_net(wfm_model.flow_net), log_freq=500)

    global_step = start_epoch * len(train_loader)

    # ============================================================
    # TRAINING LOOP
    # ============================================================
    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()

        # Important for DistributedSampler shuffling.
        if distributed and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        wfm_model.flow_net.train()

        train_loss_sum = 0.0
        train_samples = 0

        train_pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{num_epochs} [FlowLet Train]",
            leave=False,
            disable=not is_main_process,
        )

        optimizer.zero_grad(set_to_none=True)

        num_batches = len(train_loader)

        for step, batch in enumerate(train_pbar):
            global_step += 1

            if batch is None:
                if is_main_process:
                    logger.warning(f"Skipping step {step} due to data loading error.")
                continue

            batch_wavelet, conditions_dict = batch
            batch_wavelet = batch_wavelet.to(device, non_blocking=True)
            conditions_dict = (
                {k: v.to(device, non_blocking=True) for k, v in conditions_dict.items()}
                if conditions_dict else {}
            )

            batch_size = batch_wavelet.size(0)
            train_samples += batch_size

            # Step optimizer every N micro-batches, or on the final partial group.
            should_step = (
                ((step + 1) % gradient_accumulation_steps == 0)
                or (step + 1 == num_batches)
            )

            # Avoid unnecessary DDP gradient synchronization on intermediate micro-batches.
            sync_context = (
                nullcontext()
                if (not distributed or should_step)
                else wfm_model.flow_net.no_sync()
            )

            with sync_context:
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    raw_loss = wfm_model.loss(
                        batch_wavelet,
                        conditions_dict,
                        global_step,
                        use_wandb_rank,
                    )

                    if torch.isinf(raw_loss) or torch.isnan(raw_loss):
                        if is_main_process:
                            logger.error(
                                f"Epoch {epoch+1}, Step {step}: "
                                f"Encountered {raw_loss.item()} loss. Skipping step."
                            )
                        optimizer.zero_grad(set_to_none=True)
                        if use_cuda:
                            torch.cuda.empty_cache()
                        continue

                    # Divide so accumulated gradients represent the mean over micro-batches.
                    loss = raw_loss / gradient_accumulation_steps

                scaler.scale(loss).backward()

            train_loss_sum += raw_loss.detach().item() * batch_size

            grad_norm_value = None
            if should_step:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    wfm_model.flow_net.parameters(),
                    max_norm=grad_clip_norm,
                )
                grad_norm_value = grad_norm.item()

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if is_main_process:
                postfix = {"loss": f"{raw_loss.item():.6f}"}
                if grad_norm_value is not None:
                    postfix["grad"] = f"{grad_norm_value:.4f}"
                    postfix["scale"] = scaler.get_scale()
                train_pbar.set_postfix(postfix)

                if (
                    use_wandb_rank
                    and grad_norm_value is not None
                    and global_step % 100 == 0
                ):
                    wandb.log(
                        {"train/grad_norm": grad_norm_value},
                        step=global_step,
                    )

        # Sum loss numerator and sample count over all ranks.
        train_stats = torch.tensor(
            [train_loss_sum, float(train_samples)],
            device=device,
            dtype=torch.float64,
        )
        if distributed:
            dist.all_reduce(train_stats, op=dist.ReduceOp.SUM)

        global_train_samples = int(train_stats[1].item())
        train_loss_epoch = (
            train_stats[0].item() / global_train_samples
            if global_train_samples > 0 else float("inf")
        )

        # ========================================================
        # VALIDATION
        # ========================================================
        wfm_model.flow_net.eval()

        val_loss_sum = 0.0
        val_samples = 0

        val_pbar = tqdm(
            val_loader,
            desc=f"Epoch {epoch+1}/{num_epochs} [FlowLet Valid]",
            leave=False,
            disable=not is_main_process,
        )

        with torch.no_grad():
            for batch in val_pbar:
                if batch is None:
                    continue

                batch_wavelet, conditions_dict = batch
                batch_wavelet = batch_wavelet.to(device, non_blocking=True)
                conditions_dict = (
                    {k: v.to(device, non_blocking=True) for k, v in conditions_dict.items()}
                    if conditions_dict else {}
                )

                batch_size = batch_wavelet.size(0)

                with torch.amp.autocast("cuda", enabled=use_cuda):
                    val_loss = wfm_model.loss(
                        batch_wavelet,
                        conditions_dict,
                        global_step,
                        use_wandb=False,
                    )

                if torch.isinf(val_loss) or torch.isnan(val_loss):
                    if is_main_process:
                        logger.warning(
                            f"Epoch {epoch+1}: encountered {val_loss.item()} "
                            "during validation; skipping batch."
                        )
                    continue

                val_samples += batch_size
                val_loss_sum += val_loss.item() * batch_size

                if is_main_process:
                    val_pbar.set_postfix({"val_loss": f"{val_loss.item():.6f}"})

        val_stats = torch.tensor(
            [val_loss_sum, float(val_samples)],
            device=device,
            dtype=torch.float64,
        )
        if distributed:
            dist.all_reduce(val_stats, op=dist.ReduceOp.SUM)

        global_val_samples = int(val_stats[1].item())
        val_loss_epoch = (
            val_stats[0].item() / global_val_samples
            if global_val_samples > 0 else float("inf")
        )

        epoch_time = time.time() - epoch_start_time
        samples_per_sec = (
            global_train_samples / epoch_time if epoch_time > 0 else 0
        )
        current_lr = scheduler.get_last_lr()[0]

        if is_main_process:
            logger.info(
                f"FlowLet E{epoch+1}/{num_epochs} "
                f"[{epoch_time:.1f}s, {samples_per_sec:.1f} spl/s] "
                f"| Train Loss: {train_loss_epoch:.6f}, "
                f"Val Loss: {val_loss_epoch:.6f}, "
                f"LR: {current_lr:.6e}"
            )

        if use_wandb_rank:
            log_dict = {
                "epoch": epoch + 1,
                "flow_train_loss": train_loss_epoch,
                "flow_val_loss": val_loss_epoch,
                "flow_learning_rate": current_lr,
                "flow_epoch_time": epoch_time,
                "flow_samples_per_sec": samples_per_sec,
                "scaler_scale": scaler.get_scale(),
            }

            # Avoid visualization here under DDP: rank 0 has only a shard of val_loader
            # and generation can invoke the DDP-wrapped network without peer participation.
            if not distributed and (
                (epoch + 1) % viz_every == 0 or epoch == num_epochs - 1
            ):
                try:
                    visualize_flow_generation(
                        wfm_model,
                        val_loader,
                        model_output_size,
                        use_wandb=True,
                        epoch_num=epoch + 1,
                    )
                    visualize_multi_condition_samples(
                        wfm_model,
                        num_samples=1,
                        model_output_size=model_output_size,
                        wandb_log=True,
                        condition_ranges=condition_ranges,
                        epoch_num=epoch + 1,
                    )
                except Exception as e:
                    logger.error(
                        f"Error during visualization logging: {e}",
                        exc_info=True,
                    )

            wandb.log(log_dict, step=global_step)

        scheduler.step()

        # ========================================================
        # CHECKPOINTS - RANK 0 ONLY
        # ========================================================
        improved = val_loss_epoch < best_val_loss

        if improved:
            best_val_loss = val_loss_epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if is_main_process:
            model_state_dict = _unwrap_flow_net(wfm_model.flow_net).state_dict()

            checkpoint = {
                "epoch": epoch,
                "flow_net_state_dict": model_state_dict,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val_loss,
                "epochs_without_improvement": epochs_without_improvement,
            }

            try:
                torch.save(checkpoint, last_ckpt_path)
            except Exception as e:
                logger.error(
                    f"Failed to save last checkpoint at epoch {epoch+1}: {e}",
                    exc_info=True,
                )

            if improved:
                try:
                    torch.save(checkpoint, ckpt_path)
                    logger.info(
                        f"Saved best FlowLet model checkpoint "
                        f"(Epoch {epoch+1}, Val Loss: {best_val_loss:.6f})"
                    )
                except Exception as e:
                    logger.error(
                        f"Failed to save best checkpoint at epoch {epoch+1}: {e}",
                        exc_info=True,
                    )
            else:
                logger.info(
                    f"No FlowLet improvement for {epochs_without_improvement} epochs."
                )

        should_stop = (
            early_stop_patience > 0
            and epochs_without_improvement >= early_stop_patience
        )

        # All ranks have identical reduced val loss, so this should agree.
        stop_tensor = torch.tensor(
            [1 if should_stop else 0],
            device=device,
            dtype=torch.int32,
        )
        if distributed:
            dist.broadcast(stop_tensor, src=0)

        if stop_tensor.item() == 1:
            if is_main_process:
                logger.info(
                    f"Early stopping FlowLet training at epoch {epoch+1} "
                    f"after {early_stop_patience} epochs without improvement."
                )
            break

        if distributed:
            dist.barrier()

    if is_main_process:
        logger.info("FlowLet Training finished.")

    if distributed:
        dist.barrier()

    # ============================================================
    # LOAD BEST MODEL ON ALL RANKS
    # ============================================================
    if os.path.exists(ckpt_path):
        if is_main_process:
            logger.info(f"Loading best FlowLet model from {ckpt_path}")

        try:
            ckpt = torch.load(ckpt_path, map_location=device)
            _unwrap_flow_net(wfm_model.flow_net).load_state_dict(
                ckpt["flow_net_state_dict"]
            )

            if is_main_process:
                loaded_epoch = ckpt.get("epoch", -1) + 1
                loaded_loss = ckpt.get("best_val_loss", float("nan"))
                logger.info(
                    f"Loaded best FlowLet model "
                    f"(Epoch {loaded_epoch}, Val Loss: {loaded_loss:.6f})"
                )
        except Exception as e:
            if is_main_process:
                logger.error(
                    f"Failed to load best model from {ckpt_path}: {e}. "
                    "Using last state.",
                    exc_info=True,
                )
    elif is_main_process:
        logger.warning(
            "Could not find best FlowLet checkpoint after training. Using last state."
        )

    if distributed:
        dist.barrier()
