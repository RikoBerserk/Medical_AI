#!/usr/bin/env python3

from pathlib import Path
import torch


# ============================================================
# PATH
# ============================================================

INPUT_CHECKPOINT = Path(
    "/mnt/data/Palmisano/Medical_AI/results/flowlet/"
    "FlowLet_ADNI_171_50ep_randomsplit/"
    "fmw_best_before_openneuro.pth"
)

OUTPUT_CHECKPOINT = Path(
    "/mnt/data/Palmisano/Medical_AI/results/flowlet/"
    "FlowLet_ADNI_171_50ep_randomsplit/"
    "fmw_finetune_clean.pth"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATE CLEAN FLOWLET FINE-TUNING CHECKPOINT")
    print("=" * 70)

    # --------------------------------------------------------
    # Check input
    # --------------------------------------------------------

    if not INPUT_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Checkpoint non trovato:\n{INPUT_CHECKPOINT}"
        )

    print(f"\nCheckpoint originale:\n{INPUT_CHECKPOINT}")

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    print("\nCaricamento checkpoint...")

    checkpoint = torch.load(
        INPUT_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Il checkpoint caricato non è un dizionario PyTorch."
        )

    print("\nChiavi presenti nel checkpoint originale:")

    for key in checkpoint.keys():
        print(f"  - {key}")

    # --------------------------------------------------------
    # Check model weights
    # --------------------------------------------------------

    model_key = "flow_net_state_dict"

    if model_key not in checkpoint:
        raise RuntimeError(
            f"La chiave '{model_key}' non è presente nel checkpoint.\n"
            f"Chiavi trovate: {list(checkpoint.keys())}"
        )

    print(
        f"\nPesi del modello trovati: {model_key}"
    )

    # --------------------------------------------------------
    # Create clean checkpoint
    # --------------------------------------------------------

    clean_checkpoint = {}

    # Manteniamo SOLO i pesi del modello addestrato su ADNI
    clean_checkpoint["flow_net_state_dict"] = (
        checkpoint["flow_net_state_dict"]
    )

    # --------------------------------------------------------
    # Reset training state
    # --------------------------------------------------------

    clean_checkpoint["epoch"] = 0

    # Qualunque validation loss reale sarà migliore di infinito
    clean_checkpoint["best_val_loss"] = float("inf")

    # Reset early stopping counter
    clean_checkpoint["epochs_without_improvement"] = 0

    # --------------------------------------------------------
    # Info su ciò che NON viene copiato
    # --------------------------------------------------------

    removed_keys = []

    for key in checkpoint.keys():

        if key not in clean_checkpoint:

            if key in [
                "optimizer_state_dict",
                "scheduler_state_dict",
                "scaler_state_dict",
            ]:
                removed_keys.append(key)

    print("\nStato di training che NON verrà copiato:")

    if removed_keys:

        for key in removed_keys:
            print(f"  - {key}")

    else:
        print("  Nessuna chiave di optimizer/scheduler/scaler trovata.")

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nSalvataggio nuovo checkpoint...")

    torch.save(
        clean_checkpoint,
        OUTPUT_CHECKPOINT,
    )

    # --------------------------------------------------------
    # Verification
    # --------------------------------------------------------

    print("\nVerifica checkpoint appena creato...")

    test_checkpoint = torch.load(
        OUTPUT_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    print("\nChiavi nuovo checkpoint:")

    for key in test_checkpoint.keys():
        print(f"  - {key}")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CHECKPOINT FINE-TUNING CREATO CORRETTAMENTE")
    print("=" * 70)

    print(
        f"\nOutput:\n{OUTPUT_CHECKPOINT}"
    )

    print(
        f"\nepoch = "
        f"{test_checkpoint.get('epoch')}"
    )

    print(
        f"best_val_loss = "
        f"{test_checkpoint.get('best_val_loss')}"
    )

    print(
        f"epochs_without_improvement = "
        f"{test_checkpoint.get('epochs_without_improvement')}"
    )

    print(
        "\nflow_net_state_dict presente =",
        "flow_net_state_dict" in test_checkpoint,
    )

    print(
        "\noptimizer_state_dict presente =",
        "optimizer_state_dict" in test_checkpoint,
    )

    print(
        "scheduler_state_dict presente =",
        "scheduler_state_dict" in test_checkpoint,
    )

    print(
        "scaler_state_dict presente =",
        "scaler_state_dict" in test_checkpoint,
    )

    print("\nRisultato:")
    print(
        "I pesi del modello ADNI sono stati mantenuti."
    )

    print(
        "Epoch, best validation loss ed early stopping "
        "sono stati resettati."
    )

    print(
        "Optimizer, scheduler e scaler non sono stati copiati."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

