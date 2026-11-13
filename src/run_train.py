from pathlib import Path

import torch

from src.TRAIN import train
from src.model_arch import PlantCNN, PlantCNN_Quant
from src.quantization import (
    find_latest_checkpoint,
    load_weights,
    prepare_for_quantize_training,
    convert_to_int8,
    save_quantized_model
)


gpu_or_cpu = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cpu = torch.device('cpu')

DATA_PATH = "PlantVillage"

DEFAULT_NORMAL_EPOCHS = 10
DEFAULT_QUANTIZE_EPOCHS = 5

# ---- folders for CPS
NORMAL_FOLDER = "model_checkpointer"   #Vanilla model normal Training         
PRETRAIN_FOLDER = "modelQAT_pretrain_checkpointer"  # normal training of the quantized model
QAT_FOLDER = "modelQAT_postrain_checkpointer"   # quantize training  + POST Train
QUANTIZED_FOLDER = "model_quantized"  # final int8 model  from quat folder model 

QAT_ONLY_FOLDER = "modelQAT_only_checkpointer" # quantize Post Training ONly
QUANTIZED_ONLY_FOLDER = "model_quantized_only"  # final int8 model (option 3)


def ask_choice(title, options):

    print("\n" + title)

    for number, text in options.items():
        print(f"  {number}. {text}")

    while True:
        answer = input("Type a number: ").strip()

        if answer in options:
            return answer

        print("Please type one of these numbers:", ", ".join(options))


def ask_epochs(question, default):

    while True:
        answer = input(f"{question} (press Enter for {default}): ").strip()

        if answer == "":
            return default

        if answer.isdigit() and int(answer) > 0:
            return int(answer)

        print("Please type a whole number like 5 or 10.")



def train_normal_model():


    """  TRAIN NORMAL MODEL ON NORMAL ARCHITECTURE"""

    epochs = ask_epochs("Epochs for normal training", DEFAULT_NORMAL_EPOCHS)

    model = PlantCNN().to(device=gpu_or_cpu)

    train(
        DATA_PATH=DATA_PATH,
        model=model,
        epoch=epochs,
        save_path=NORMAL_FOLDER,
        device_to_use=gpu_or_cpu
    )

    print(f"\nDone. Normal model saved in: {NORMAL_FOLDER}")



def train_quant_architecture(epochs):

    """  TRAIN NORMAL MODEL ON QUANTIZE ARCHITECTURE  """

    model = PlantCNN_Quant().to(device=gpu_or_cpu)

    train(
        DATA_PATH=DATA_PATH,
        model=model,
        epoch=epochs,
        save_path=PRETRAIN_FOLDER,
        device_to_use=gpu_or_cpu
    )

    print(f"\nNormal training finished. Saved in: {PRETRAIN_FOLDER}")

    
    last_checkpoint = Path(PRETRAIN_FOLDER) / f"Checkpoint_epoch_{epochs}.pth"

    if not last_checkpoint.exists():
        raise FileNotFoundError(f"Could not find {last_checkpoint}")

    return last_checkpoint



def quantize_train(start_checkpoint, epochs, checkpoint_folder, final_folder):

    """  QUANTIZE THE PRETRAIN MODEL TRAIN USING QUANT ARCH"""

    print(f"\nStarting quantize training from: {start_checkpoint}")
    print("Note: quantize training runs on the CPU, so it can be slow.")

    model = PlantCNN_Quant()

    load_weights(model, start_checkpoint)

    prepare_for_quantize_training(model)

    train(
        DATA_PATH=DATA_PATH,
        model=model,
        epoch=epochs,
        save_path=checkpoint_folder,
        device_to_use=cpu
    )

    model_int8 = convert_to_int8(model)

    saved_file = save_quantized_model(model_int8, final_folder)

    print(f"\nDone. Quantize checkpoints saved in: {checkpoint_folder}")
    print(f"Final int8 model saved in: {saved_file}")



def train_quantized_model():

    choice = ask_choice(
        "Quantized options:",
        {
            "1": "Normal training only (quantized architecture, no quantizing yet)",
            "2": "Normal training + quantize training (full quantized model)",
            "3": "Quantize training only (uses an already trained model, saves in a different folder)"
        }
    )

    if choice == "1":

        epochs = ask_epochs("Epochs for normal training", DEFAULT_NORMAL_EPOCHS)

        train_quant_architecture(epochs)

    elif choice == "2":

        normal_epochs = ask_epochs("Epochs for normal training", DEFAULT_NORMAL_EPOCHS)
        quantize_epochs = ask_epochs("Epochs for quantize training", DEFAULT_QUANTIZE_EPOCHS)

        last_checkpoint = train_quant_architecture(normal_epochs)

        quantize_train(
            start_checkpoint=last_checkpoint,
            epochs=quantize_epochs,
            checkpoint_folder=QAT_FOLDER,
            final_folder=QUANTIZED_FOLDER
        )

    else:

        quantize_epochs = ask_epochs("Epochs for quantize training", DEFAULT_QUANTIZE_EPOCHS)

    
        start_checkpoint = find_latest_checkpoint(PRETRAIN_FOLDER)

        if start_checkpoint is None:
            start_checkpoint = find_latest_checkpoint(NORMAL_FOLDER)

        if start_checkpoint is None:
            raise FileNotFoundError(
                "No trained model found. Train first (Normal, or Quantized option 1 or 2)."
            )

        quantize_train(
            start_checkpoint=start_checkpoint,
            epochs=quantize_epochs,
            checkpoint_folder=QAT_ONLY_FOLDER,
            final_folder=QUANTIZED_ONLY_FOLDER
        )


if __name__=="__main__":
    try:
        mode = ask_choice(
            "What do you want to train?",
            {
                "1": "Train Normal",
                "2": "Train Quantized"
            }
        )

        if mode == "1":
            train_normal_model()
        else:
            train_quantized_model()

    except (FileNotFoundError, ValueError) as error:
        print(f"Training stopped: {error}")
