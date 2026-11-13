from pathlib import Path

import torch
import torch.ao.quantization as tq



if "fbgemm" in torch.backends.quantized.supported_engines:
    BACKEND = "fbgemm"
else:
    BACKEND = "qnnpack"



LAYERS_TO_FUSE = [
    ['conv1', 'bn1', 'relu1'],
    ['conv2', 'bn2', 'relu2'],
    ['conv3', 'bn3', 'relu3'],
    ['fc1', 'relu4'],
    ['fc2', 'relu5']
]

QUANTIZED_FILE_NAME = "plantcnn_int8.pth"


def find_latest_checkpoint(folder):

    files = sorted(
        Path(folder).glob("Checkpoint_epoch_*.pth"),
        key=lambda file: int(file.stem.split("_")[-1])
    )

    if not files:
        return None

    return files[-1]


def load_weights(model, checkpoint_path):

    saved = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" in saved:
        saved = saved["model_state_dict"]

    model.load_state_dict(saved)

    return model


def prepare_for_quantize_training(model):


    torch.backends.quantized.engine = BACKEND

    model.train()

    tq.fuse_modules_qat(
        model,
        LAYERS_TO_FUSE,
        inplace=True
    )

    model.qconfig = tq.get_default_qat_qconfig(BACKEND)

    tq.prepare_qat(model, inplace=True)

    return model


def convert_to_int8(model):

    model = model.cpu()
    model.eval()

    return tq.convert(model, inplace=False)


def save_quantized_model(model_int8, folder):

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    save_file = folder / QUANTIZED_FILE_NAME

    torch.save(model_int8.state_dict(), save_file)

    return save_file
