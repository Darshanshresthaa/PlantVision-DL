import io
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.dataset import SAVE_INFORMATION_FILE
from src.grad_map import GradCAM
from src.model_arch import PlantCNN

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CHECKPOINTER_LOCATION = 'model_checkpointer'

INFORMATION_FILE = SAVE_INFORMATION_FILE

grad_cam = None


def load_model(checkpoint = None):


    if checkpoint is None:

        checkpoint_files = sorted(
            Path(CHECKPOINTER_LOCATION).glob("Checkpoint_epoch_*.pth"),
            key=lambda file: int(file.stem.split("_")[-1])
        )

        if not checkpoint_files:
            checkpoint_files = sorted(Path(CHECKPOINTER_LOCATION).glob("*.pth"))

        if not checkpoint_files:
            raise FileNotFoundError(
                f"No checkpoint found in {CHECKPOINTER_LOCATION}"
            )

        check_point_path = checkpoint_files[-1]

    else:
        check_point_path = checkpoint

    model = PlantCNN().to(device=device)

    load_parameter = torch.load(
        f= check_point_path,
        map_location=device,
        weights_only=True
    )

  
    is_trainer_checkpoint = "model_state_dict" in load_parameter

    if is_trainer_checkpoint:
        model.load_state_dict(load_parameter['model_state_dict'])
    else:
        model.load_state_dict(load_parameter)

    model.eval()


    print("=="*20)
    print("Model Loaded Sucessfully")
    print("------------- LOADED MODEL INFORMATION --------")
    print("=="*20)
    print(f"Loaded Checkpointer Name : {check_point_path}")

    if is_trainer_checkpoint:
        print(f"Loaded Epoch : {load_parameter['epoch']}")
        print(f"Loaded Model Loss {load_parameter['train_loss']}")

        if "validation_loss" in load_parameter:
            print(f"Validation Loss: {load_parameter['validation_loss']}")
        else:
            print("No validation loss found in this checkpoint.")
    else:
        print("Only model weights found in this file (no epoch or loss information).")


    return model



def load_dataset_information():

    with open(INFORMATION_FILE, "r") as file:
        data = json.load(file)

    return data



def training_data_information():

    datas =load_dataset_information()

    labels = datas['class_labels']
    
    total_image = datas['total_images']

    used_image_format = datas['image_format_distribution']

    total_image_per_class = datas['images_per_class']

    return {
        'total_image':total_image,
        'used_image_format':used_image_format,
        'total_image_per_class':total_image_per_class,
        'labels':labels
    }



def load_total_parameter():

    model = load_model()

    total_patameter = 0
    total_trainable_parameter = 0

    for parmater in model.parameters():

        total_patameter+=parmater.numel()

        if parmater.requires_grad:
            total_trainable_parameter+=parmater.numel()


    trainable_parameter_percentage = (total_trainable_parameter/total_patameter)*100
    return {
        'total_trainable_parameter':total_trainable_parameter,
        'total_parameter':total_patameter,
        'trainable_parameter_percentage':trainable_parameter_percentage
    }


def get_model_architecture():

    model =PlantCNN()

    architecture = []

    for name, layer in model.named_modules():

        if name == "":
            continue

        architecture.append({
            "layer_name": name,
            "layer_type": layer.__class__.__name__,
            "configuration": str(layer)
        })

    return {
        "model_name": model.__class__.__name__,
        "architecture": architecture
    }



def preprocess_image(image):

    try:
        if isinstance(image,(str,Path)):
            image = Image.open(image)

        elif isinstance(image,bytes):
            image = Image.open(io.BytesIO(image))

        image = image.convert("RGB")

    except (OSError, ValueError, AttributeError) as error:
        raise ValueError(f"Could not read the image: {error}")

    reshape_image = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
        ])

    return reshape_image(image).unsqueeze(0)

def predict(data ,model = None,device =None,thresold = 0.6):

    global grad_cam

    if model is None:
        model = load_model()

    if device is None:
        device = next(model.parameters()).device

    model = model.to(device=device)

    model.eval()

    reshaped_image = preprocess_image(data).to(device)

    with torch.no_grad():

        logits_output = model(reshaped_image)

        probability_score = torch.softmax(logits_output,dim=1)


        max_probability,predicted_class = probability_score.max(dim=1)

    predicted_class = predicted_class.item()

    if thresold is not None and max_probability.item() < thresold:
        predicted_class = -1


    labels = training_data_information()['labels']

    

    for key,value in labels.items():
        if value == predicted_class:
            class_name= key
            

    # class_name = class_names.get(predicted_class,"Unknown")


    # Grad-CAM needs gradients, so it must run outside torch.no_grad()

    if grad_cam is None or grad_cam.model is not model:
        grad_cam = GradCAM(
            model=model,
            target_layer=model.conv3
        )

    heatmap = grad_cam.generate_heatmap(reshaped_image)['resized_heatmap']

    segment_mask = grad_cam.segment_mask(reshaped_image)['binary_mask']


    probabilities = []
    for score in probability_score.squeeze(0).tolist():
        probabilities.append(score)
    

    return {
        'predicted_class':predicted_class,
        'probability_score':probabilities,
        'actual_class_name':class_name,
        'heatmap':heatmap,
        'segment_mask':segment_mask,
        'actual_image':reshaped_image
    }
