from model_arch import PlantCNN
import torch
import os
from pathlib import Path
import json

from src.dataset import SAVE_INFORMATION_FILE
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CHECKPOINTER_LOCATION = 'model_checkpointer'

INFORMATION_FILE = SAVE_INFORMATION_FILE
def load_model(checkpoint = None):
    """ Lode model fro  checkpointer present in model Checkpointer"""
    if checkpoint is None:
        check_point_path = CHECKPOINTER_LOCATION
    else:
        check_point_path = checkpoint
        
    model = PlantCNN().to(device=device)

    load_parameter = torch.load(
        f= check_point_path,
        map_location=device,
        weights_only=True
    )


    # load wt

    model.load_state_dict(load_parameter['model_state_dict'])


    print("=="*20)
    print("Model Loaded Sucessfully")
    print("------------- LOADED MODEL INFORMATION --------")
    print("=="*20)
    print(f"Loaded Checkpointer Name : {check_point_path}")
    print(f"Loaded Epoch : {check_point_path['epoch']}")
    print(f"Loaded Model Loss {check_point_path['train_loss']}")
    if "validation_loss" in checkpoint:
        print(f"Validation Loss: {checkpoint['validation_loss']}")
    else:
        print("No validation loss found in this checkpoint.")
    print(f"Loaded Model Activation Details {check_point_path['optimizer_state_dict']}")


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

    return total_image,used_image_format,total_image_per_class,labels









