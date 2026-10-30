from pathlib import Path
from torchvision.datasets import ImageFolder
import torch
from torchvision import transforms
from torch.utils.data import random_split,DataLoader
from pathlib import Path
import json

SEED = 42

SAVE_INFORMATION_FILE = "dataset_information.json"
def prepare_dataset(folder_path=None,transformation=None):

    if folder_path is None:
        raise ValueError("Need to Provide the image file folder")

    DATA_DIR = Path.cwd() / folder_path

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Image folder not found: {DATA_DIR}")

    if transformation is not None:
        dataset = ImageFolder(
            root=str(DATA_DIR),
            transform=transformation
            )

    else:
        dataset = ImageFolder(root=str(DATA_DIR))

    return dataset


from pathlib import Path


def store_dataset_information(
    dataset,
    DATA_DIR=Path.cwd() / "PlantVillage"
):

    save_file_name = SAVE_INFORMATION_FILE

    DATA_DIR = Path(DATA_DIR)

    label = dataset.class_to_idx

    
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    classes_count = {}

   
    image_extension_total = {}

    for class_dir in sorted(DATA_DIR.iterdir()):

        if class_dir.is_dir():

            count = 0

            for image_file in class_dir.rglob("*"):

                if (
                    image_file.is_file()
                    and image_file.suffix.lower() in image_extensions
                ):

                    count += 1

                    extension = image_file.suffix.lower()

                    if extension not in image_extension_total:
                        image_extension_total[extension] = 0

                    image_extension_total[extension] += 1

            classes_count[class_dir.name] = count

    total_images = sum(classes_count.values())



    dataset_information = {
        "class_labels": label,
        "images_per_class": classes_count,
        "total_images": total_images,
        "image_format_distribution": image_extension_total
    }

    with open("dataset_information.json", "w") as file:
        json.dump(dataset_information, file, indent=4)

    print("Dataset information saved successfully! in JSON format")
   
    return label



def load_data(file_path):

    resized_image = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
    ])

    dataset = prepare_dataset(file_path,transformation=resized_image)

    store_dataset_info = store_dataset_information(dataset=dataset)

    return dataset,store_dataset_info


def train_test_split(file_path):

    dataset,labels = load_data(file_path)

    train_size = int(0.8*len(dataset))

    test_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(SEED)

    train_dataset,test_dataset = random_split(
        dataset=dataset,
        lengths=[train_size,test_size],
        generator=generator
    )

    return train_dataset,test_dataset



def train_test_batch(file_path,batch_size_value=32,shuffel_values = True):

    train_dataset,test_dataset = train_test_split(file_path)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size_value,
        shuffle=shuffel_values,
        pin_memory=True,
        drop_last=False
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size_value,
        shuffle=False,
        pin_memory=True,
        drop_last=False
    )


    return train_loader , test_loader


    


    

                    
        
                