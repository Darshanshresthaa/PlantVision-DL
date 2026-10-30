from pathlib import Path
from torchvision.datasets import ImageFolder
import torch
from torchvision import transforms
from torch.utils.data import random_split,DataLoader
from pathlib import Path

SEED = 42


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

    save_file_name = "dataset_information.txt"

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

   
    with open(save_file_name, "w") as file:

        file.write("========== DATASET INFORMATION ==========\n\n")

        file.write("## Class Labels Information\n")
        file.write(str(label) + "\n\n")

        file.write("## Images Per Class\n")

        for class_name, count in classes_count.items():
            file.write(f"{class_name}: {count}\n")

        file.write(f"\nTotal Images: {total_images}\n\n")

        file.write("## Image Format Distribution\n")

        for extension, count in image_extension_total.items():
            file.write(f"{extension}: {count}\n")

    print("========== DATASET INFORMATION ==========")

    print("\nClass Labels:")
    print(label)

    print("\nImages Per Class:")

    for class_name, count in classes_count.items():
        print(f"{class_name}: {count}")

    print(f"\nTotal Images: {total_images}")

    print("\nImage Format Distribution:")
    print(image_extension_total)

    print(f"\nDataset information saved to: {save_file_name}")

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


    


    

                    
        
                