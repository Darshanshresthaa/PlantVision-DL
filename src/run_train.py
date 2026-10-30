from src.TRAIN import train
from src.model_arch import PlantCNN
import torch 


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATA_PATH = "PlantVillage"

EPOCHS = 10

model = PlantCNN().to(device=device)

if __name__=="__main__":
    try:
        train(
            DATA_PATH=DATA_PATH,
            model=model,
            epoch=EPOCHS
        )

    except (FileNotFoundError, ValueError) as error:
        print(f"Training stopped: {error}")
    