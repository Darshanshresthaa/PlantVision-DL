from src.trainer import Trainer
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
from src.dataset import train_test_batch



def train(model, DATA_PATH, epoch=10, save_path=None, device_to_use=None):

    if device_to_use is None:
        device_to_use = device

    train_loader,test_loader = train_test_batch(DATA_PATH)
    trainer = Trainer(
        train_model=model,
        device=device_to_use,
        save_path=save_path
    )

    (train_loss_list,validation_loss_list,
    train_epoch_mean,validation_epoch_mean) = trainer.train(
        train_data=train_loader,
        validation_dataset=test_loader,
        epochs=epoch
    )


    return train_loss_list,validation_loss_list,train_epoch_mean,validation_epoch_mean
