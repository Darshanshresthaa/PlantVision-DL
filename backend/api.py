from fastapi import FastAPI
from src.inference import training_data_information
import uvicorn

app = FastAPI()

@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Plant Disease Detection API!"
        }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "The API is running smoothly.",
        }


@app.get("/classificationlabels")

def get_classification_labels():

    data = training_data_information()

    return{
        "labels":data['labels']
    }

@app.get("/datasetinfo")

def dataset_information():

    data = training_data_information()

    return{
        "total_image":data['total_image'],
        "used_image_format":data['used_image_format'],
        "total_image_per_class":data['total_image_per_class']
    }



def main():
    uvicorn.run(
    "api:app",
    host="127.0.0.1",
    port=8000,
    reload=True
    )


if __name__ == "__main__":
    main()



