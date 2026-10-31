import torch
import torch.nn.functional as F
import numpy as np
class GradCAM:

    def __init__(self,model,target_layer):

        self.model = model
        self.target_layer = target_layer

        self.feature_map = None
        self.gradiants = None

        self.target_layer.register_forward_hook(
            self.forward_hook
        )

        self.target_layer.register_full_backward_hook(
            self.backward_hook
        )



    def forward_hook(self,model,input_matrix,output_feature_matrixes):

        self.feature_map = output_feature_matrixes


    def backward_hook(self,model,gradiant_input,gradiant_output):

        self.gradiants = gradiant_output[0]



    def generate_heatmap(self,image):

        self.model.eval()

        image = image.to(next(self.model.parameters()).device)

        self.model.zero_grad()

        output = self.model(image)

        prediction_class = output.argmax(dim=1).item()

        score = output[0,prediction_class]

        score.backward()

        feature_map  = self.feature_map

        gradiants = self.gradiants


        weights = gradiants.mean(dim=(2, 3), keepdim=True)

        combined_mareix = (feature_map * weights).sum(dim=1)


        combined_mareix = torch.relu(combined_mareix)


        normalized_metrix = (combined_mareix - combined_mareix.min()) / (combined_mareix.max() - combined_mareix.min() + 1e-8)

        heatmap_resized = F.interpolate(
            normalized_metrix.unsqueeze(1),
            size=(128,128),
            mode="bilinear",
            align_corners=False
        )

        resized_heatmap = heatmap_resized.squeeze().detach().cpu().numpy()

        return {
        'normalized_metrix':normalized_metrix.detach(),
        'prediction_class':prediction_class,
        'resized_heatmap':resized_heatmap
        }
    


    def segment_mask(self,image,thresold = 0.6):

        resized_heatmap = self.generate_heatmap(image=image)['resized_heatmap']
        binary_mask = (resized_heatmap >= thresold).astype(np.uint8)

        return {
            'binary_mask':binary_mask
            }
    



