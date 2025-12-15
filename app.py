import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import torch.nn as nn

class MyNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.model=nn.Sequential(
        nn.Conv2d(1,32,3,padding='same'),
        nn.ReLU(),
        nn.MaxPool2d(2,2),
        nn.Conv2d(32,64,3,padding='same'),
        nn.ReLU(),
        nn.MaxPool2d(2,2),
        nn.Flatten(),
        nn.Linear(64*7*7,128),
        nn.ReLU(),
        nn.Linear(128,64),
        nn.ReLU(),
        nn.Linear(64,10)
    )

  def forward(self,x):
    return self.model(x)
  
model=MyNN()
model.load_state_dict(torch.load('model_mnist_pytorch_mp.pth',map_location=torch.device('cpu')))
model.eval()    
st.title("MNIST Digit Prediction")
st.write("Upload an image of a handwritten digit (0-9) and the model will predict the digit.")
uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg","webp"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.')
    st.write("")
    st.write("Predicting...")
    
    def load_image(image):
      transform=transforms.Compose([
          transforms.Grayscale(num_output_channels=1),
          transforms.Resize((28,28)),
          transforms.ToTensor(),
          transforms.Lambda(lambda x: 1 - x),
          transforms.Normalize((0.5,),(0.5,))
      ])
      image=transform(image)
      image=image.unsqueeze(0)
      return image

    class_digit={
    0:"Zero",
    1:"One",
    2:"Two",
    3:"Three",
    4:"Four",
    5:"Five",
    6:"Six",
    7:"Seven",
    8:"Eight",
    9:"Nine"
    }   
    image=load_image(image)
    with torch.no_grad():
      out=model(image)
      _,pred=torch.max(out,1)
      st.write(f"This image is of {class_digit[pred.item()]}")