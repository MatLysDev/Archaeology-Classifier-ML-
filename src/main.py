import torch
import torchvision
from interface import ui

def importCheck():
    print("✅ Torch version:", torch.__version__)
    print("✅ Torchvision version:", torchvision.__version__)


importCheck()
if __name__ == "__main__":
    ui.launch()