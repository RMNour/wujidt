# Project Goal
- Image Sense Ai is a model that aims to detect all objects in an image and classify them then find the exact object price and brand for each object detected like the image here : ![object detection and pricing example](docs/example.jpg)

# HighLevel Model Pipeline

## Ingest Image : 

1. Collect Images and construct a dataset
2. Resize images to unified size e.g. 640*640
3. Turn images to Tensors or numpy array so model can read them

## Detect Objects : 

1. Divide image to grids 
2. Generate Feature map for the whole image
3. Try and adjust different anchor boxes
4. For each suggested anchor box give confidence and class score
5. If there is more than anchor box take the greater confidence score one using NMS (Non-Max Suppression)
6. Output the final bounding box and class label


## Classify Objects : 




## Object Charcter Recogintion (OCR) :





## Index : 
