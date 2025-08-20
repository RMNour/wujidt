# Project Goal
- Image Sense Ai is a model that aims to detect all objects in an image and classify them then find the exact object price and brand for each object detected like the image here : ![object detection and pricing example](img/01-example.jpg)

# HighLevel Model Pipeline

Pipline Diagram Here ![Pipline Diagram](img/pipeline-diagram.png)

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

1. Each bounding box is cropped from the image.
2. A classifier refines the category label.
3. Can be part of the detection model or a separate fine-grained classifier trained on cropped product image.


## Object Charcter Recogintion (OCR) :

1. Extract text inside or near bounding boxes (e.g., brand names, printed price tags).
2. Apply preprocessing: grayscale, thresholding, noise removal.
3. Run OCR engine to recognize text.
4. Postprocess text with regex or NLP to standardize brand names and parse numeric prices.


## Index : 

- Combine detection, classification, and OCR results into a structured record.
Each record includes:

1. Object class (e.g. "chair").
2. Bounding box coordinates.
3. Extracted brand name.
4. Extracted or estimated price.
5. Store results in a database or searchable index for analytics, queries, or retrieval.
