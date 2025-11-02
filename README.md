# image-sense-ai

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)

## Overview
Image Sense AI is a model that aims to detect all objects in an image and classify them, then find the exact object price and brand for each object detected.

The pipeline will include:
- **Image ingestion**: collect, resize, and prepare images.
- **Object detection**: generate bounding boxes and labels.
- **Object classification**: refine categories with a classifier.
- **OCR**: extract brand names and price tags from the image.
- **Indexing**: structure results (class, bounding box, brand, price) into a searchable format.

This project can be useful for applications such as e-commerce, inventory management, or price comparison.

## Installation

Note: The project setup is not finalized yet. Below are placeholder instructions that will be updated when the implementation begins.
```bash
# Clone the repository
git clone https://github.com/your-org/image-sense-ai.git
cd image-sense-ai

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# Install dependencies (to be added in requirements.txt)
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

The project is still in the design phase and there is no runnable entry point yet. Once the first executable pipeline is available, this section will be updated with concrete commands and examples. In the meantime you can review the [architecture documentation](docs/02-architecture.md) for details about the planned workflow and data artifacts.

Expected Output (planned):

- An image with each object's label and price

![01-example](docs/img/01-example.jpg)

- A JSON file with details like:
```JSON
{
  "class": "chair",                     
  "bbox": [120, 80, 200, 240],         
  "brand": "IKEA",                      
  "price": "$49.99",                    
  "ocr": [                              // raw OCR results 
    {
      "text": "IKEA",                   
      "bbox": [125, 70, 170, 95],       
      "confidence": 0.88,               // how sure OCR is
      "type": "brand"                   // label it as a brand 
    },
    {
      "text": "$49.99",
      "bbox": [150, 240, 190, 260],
      "confidence": 0.85,
      "type": "price"
    },
    {
      "text": "www.ikea.com",
      "bbox": [300, 20, 620, 40],
      "confidence": 0.92,
      "type": "url"                     
    }
  ]
}

```

## Contributing

We welcome contributions from the community 
```bash
1-Fork this repository

2-Create a feature branch (git checkout -b feature-name)

3-Commit your changes (git commit -m "Add feature")

4-Push to your branch (git push origin feature-name)

5-Open a Pull Request
```
## License
This project is licensed under the Apache License
See the [LICENSE](LICENSE) file for details.


