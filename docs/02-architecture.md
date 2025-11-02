
# System Architecture Overview

This document details the high-level architecture and data flow for Image Sense AI, outlining how images are processed, annotated, and results are stored and returned to users.

## High-Level Workflow

- **Input**: User uploads an image through the API Gateway.
- **Processing**: The image is preprocessed, features extracted, objects detected with class labels and confidence scores, and OCR applied. Results are aggregated and passed to the annotation component.
- **Dual Output**:
  1. **Annotated Image**: Returned directly to the user. The uploaded image is augmented with detected objects, each labeled with its brand and price.
  2. **Structured JSON**: Stored in the database and indexed for fast search and retrieval, containing detailed metadata such as class labels, confidence scores, brand, price, and extracted text.
- **Storage & Indexing**: Ensures long-term data persistence and efficient querying.
- **Monitoring**: Tracks logs and performance metrics across all components, including error handling and latency.


## Architecture Diagram

```mermaid
flowchart TD
    %% Clients
    subgraph Client_Layer [Client Layer]
        %% User who uploads images
        U[User]
    end

    %% API
    subgraph API_Layer [API Layer]
        %% Gateway for handling image uploads
        A1[API Gateway]
        %% Authentication service
        A2[Auth Service]
    end

    %% Queue
    subgraph Queue_Layer [Messaging Layer]
        %% Queue for asynchronous processing, supports retries
        MQ[Message Queue]
    end

    %% Processing
    subgraph Processing_Layer [Processing Layer]
        %% Worker 1: Receives and preprocesses image (multiple instances)
        W1[Ingest & Preprocess]
        %% Worker 2: Extracts image features (multiple instances)
        W2[Feature Extraction]
        %% Worker 3: Detects and classifies objects (multiple instances)
        W3[Object Detection & Classification]
        %% Worker 4: Extracts text from image (multiple instances)
        W4[OCR Engine]
        %% Worker 5: Aggregates results into JSON (multiple instances)
        W5[Result Aggregator]
        %% Worker 6: Annotates image with brand/price (multiple instances)
        W6[Image Annotator]
        %% Error Handler: Manages retries for failed tasks
        EH[Error Handler]
    end

    %% Storage
    subgraph Storage_Layer [Storage Layer]
        %% Stores annotated images
        OS[(Object Storage)]
        %% Stores JSON metadata
        DB[(NoSQL DB)]
        %% Indexes JSON for fast internal queries
        IDX[(Search Index)]
    end

    %% Monitoring
    subgraph Monitoring_Layer [Monitoring & Logging]
        %% Collects logs from all services for debugging
        L[Logging Service]
        %% Tracks performance metrics
        M[Metrics & Monitoring]
    end

    %% Connections
    U -->|"Image Upload"| A1
    A1 -->|"Auth Check"| A2
    A2 -->|"Auth Response"| A1
    A1 -->|"Enqueue Msg"| MQ
    MQ -->|"Deliver Msg"| W1
    W1 -->|"Tensor Data"| W2
    W1 -->|"Error"| EH
    W2 -->|"Feature Vectors"| W3
    W2 -->|"Error"| EH
    W3 -->|"Objects"| W4
    W3 -->|"Error"| EH
    W4 -->|"Text"| W5
    W4 -->|"Error"| EH
    W5 -->|"JSON"| W6
    W5 -->|"Error"| EH
    W6 -->|"Annotated Image"| U
    W6 -->|"Processing Complete"| U
    W6 -->|"Save Image"| OS
    W6 -->|"Save JSON"| DB
    W6 -->|"Index JSON"| IDX
    W6 -->|"Error"| EH
    DB -->|"Query Results"| A1
    IDX -->|"Search Results"| A1
    EH -->|"Retry"| MQ

    %% Monitoring Hooks
    %% Each service sends logs to Logging Service for debugging
    A1 -->|"Logs"| L
    MQ -->|"Logs"| L
    W1 -->|"Logs"| L
    W2 -->|"Logs"| L
    W3 -->|"Logs"| L
    W4 -->|"Logs"| L
    W5 -->|"Logs"| L
    W6 -->|"Logs"| L
    EH -->|"Logs"| L
    %% Storage services send metrics for performance tracking
    OS -->|"Metrics"| M
    DB -->|"Metrics"| M
    IDX -->|"Metrics"| M 
```

## Service Inputs/Outputs

### Client & API Layer
| Service           | Inputs                    | Outputs                           |
|-------------------|---------------------------|-----------------------------------|
| API Gateway       | Image from User (via HTTPS) | Validated request to Queue      |
| Auth Service      | Auth request              | Auth Response (Approved/Denied)   |

### Messaging & Processing Layer
| Service                      | Inputs                            | Outputs                                   |
|------------------------------|-----------------------------------|-------------------------------------------|
| Message Queue                | Message from API                  | Message to Workers                        |
| Ingest & Preprocess          | Image from Queue                  | Preprocessed Tensor Data, Errors          |
| Feature Extraction           | Tensor Data                       | Feature Vectors, Errors                   |
| Object Detection & Classification | Feature Vectors              |Objects, Labels, Confidence Scores, Errors |
| OCR Engine                   | Objects, Labels, Scores           | Extracted Text, Errors                    |
| Result Aggregator            | Objects, Labels, Scores, Text     | Structured JSON, Errors                   |
| Image Annotator              | Structured JSON, Original Image   | Annotated Image, JSON, Complete, Errors   |
| Error Handler                | Errors from Workers               | Retry requests to Queue                   |

### Storage Layer
| Service          | Inputs                 | Outputs                   |
|------------------|----------------------- |---------------------------|
| Object Storage   | Annotated Image        | Stored Image URL          |
| NoSQL DB         | Structured JSON        | Stored Metadata           |
| Search Index     | Structured JSON        | Indexed Metadata          |

### Monitoring Layer
| Service               | Inputs                     |Outputs                   |
|-----------------------|--------------------------- |---------------------------|
| Logging Service       | Logs from services         | Stored Logs               |
| Metrics & Monitoring  | Metrics from services      | Performance Reports       |


# System Data Flow Overview

This diagram illustrates the end-to-end flow of data through the system, focusing on how inputs are validated, processed, stored, and returned to the user.

- **Input**: The flow begins when a user uploads an image or submits a search query via the API Gateway.
- **Validation**: The Auth Service checks the user’s credentials. Invalid requests are blocked right away, while valid ones move forward.
- **Processing Pipeline**: Requests are added to a queue and handled step by step: preprocessing, feature extraction, object detection, OCR, and finally result aggregation. Once done, the image is annotated and ready.

 **Output**:
1. **Instant Feedback**: The user quickly gets the annotated image with extracted details.
2. **Structured Data**: Metadata is saved as clean JSON in the database, making it easy to search and retrieve later.
3. **Storage & Indexing**: Outputs are securely stored in object storage and databases, for long-term access and fast queries.
4. **Error Handling**: Any failure in processing is routed to the Error Handler, which retries failed tasks through the queue.
5. **Monitoring**: Every step emits logs and performance metrics to ensure reliability and observability.


# Data Flow Diagram
```mermaid
%%{init: {"themeVariables": {"fontSize": "50px"}}}%%
flowchart LR
    %% Terminal / Start
    START([Start]) --> U[User uploads Image or Search Query]

    %% API Layer
    subgraph API [API Layer]
        A1[API Gateway: Validate & Route]
        A2[Auth Service: Check Credentials]
    end

    U -->|"Image Upload"| A1
    A1 -->|"Auth Check"| A2
    A2 -->|Valid| A1
    A2 -->|Invalid| ERR_AUTH([Return Auth Error]) --> END([End])

    A1 -->|"Enqueue Message"| MQ[(Message Queue)]

    %% Processing Layer
    subgraph PROCESS [Processing Layer]
        W1[Ingest & Preprocess]
        W2[Feature Extraction]
        W3[Object Detection & Classification]
        W4[OCR Engine]
        W5[Result Aggregator]
        W6[Image Annotator]
        EH[Error Handler]
    end

    MQ -->|"Deliver Msg"| W1
    W1 -->|"Tensor Data"| W2
    W1 -->|"Error?"| EH
    W2 -->|"Feature Vectors"| W3
    W2 -->|"Error?"| EH
    W3 -->|"Objects & Labels"| W4
    W3 -->|"Error?"| EH
    W4 -->|"Extracted Text"| W5
    W4 -->|"Error?"| EH
    W5 -->|"Structured JSON"| W6
    W5 -->|"Error?"| EH
    W6 -->|"Annotated Image + JSON"| U
    W6 -->|"Error?"| EH

    %% Storage Layer
    subgraph STORAGE [Storage Layer]
        OS[(Object Storage)]
        DB[(NoSQL DB)]
        IDX[(Search Index)]
    end

    W6 -->|"Save Image"| OS
    W6 -->|"Save JSON"| DB
    W6 -->|"Index JSON"| IDX

    %% Monitoring
    subgraph MONITOR [Monitoring & Logging]
        LOG[Logs & Metrics]
    end

    A1 --> LOG
    MQ --> LOG
    W1 --> LOG
    W2 --> LOG
    W3 --> LOG
    W4 --> LOG
    W5 --> LOG
    W6 --> LOG
    EH --> LOG
    OS --> LOG
    DB --> LOG
    IDX --> LOG

    %% Error Handling
    EH -->|"Retry"| MQ

    %% End
    RESP_JSON[/Return JSON Only/] --> END
    RESP_IMG[/Return Annotated Image + JSON/] --> END



