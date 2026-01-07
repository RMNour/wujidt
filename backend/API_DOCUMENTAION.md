# Image Segmentation API Documentation

## Base URL

```
http://localhost:8000
```

For production, replace with your server URL.

---

## Authentication

All protected endpoints require a Bearer token in the header:

```
Authorization: Bearer <your_token>
```

---

## Endpoints

### 1. Authentication

#### POST `/auth/signup`

Create a new user account.

**Request Body:**
```json
{
  "email": "user@example.com",
  "password": "your_password",
  "user_name": "John Doe"
}
```

**Response (200):**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

**Errors:**
- `400` - Email already registered

---

#### POST `/auth/login`

Login to get access token.

**Request Body:**
```json
{
  "email": "user@example.com",
  "password": "your_password"
}
```

**Response (200):**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

**Errors:**
- `401` - Invalid credentials

---

### 2. Images

#### POST `/images/upload-image`

Upload an image for processing. **Requires authentication.**

**Headers:**
```
Authorization: Bearer <token>
Content-Type: multipart/form-data
```

**Request Body:**
- `file`: Image file (JPEG, PNG, WEBP)

**Response (200):**
```json
{
  "image_id": 1,
  "job_id": 1,
  "message": "Image uploaded, processing started"
}
```

**Errors:**
- `400` - Invalid image type
- `401` - Unauthorized

---

#### GET `/images/`

Get all images uploaded by the current user. **Requires authentication.**

**Headers:**
```
Authorization: Bearer <token>
```

**Response (200):**
```json
{
  "images": [
    {
      "image_id": 1,
      "user_id": 1,
      "original_url": "/uploads/abc123.png",
      "annotated_url": null,
      "total_cost": null,
      "created_at": "2026-01-07T14:00:00.000000"
    }
  ],
  "total": 1
}
```

---

#### GET `/images/{image_id}`

Get a specific image by ID. **Requires authentication.**

**Headers:**
```
Authorization: Bearer <token>
```

**Response (200):**
```json
{
  "image_id": 1,
  "user_id": 1,
  "original_url": "/uploads/abc123.png",
  "annotated_url": null,
  "total_cost": null,
  "created_at": "2026-01-07T14:00:00.000000"
}
```

**Errors:**
- `404` - Image not found

---

#### DELETE `/images/{image_id}`

Delete an image. **Requires authentication.**

**Headers:**
```
Authorization: Bearer <token>
```

**Response (200):**
```json
{
  "message": "Image deleted successfully"
}
```

**Errors:**
- `404` - Image not found

---

#### GET `/images/{image_id}/objects`

Get all detected objects for an image. **Requires authentication.**

**Headers:**
```
Authorization: Bearer <token>
```

**Response (200):**
```json
{
  "image_id": 1,
  "objects": [
    {
      "object_id": 1,
      "image_id": 1,
      "segmented_image_url": "/outputs/job_1/abc123/objects/obj001_couch_conf0.46.png",
      "bounding_box": {
        "x": 52,
        "y": 262,
        "width": 521,
        "height": 225
      },
      "confidence_score": 0.46,
      "object_category": "couch",
      "object_label": "couch",
      "detection_timestamp": "2026-01-07T14:00:50.957279",
      "object_metadata": {
        "area_pixels": 87993,
        "area_percentage": 22.45,
        "mask_path": "/outputs/job_1/abc123/masks/mask_001_couch.png",
        "gemini": {
          "product_name": "Two-seater sofa",
          "average_price_EGP": "20000"
        }
      }
    }
  ],
  "total": 1
}
```

---

### 3. Jobs

#### GET `/jobs/{job_id}`

Get job details from database. Returns final status after processing.

**Response (200):**
```json
{
  "id": 1,
  "image_id": 1,
  "status": "COMPLETED",
  "processed_count": 5,
  "total_count": 5,
  "error_msg": null,
  "created_at": "2026-01-07T14:00:00.000000",
  "completed_at": "2026-01-07T14:01:30.000000"
}
```

**Job Status Values:**
- `QUEUED` - Waiting to be processed
- `PROCESSING` - Currently being processed
- `COMPLETED` - Successfully finished
- `FAILED` - Processing failed

**Errors:**
- `404` - Job not found

---

#### GET `/jobs/{job_id}/progress`

Get real-time processing progress from Redis. **Use this for live updates.**

**Response (200) - While Processing:**
```json
{
  "status": "PROCESSING",
  "current": 3,
  "total": 5,
  "current_label": "chair"
}
```

**Response (200) - When Completed:**
```json
{
  "status": "COMPLETED",
  "current": 5,
  "total": 5,
  "current_label": "Done"
}
```

**Response (200) - Not Started:**
```json
{
  "status": "NOT_FOUND",
  "message": "No progress data. Job may not have started yet."
}
```

---

### 4. Static Files

#### GET `/uploads/{filename}`

Access uploaded original images.

**Example:**
```
http://localhost:8000/uploads/abc123.png
```

---

#### GET `/outputs/{path}`

Access processed outputs (segmented objects, masks, visualizations).

**Example:**
```
http://localhost:8000/outputs/job_1/abc123/objects/obj001_couch_conf0.46.png
```

---

## Flow for Frontend

### 1. Upload & Process Image

```
1. POST /auth/login          → Get token
2. POST /images/upload-image → Get job_id
3. Poll GET /jobs/{job_id}/progress every 1-2 seconds
4. When status = "COMPLETED", call GET /images/{image_id}/objects
5. Display results with images from /outputs/...
```

### 2. Display Object Image (Flutter)

```dart
// Build full URL for object image
String getObjectImageUrl(String segmentedImageUrl) {
  const baseUrl = "http://localhost:8000";
  // segmentedImageUrl comes as "/outputs/job_1/..."
  return "$baseUrl$segmentedImageUrl";
}

// Usage
Image.network(getObjectImageUrl(object.segmentedImageUrl))
```

---

## Error Responses

All errors follow this format:

```json
{
  "detail": "Error message here"
}
```

| Status Code | Meaning |
|-------------|---------|
| 400 | Bad Request (invalid input) |
| 401 | Unauthorized (invalid/missing token) |
| 404 | Not Found |
| 500 | Server Error |

---

## Data Models

### User
| Field | Type | Description |
|-------|------|-------------|
| id | int | Unique user ID |
| email | string | User email |
| user_name | string | Display name |
| created_at | datetime | Account creation date |

### Image
| Field | Type | Description |
|-------|------|-------------|
| image_id | int | Unique image ID |
| user_id | int | Owner user ID |
| original_url | string | Path to original image |
| annotated_url | string | Path to annotated image (if exists) |
| total_cost | float | Estimated total cost of objects |
| created_at | datetime | Upload timestamp |

### Job
| Field | Type | Description |
|-------|------|-------------|
| id | int | Unique job ID |
| image_id | int | Related image ID |
| status | string | QUEUED, PROCESSING, COMPLETED, FAILED |
| processed_count | int | Objects processed so far |
| total_count | int | Total objects to process |
| error_msg | string | Error message if failed |
| created_at | datetime | Job creation time |
| completed_at | datetime | Job completion time |

### DetectedObject
| Field | Type | Description |
|-------|------|-------------|
| object_id | int | Unique object ID |
| image_id | int | Parent image ID |
| object_label | string | Object type (e.g., "couch", "chair") |
| object_category | string | Object category |
| confidence_score | float | Detection confidence (0-1) |
| bounding_box | object | {x, y, width, height} |
| segmented_image_url | string | Path to cropped object image |
| object_metadata | object | Additional data (area, gemini results) |
| detection_timestamp | datetime | When object was detected |

---

## Testing with Swagger UI

Visit `http://localhost:8000/docs` for interactive API documentation.

1. Click "Authorize" button
2. Enter your token
3. Test any endpoint directly
