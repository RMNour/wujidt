import os
import redis
from concurrent.futures import ThreadPoolExecutor, as_completed
from sqlalchemy.orm import Session
from app.models.job import Job
from app.models.detected_objects import DetectedObject
from app.enum import JobStatus
from sense.search.search_by_gemini import analyze_object_image
from dotenv import load_dotenv
from app.models.images import Image

load_dotenv()
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
redis_client = redis.from_url(REDIS_URL, decode_responses=True)


class ImageProcessor:
    
    def __init__(self, segmenter, db: Session, job: Job, image_path: str, output_dir: str):
        self.segmenter = segmenter
        self.db = db
        self.job = job
        self.image_path = image_path
        self.output_dir = output_dir
        self.redis_key = f"job:{job.id}"
    
    def update_progress_redis(self, current: int, total: int, label: str):
        redis_client.hset(self.redis_key, mapping={
            "status": "PROCESSING",
            "current": current,
            "total": total,
            "current_label": label
        })
        redis_client.expire(self.redis_key, 3600)
        print(f"    [{current}/{total}] Processing {label}...")
    
    def update_annotated_url(self, output_dir: str):    
        combined_dir = os.path.join(output_dir, "combined_outlines")
        
        if os.path.exists(combined_dir):
            files = os.listdir(combined_dir)
            if files:
                combined_file = files[0]
                annotated_url = os.path.join(combined_dir, combined_file).replace("./", "/")
                image = self.db.query(Image).filter(Image.id == self.job.image_id).first()
                if image:
                    image.annotated_url = annotated_url
                    self.db.commit()
                    print(f"    Updated annotated_url: {annotated_url}")
        
    def save_detected_object(self, obj_data: dict) -> DetectedObject:
        detected_obj = DetectedObject(
            image_id=self.job.image_id,
            object_label=obj_data["class"],
            confidence_score=obj_data["confidence"],
            bounding_box=obj_data["bbox"],
            segmented_image_url=obj_data.get("object_path").replace("./", "/"),
            object_category=obj_data["class"],
            object_metadata={
                "area_pixels": obj_data["area_pixels"],
                "area_percentage": obj_data["area_percentage"],
                "mask_path": obj_data.get("mask_path").replace("./", "/"),
                "gemini": obj_data.get("gemini")
            }
        )
        self.db.add(detected_obj)
        self.db.flush() 
        
        from app.tasks import generate_object_embedding
        generate_object_embedding.delay(
            object_id=detected_obj.object_id,
            image_path=self.image_path,
            bbox=obj_data.get("bbox"),
        )
        return detected_obj
    
    def process(self) -> dict:
        self.last_step = "init"
        os.makedirs(self.output_dir, exist_ok=True)

        redis_client.hset(self.redis_key, mapping={
            "status": "PROCESSING",
            "current": 0,
            "total": 0,
            "current_label": "Starting...",
            "last_step": "init",
        })
        redis_client.expire(self.redis_key, 3600)

        self.job.status = JobStatus.PROCESSING
        self.db.commit()

        self.last_step = "segmentation"
        redis_client.hset(self.redis_key, "last_step", "segmentation")
        result = self.segmenter.process_image(
            image_path=self.image_path,
            output_dir=self.output_dir,
        )

        objects = result.get("objects", [])
        total = len(objects)

        redis_client.hset(self.redis_key, mapping={
            "status": "PROCESSING",
            "current": 0,
            "total": total,
            "current_label": "Running Gemini...",
            "last_step": "gemini_analysis",
        })

        self.last_step = "gemini_analysis"
        completed = 0
        with ThreadPoolExecutor(max_workers=5) as executor:
            future_to_obj = {
                executor.submit(analyze_object_image, obj_data.get("object_path")): obj_data
                for obj_data in objects
            }
            for future in as_completed(future_to_obj):
                obj_data = future_to_obj[future]
                label = obj_data["class"]
                try:
                    obj_data["gemini"] = future.result()
                except Exception as e:
                    print(f"    Gemini error for {label}: {e}")
                    obj_data["gemini"] = {"error": str(e)}
                print(obj_data["gemini"])

                completed += 1
                self.last_step = f"saving_object_{completed}"
                self.save_detected_object(obj_data)
                self.update_progress_redis(current=completed, total=total, label=label)

        self.last_step = "db_commit"
        self.db.commit()
        print(f"    Saved {len(objects)} objects to database")
        self.update_annotated_url(result["output_dir"])

        self.last_step = "saving_background"
        clean_bg = result.get("clean_background_path")
        if clean_bg:
            image = self.db.query(Image).filter(Image.id == self.job.image_id).first()
            if image:
                image.background = f"/{result['output_dir'].lstrip('./')}/{clean_bg}"
                self.db.commit()
                print(f"    Updated background: {image.background}")

        self.last_step = "completed"
        redis_client.hset(self.redis_key, mapping={
            "status": "COMPLETED",
            "current": result["num_objects"],
            "total": result["num_objects"],
            "current_label": "Done",
            "last_step": "completed",
        })

        return {
            "num_objects": result["num_objects"],
            "output_dir": result["output_dir"],
            "clean_background_path": clean_bg,
            "objects": objects,
            "last_step": self.last_step,
        }
    
    @staticmethod
    def get_progress(job_id: int) -> dict:
        key = f"job:{job_id}"
        data = redis_client.hgetall(key)
        
        if not data:
            return None
        
        return {
            "status": data.get("status", "UNKNOWN"),
            "current": int(data.get("current", 0)),
            "total": int(data.get("total", 0)),
            "current_label": data.get("current_label", "")
        }
    
    @staticmethod
    def cleanup_progress(job_id: int):
        key = f"job:{job_id}"
        redis_client.delete(key)