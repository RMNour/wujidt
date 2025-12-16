import enum


class JobStatus(enum.Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class SourceEnum(enum.Enum):
    LENSE = "Google lense"
    GEMINI = "Gemini"